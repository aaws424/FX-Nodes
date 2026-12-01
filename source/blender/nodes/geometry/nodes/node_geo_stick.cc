/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Attach to Surface: points (or mesh vertices) that hit a surface stick to it and then follow it
 * when it moves or deforms. Where a point stuck is stored as a UV coordinate of the surface, which
 * survives changes of the surface topology, or as the triangle and its barycentric weights when
 * the surface has no UV map. Stuck points can keep their distance from the surface along the
 * normal. With Attach Pieces, a whole connected piece of a mesh attaches as soon as one of its
 * vertices touches, so meshes stick without being flattened. For use in a simulation zone after
 * the points were moved.
 *
 * Stored point attributes: "stuck" (bool), "stick_uv" (2D vector), "stick_tri" (int),
 * "stick_bary" (vector) and "stick_offset" (float).
 */

#include "BLI_disjoint_set.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_reverse_uv_sampler.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_stick_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Mesh})
      .description("Points or meshes that attach to the surface");
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Geometry>("Surface"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh with a UV map that points stick to");
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Points that are allowed to stick");
  b.add_input<decl::Vector>("Previous Position"_ustr)
      .evaluated_geometry_field()
      .default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD)
      .hide_value()
      .description(
          "Position at the start of the time step. A point that passed through the surface since "
          "then sticks where it crossed it. Connect the stored initial position");
  b.add_input<decl::Bool>("Release"_ustr)
      .default_value(false)
      .hide_value()
      .evaluated_geometry_field()
      .description("Stuck points where this is true are released and move freely again");
  {
    auto &p = b.add_panel("Sticking"_ustr);
    p.add_input<decl::Float>("Stick Distance"_ustr)
        .default_value(0.01f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .evaluated_geometry_field()
        .description("Points closer than this to the surface stick to it");
    p.add_input<decl::Float>("Offset"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .evaluated_geometry_field()
        .description(
            "Distance of stuck points from the surface along its normal, for example the point "
            "radius. Negative values go inside");
    p.add_input<decl::Bool>("Keep Distance"_ustr)
        .default_value(false)
        .description("Stuck points keep the distance from the surface they had when they stuck, "
                     "instead of being put on it");
    p.add_input<decl::Bool>("Attach Pieces"_ustr)
        .default_value(false)
        .description("When one vertex of a connected mesh piece sticks, the whole piece attaches "
                     "where it is and keeps its shape on the surface");
    p.add_input<decl::Float>("Stickiness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .description("Chance that a point sticks when it touches the surface");
    p.add_input<decl::Int>("Seed"_ustr)
        .description("Changes which points stick when Stickiness is below 1. Use the frame to vary "
                     "it over time");
  }
  {
    auto &p = b.add_panel("Surface"_ustr).default_closed(true);
    p.add_input<decl::String>("UV Map"_ustr)
        .default_value("UVMap")
        .description(
            "UV map of the surface used to remember where a point stuck. It should not have "
            "overlapping faces. Without it, the triangle is remembered, which needs the surface "
            "topology to stay the same");
  }
}

struct Surface {
  const Mesh *mesh;
  Span<float3> positions;
  Span<int> corner_verts;
  Span<int3> corner_tris;
  VArraySpan<float2> uvs;
  const bke::bvh::Tree *tree;
  std::optional<geometry::ReverseUVSampler> reverse_uv;

  bool has_uv() const
  {
    return reverse_uv.has_value();
  }

  float3 position(const int tri, const float3 &bary) const
  {
    const int3 &t = corner_tris[tri];
    return bary[0] * positions[corner_verts[t[0]]] + bary[1] * positions[corner_verts[t[1]]] +
           bary[2] * positions[corner_verts[t[2]]];
  }

  float3 normal(const int tri) const
  {
    const int3 &t = corner_tris[tri];
    return math::normalize(math::cross(
        positions[corner_verts[t[1]]] - positions[corner_verts[t[0]]],
        positions[corner_verts[t[2]]] - positions[corner_verts[t[0]]]));
  }

  float2 uv(const int tri, const float3 &bary) const
  {
    const int3 &t = corner_tris[tri];
    return bary[0] * uvs[t[0]] + bary[1] * uvs[t[1]] + bary[2] * uvs[t[2]];
  }
};

static float random_float(const int index, const int seed)
{
  uint32_t hash = uint32_t(index) * 0x9e3779b1u ^ (uint32_t(seed) * 0x85ebca6bu + 0x2545f491u);
  hash ^= hash >> 16;
  hash *= 0x7feb352du;
  hash ^= hash >> 15;
  hash *= 0x846ca68bu;
  hash ^= hash >> 16;
  return float(hash >> 8) * (1.0f / 16777216.0f);
}

struct Settings {
  Field<bool> selection;
  Field<float3> previous_position;
  Field<float> stick_distance;
  Field<float> offset;
  Field<float> stickiness;
  Field<bool> release;
  int seed;
  bool keep_distance;
  bool attach_pieces;
};

/** Connected pieces of a mesh, as a piece index per vertex. */
static Array<int> mesh_pieces(const Mesh &mesh)
{
  DisjointSet<int> set(mesh.verts_num);
  for (const int2 &edge : mesh.edges()) {
    set.join(edge[0], edge[1]);
  }
  Array<int> pieces(mesh.verts_num);
  for (const int i : pieces.index_range()) {
    pieces[i] = set.find_root(i);
  }
  return pieces;
}

static void stick_points(const fn::FieldContext &context,
                         MutableSpan<float3> positions,
                         bke::MutableAttributeAccessor attributes,
                         const Surface &surface,
                         const Settings &settings,
                         const Span<int> pieces)
{
  const int points_num = positions.size();
  fn::FieldEvaluator evaluator(context, points_num);
  evaluator.add(settings.selection);
  evaluator.add(settings.previous_position);
  evaluator.add(settings.stick_distance);
  evaluator.add(settings.offset);
  evaluator.add(settings.stickiness);
  evaluator.add(settings.release);
  evaluator.evaluate();
  const VArraySpan<bool> selection = evaluator.get_evaluated<bool>(0);
  const VArraySpan<float3> previous = evaluator.get_evaluated<float3>(1);
  const VArraySpan<float> stick_distances = evaluator.get_evaluated<float>(2);
  const VArraySpan<float> offsets = evaluator.get_evaluated<float>(3);
  const VArraySpan<float> stickiness = evaluator.get_evaluated<float>(4);
  const VArraySpan<bool> release = evaluator.get_evaluated<bool>(5);

  bke::SpanAttributeWriter<bool> stuck = attributes.lookup_or_add_for_write_span<bool>(
      "stuck", AttrDomain::Point);
  bke::SpanAttributeWriter<float2> stick_uv = attributes.lookup_or_add_for_write_span<float2>(
      "stick_uv", AttrDomain::Point);
  bke::SpanAttributeWriter<int> stick_tri = attributes.lookup_or_add_for_write_span<int>(
      "stick_tri", AttrDomain::Point);
  bke::SpanAttributeWriter<float3> stick_bary = attributes.lookup_or_add_for_write_span<float3>(
      "stick_bary", AttrDomain::Point);
  bke::SpanAttributeWriter<float> stick_offset = attributes.lookup_or_add_for_write_span<float>(
      "stick_offset", AttrDomain::Point);
  if (!stuck || !stick_uv || !stick_tri || !stick_bary || !stick_offset) {
    return;
  }
  const int tris_num = surface.corner_tris.size();

  /* Remembers where point i is attached and moves it there. */
  const auto attach = [&](const int i, const int tri, const float3 &bary, const float distance) {
    stuck.span[i] = true;
    stick_tri.span[i] = tri;
    stick_bary.span[i] = bary;
    if (surface.has_uv()) {
      stick_uv.span[i] = surface.uv(tri, bary);
    }
    stick_offset.span[i] = distance;
    positions[i] = surface.position(tri, bary) + surface.normal(tri) * (distance + offsets[i]);
  };

  Array<bool> newly_stuck(points_num, false);
  threading::parallel_for(IndexRange(points_num), 512, [&](const IndexRange range) {
    for (const int i : range) {
      if (stuck.span[i] && release[i]) {
        stuck.span[i] = false;
      }
      if (stuck.span[i]) {
        /* Follow the surface: find where the point is attached now. */
        int tri = stick_tri.span[i];
        float3 bary = stick_bary.span[i];
        if (surface.has_uv()) {
          const geometry::ReverseUVSampler::Result result = surface.reverse_uv->sample(
              stick_uv.span[i]);
          if (result.type != geometry::ReverseUVSampler::ResultType::Ok) {
            /* The UV is not on the surface anymore, release the point. */
            stuck.span[i] = false;
            continue;
          }
          tri = result.tri_index;
          bary = result.bary_weights;
        }
        else if (tri < 0 || tri >= tris_num) {
          stuck.span[i] = false;
          continue;
        }
        positions[i] = surface.position(tri, bary) +
                       surface.normal(tri) * (stick_offset.span[i] + offsets[i]);
        continue;
      }
      if (!selection[i] || release[i]) {
        continue;
      }

      /* Did the point pass through the surface since the previous position? */
      int tri = -1;
      float3 bary;
      float distance = 0.0f;
      const float3 motion = positions[i] - previous[i];
      const float motion_length = math::length(motion);
      if (motion_length > 1.0e-9f) {
        const bke::bvh::Ray ray(previous[i], motion / motion_length, motion_length);
        if (const std::optional<bke::bvh::RayHit> hit = surface.tree->ray_intersect(ray)) {
          tri = hit->index;
          bary = hit->bary_coord;
        }
      }
      /* Otherwise, is it close enough to the surface? */
      if (tri == -1 && stick_distances[i] > 0.0f) {
        if (const std::optional<bke::bvh::ClosestPointResult> nearest =
                surface.tree->closest_point(positions[i], stick_distances[i]))
        {
          tri = int(nearest->index);
          bary = nearest->bary_coord;
          distance = math::dot(positions[i] - nearest->position, surface.normal(tri));
        }
      }
      if (tri == -1) {
        continue;
      }
      if (stickiness[i] < 1.0f && random_float(i, settings.seed) >= stickiness[i]) {
        continue;
      }
      attach(i, tri, bary, settings.keep_distance ? distance : 0.0f);
      newly_stuck[i] = true;
    }
  });

  if (!pieces.is_empty()) {
    /* The rest of a touched piece attaches where it is, so the piece keeps its shape. */
    Set<int> touched;
    for (const int i : IndexRange(points_num)) {
      if (newly_stuck[i]) {
        touched.add(pieces[i]);
      }
    }
    if (!touched.is_empty()) {
      threading::parallel_for(IndexRange(points_num), 512, [&](const IndexRange range) {
        for (const int i : range) {
          if (stuck.span[i] || !touched.contains(pieces[i])) {
            continue;
          }
          if (const std::optional<bke::bvh::ClosestPointResult> nearest =
                  surface.tree->closest_point(positions[i]))
          {
            const int tri = int(nearest->index);
            const float distance = math::dot(positions[i] - nearest->position,
                                             surface.normal(tri));
            attach(i, tri, nearest->bary_coord, distance - offsets[i]);
          }
        }
      });
    }
  }
  stuck.finish();
  stick_uv.finish();
  stick_tri.finish();
  stick_bary.finish();
  stick_offset.finish();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Points"_ustr);
  const GeometrySet surface_set = params.extract_input<GeometrySet>("Surface"_ustr);
  const std::string uv_name = params.extract_input<std::string>("UV Map"_ustr);
  Settings settings;
  settings.selection = params.extract_input<Field<bool>>("Selection"_ustr);
  settings.previous_position = params.extract_input<Field<float3>>("Previous Position"_ustr);
  settings.stick_distance = params.extract_input<Field<float>>("Stick Distance"_ustr);
  settings.offset = params.extract_input<Field<float>>("Offset"_ustr);
  settings.stickiness = params.extract_input<Field<float>>("Stickiness"_ustr);
  settings.release = params.extract_input<Field<bool>>("Release"_ustr);
  settings.seed = params.extract_input<int>("Seed"_ustr);
  settings.keep_distance = params.extract_input<bool>("Keep Distance"_ustr);
  settings.attach_pieces = params.extract_input<bool>("Attach Pieces"_ustr);

  const Mesh *surface_mesh = surface_set.get_mesh();
  if (surface_mesh == nullptr || surface_mesh->faces_num == 0) {
    params.set_output("Points"_ustr, std::move(geometry_set));
    return;
  }
  const bke::AttributeAccessor surface_attributes = surface_mesh->attributes();
  const std::optional<bke::AttributeMetaData> uv_meta = surface_attributes.lookup_meta_data(
      uv_name);
  const bool use_uv = uv_meta && uv_meta->domain == AttrDomain::Corner &&
                      uv_meta->data_type == bke::AttrType::Float2;
  if (uv_meta && !use_uv) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("The UV map must be a 2D vector on face corners, the triangle is "
                                  "remembered instead"));
  }

  Surface surface;
  surface.mesh = surface_mesh;
  surface.positions = surface_mesh->vert_positions();
  surface.corner_verts = surface_mesh->corner_verts();
  surface.corner_tris = surface_mesh->corner_tris();
  surface.tree = &surface_mesh->bvh_tris();
  if (use_uv) {
    surface.uvs = *surface_attributes.lookup<float2>(uv_name, AttrDomain::Corner);
    surface.reverse_uv.emplace(surface.uvs, surface.corner_tris);
  }

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (geometry_set.has_pointcloud()) {
      PointCloud &points = *geometry_set.get_pointcloud_for_write();
      const bke::PointCloudFieldContext context(points);
      stick_points(context,
                   points.positions_for_write(),
                   points.attributes_for_write(),
                   surface,
                   settings,
                   {});
      points.tag_positions_changed();
    }
    if (geometry_set.has_mesh()) {
      Mesh &mesh = *geometry_set.get_mesh_for_write();
      const bke::MeshFieldContext context(mesh, AttrDomain::Point);
      stick_points(context,
                   mesh.vert_positions_for_write(),
                   mesh.attributes_for_write(),
                   surface,
                   settings,
                   settings.attach_pieces ? mesh_pieces(mesh).as_span() : Span<int>());
      mesh.tag_positions_changed();
    }
  });

  params.set_output("Points"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeStick"_ustr);
  ntype.ui_name = "Attach to Surface";
  ntype.ui_description =
      "Make points or meshes that hit a surface stick to it and follow it when it moves or "
      "deforms";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_stick_cc
