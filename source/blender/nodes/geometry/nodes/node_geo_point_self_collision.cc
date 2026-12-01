/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Point Self Collision: pushes overlapping points apart, for use in a position based dynamics
 * simulation. Points are spheres with a radius. Contacts are found once with a spatial hash and
 * then solved for a number of iterations in parallel (Jacobi style, corrections are averaged).
 * Friction uses the previous position to find how far the points slid along each other this step.
 */

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_mesh_mapping.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_point_self_collision_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Mesh})
      .description("Point cloud or mesh whose points collide with each other");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Pin"_ustr)
      .default_value(false)
      .hide_value()
      .evaluated_geometry_field()
      .description("Pinned points are not moved, other points are pushed away from them");
  b.add_input<decl::Float>("Radius"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field()
      .description("Radius of each point. Two points collide when closer than their radii sum");
  b.add_input<decl::Vector>("Previous Position"_ustr)
      .evaluated_geometry_field()
      .default_input_type(NODE_DEFAULT_INPUT_POSITION_FIELD)
      .hide_value()
      .description(
          "Position at the start of the time step. Needed for friction, connect the stored "
          "initial position");
  {
    auto &p = b.add_panel("Collision"_ustr);
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.2f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description(
            "How much of the sliding between touching points is removed. 0 is slippery, 1 makes "
            "touching points stick");
    p.add_input<decl::Float>("Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How much of the overlap is removed in each iteration");
    p.add_input<decl::Int>("Iterations"_ustr)
        .default_value(4)
        .min(1)
        .max(100)
        .description("More iterations resolve dense piles of points better, but are slower");
    p.add_input<decl::Bool>("Ignore Connected"_ustr)
        .default_value(true)
        .description("Points that share a mesh edge do not collide with each other");
  }
}

struct Contacts {
  Array<int> offsets;
  Array<int> others;
};

/**
 * Find possible contacts once. The search is slightly larger than the contact distance, so that
 * contacts created while solving are still found.
 */
static Contacts find_contacts(const Span<float3> positions,
                              const Span<float> radii,
                              const float max_radius,
                              const GroupedSpan<int> vert_to_edge,
                              const Span<int2> edges)
{
  const int points_num = positions.size();
  const float margin = 0.5f * max_radius;
  const PointHash hash(positions, 2.0f * max_radius + margin);

  const auto connected = [&](const int a, const int b) {
    if (vert_to_edge.is_empty()) {
      return false;
    }
    for (const int edge : vert_to_edge[a]) {
      if (edges[edge][0] == b || edges[edge][1] == b) {
        return true;
      }
    }
    return false;
  };

  const auto foreach_contact = [&](const int i, const auto &fn) {
    hash.foreach_in_radius(
        positions[i], radii[i] + max_radius + margin, [&](const int j, const float distance_sq) {
          if (j == i) {
            return;
          }
          const float reach = radii[i] + radii[j] + margin;
          if (distance_sq < reach * reach && !connected(i, j)) {
            fn(j);
          }
        });
  };

  Contacts contacts;
  contacts.offsets.reinitialize(points_num + 1);
  threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      int count = 0;
      foreach_contact(i, [&](const int /*j*/) { count++; });
      contacts.offsets[i] = count;
    }
  });
  const OffsetIndices<int> offsets = offset_indices::accumulate_counts_to_offsets(
      contacts.offsets);
  contacts.others.reinitialize(offsets.total_size());
  threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      int *dst = contacts.others.data() + offsets[i].start();
      foreach_contact(i, [&](const int j) { *dst++ = j; });
    }
  });
  return contacts;
}

static float3 separation_direction(const float3 &delta, const float distance, int i, int j)
{
  if (distance > 1.0e-9f) {
    return delta / distance;
  }
  /* Points on top of each other, separate them along a fixed axis in opposite directions. */
  return float3(i < j ? -1.0f : 1.0f, 0.0f, 0.0f);
}

static void solve(MutableSpan<float3> positions,
                  const Span<float3> previous_positions,
                  const Span<float> radii,
                  const Span<float> inv_mass,
                  const Contacts &contacts,
                  const float friction,
                  const float stiffness,
                  const int iterations)
{
  const OffsetIndices<int> offsets(contacts.offsets);
  const int points_num = positions.size();
  Array<float3> buffer(points_num);
  MutableSpan<float3> src = positions;
  MutableSpan<float3> dst = buffer;

  /* Each point's share of a push, from the inverse masses. */
  const auto weight_ratio = [&](const int i, const int j) {
    const float w = inv_mass[i] + inv_mass[j];
    return w > 0.0f ? inv_mass[i] / w : 0.0f;
  };

  for ([[maybe_unused]] const int iteration : IndexRange(iterations)) {
    threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        float3 correction(0.0f);
        int count = 0;
        for (const int j : contacts.others.as_span().slice(offsets[i])) {
          const float3 delta = src[i] - src[j];
          const float rest = radii[i] + radii[j];
          const float distance_sq = math::length_squared(delta);
          if (distance_sq >= rest * rest) {
            continue;
          }
          const float distance = std::sqrt(distance_sq);
          const float3 normal = separation_direction(delta, distance, i, j);
          correction += normal * ((rest - distance) * weight_ratio(i, j));
          count++;
        }
        dst[i] = count == 0 ? src[i] : src[i] + correction * (stiffness / float(count));
      }
    });
    std::swap(src, dst);
  }

  if (friction > 0.0f) {
    threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        float3 correction(0.0f);
        int count = 0;
        for (const int j : contacts.others.as_span().slice(offsets[i])) {
          const float3 delta = src[i] - src[j];
          const float rest = radii[i] + radii[j];
          /* Small tolerance, points that were just separated are exactly touching. */
          const float touch = rest * 1.01f;
          const float distance_sq = math::length_squared(delta);
          if (distance_sq >= touch * touch) {
            continue;
          }
          const float distance = std::sqrt(distance_sq);
          const float3 normal = separation_direction(delta, distance, i, j);
          const float3 slide = (src[i] - previous_positions[i]) -
                               (src[j] - previous_positions[j]);
          const float3 tangential = slide - normal * math::dot(slide, normal);
          correction -= tangential * weight_ratio(i, j);
          count++;
        }
        dst[i] = count == 0 ? src[i] : src[i] + correction * (friction / float(count));
      }
    });
    std::swap(src, dst);
  }

  if (src.data() != positions.data()) {
    positions.copy_from(src);
  }
}

struct Settings {
  Field<bool> pin;
  Field<float> radius;
  Field<float3> previous_position;
  float friction;
  float stiffness;
  int iterations;
  bool ignore_connected;
};

static void collide_points(const fn::FieldContext &context,
                           const bke::AttributeAccessor attributes,
                           MutableSpan<float3> positions,
                           const GroupedSpan<int> vert_to_edge,
                           const Span<int2> edges,
                           const Settings &settings)
{
  const int points_num = positions.size();
  fn::FieldEvaluator evaluator(context, points_num);
  evaluator.add(settings.pin);
  evaluator.add(settings.radius);
  evaluator.add(settings.previous_position);
  evaluator.evaluate();
  const VArray<bool> pins = evaluator.get_evaluated<bool>(0);
  const VArraySpan<float> radii = evaluator.get_evaluated<float>(1);
  const VArraySpan<float3> previous_positions = evaluator.get_evaluated<float3>(2);
  /* Houdini's per point controls: heavier points are pushed less, and a mass of zero or the
   * stopped attribute keep a point still, like a pin. */
  const VArraySpan<float> masses = *attributes.lookup_or_default<float>(
      "mass", AttrDomain::Point, 1.0f);
  const VArraySpan<int> stopped = *attributes.lookup_or_default<int>(
      "stopped", AttrDomain::Point, 0);
  Array<float> inv_mass(points_num);
  for (const int i : IndexRange(points_num)) {
    inv_mass[i] = (pins[i] || stopped[i] != 0 || !(masses[i] > 0.0f)) ? 0.0f : 1.0f / masses[i];
  }

  float max_radius = 0.0f;
  for (const float radius : radii) {
    max_radius = std::max(max_radius, radius);
  }
  if (max_radius <= 0.0f) {
    return;
  }
  const Contacts contacts = find_contacts(positions, radii, max_radius, vert_to_edge, edges);
  if (contacts.others.is_empty()) {
    return;
  }
  solve(positions,
        previous_positions,
        radii,
        inv_mass,
        contacts,
        settings.friction,
        settings.stiffness,
        settings.iterations);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  Settings settings;
  settings.pin = params.extract_input<Field<bool>>("Pin"_ustr);
  settings.radius = params.extract_input<Field<float>>("Radius"_ustr);
  settings.previous_position = params.extract_input<Field<float3>>("Previous Position"_ustr);
  settings.friction = std::clamp(params.extract_input<float>("Friction"_ustr), 0.0f, 1.0f);
  settings.stiffness = std::clamp(params.extract_input<float>("Stiffness"_ustr), 0.0f, 1.0f);
  settings.iterations = std::max(params.extract_input<int>("Iterations"_ustr), 1);
  settings.ignore_connected = params.extract_input<bool>("Ignore Connected"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (geometry_set.has_pointcloud()) {
      PointCloud &points = *geometry_set.get_pointcloud_for_write();
      if (points.totpoint > 1) {
        const bke::PointCloudFieldContext context(points);
        collide_points(
            context, points.attributes(), points.positions_for_write(), {}, {}, settings);
        points.tag_positions_changed();
      }
    }
    if (geometry_set.has_mesh()) {
      Mesh &mesh = *geometry_set.get_mesh_for_write();
      if (mesh.verts_num > 1) {
        const bke::MeshFieldContext context(mesh, AttrDomain::Point);
        const Span<int2> edges = mesh.edges();
        Array<int> offsets;
        Array<int> indices;
        GroupedSpan<int> vert_to_edge;
        if (settings.ignore_connected && !edges.is_empty()) {
          vert_to_edge = bke::mesh::build_vert_to_edge_map(
              edges, mesh.verts_num, offsets, indices);
        }
        collide_points(
            context, mesh.attributes(), mesh.vert_positions_for_write(), vert_to_edge, edges, settings);
        mesh.tag_positions_changed();
      }
    }
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodePointSelfCollision"_ustr);
  ntype.ui_name = "Point Self Collision";
  ntype.ui_description =
      "Push overlapping points apart with friction. Use in a simulation zone after moving the "
      "points";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_point_self_collision_cc
