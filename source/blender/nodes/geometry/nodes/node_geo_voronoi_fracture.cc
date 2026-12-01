/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Voronoi Fracture: cuts a closed mesh into pieces, one for each seed point. The piece of a seed
 * is the part of the mesh closer to that seed than to any other. Each Voronoi cell is built as a
 * convex polyhedron by clipping a box with the planes halfway to the other seeds, then
 * intersected with the mesh by the mesh boolean.
 *
 * Output attributes: "rbd_piece" (int, point) and "inside" (bool, face) for the new cut faces.
 */

#include <atomic>

#include <fmt/format.h>

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"

#include "GEO_join_geometries.hh"
#include "GEO_mesh_boolean.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_voronoi_fracture_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Closed mesh to fracture");
  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Mesh})
      .description("Seed points, one piece is made for each. Use Distribute Points in Volume or "
                   "on Faces to make them");
  b.add_input<decl::Float>("Cut Plane Offset"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Moves every cut inwards by this distance, leaving small gaps between pieces");
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry();
}

/** A convex polyhedron as a list of faces with outward winding. */
using Polygon = Vector<float3>;
using Polyhedron = Vector<Polygon>;

static Polyhedron box_polyhedron(const float3 &min, const float3 &max)
{
  const float3 c[8] = {
      {min.x, min.y, min.z},
      {max.x, min.y, min.z},
      {max.x, max.y, min.z},
      {min.x, max.y, min.z},
      {min.x, min.y, max.z},
      {max.x, min.y, max.z},
      {max.x, max.y, max.z},
      {min.x, max.y, max.z},
  };
  const int faces[6][4] = {
      {0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {2, 3, 7, 6}, {1, 2, 6, 5}, {0, 4, 7, 3}};
  Polyhedron result;
  for (const auto &face : faces) {
    result.append({c[face[0]], c[face[1]], c[face[2]], c[face[3]]});
  }
  return result;
}

/** Keep the part of the polyhedron where dot(x - point, normal) <= 0, and close the cut. */
static void clip(Polyhedron &polyhedron,
                 const float3 &point,
                 const float3 &normal,
                 const float tolerance)
{
  const auto side = [&](const float3 &x) { return math::dot(x - point, normal); };
  Polyhedron result;
  Vector<float3> cut_points;
  for (const Polygon &polygon : polyhedron) {
    Polygon clipped;
    for (const int i : polygon.index_range()) {
      const float3 &a = polygon[i];
      const float3 &b = polygon[(i + 1) % polygon.size()];
      const float da = side(a);
      const float db = side(b);
      if (da <= 0.0f) {
        clipped.append(a);
      }
      if ((da < 0.0f && db > 0.0f) || (da > 0.0f && db < 0.0f)) {
        const float3 x = math::interpolate(a, b, da / (da - db));
        clipped.append(x);
        cut_points.append(x);
      }
      else if (da == 0.0f) {
        cut_points.append(a);
      }
    }
    if (clipped.size() >= 3) {
      result.append(std::move(clipped));
    }
  }
  /* Merge duplicate cut points, then sort them around their center to form the cap. */
  Vector<float3> unique;
  for (const float3 &x : cut_points) {
    bool found = false;
    for (const float3 &u : unique) {
      if (math::distance_squared(x, u) < tolerance * tolerance) {
        found = true;
        break;
      }
    }
    if (!found) {
      unique.append(x);
    }
  }
  if (unique.size() >= 3) {
    float3 center(0.0f);
    for (const float3 &u : unique) {
      center += u;
    }
    center /= float(unique.size());
    const float3 axis_u = math::normalize(unique[0] - center);
    const float3 axis_v = math::cross(normal, axis_u);
    std::sort(unique.begin(), unique.end(), [&](const float3 &a, const float3 &b) {
      return std::atan2(math::dot(a - center, axis_v), math::dot(a - center, axis_u)) <
             std::atan2(math::dot(b - center, axis_v), math::dot(b - center, axis_u));
    });
    result.append(std::move(unique));
  }
  polyhedron = std::move(result);
}

/** Build a closed mesh from the polyhedron, merging shared corners. */
static Mesh *polyhedron_to_mesh(const Polyhedron &polyhedron, const float tolerance)
{
  Vector<float3> verts;
  Vector<int> corner_verts;
  Vector<int> face_sizes;
  const auto vert_index = [&](const float3 &x) {
    for (const int i : verts.index_range()) {
      if (math::distance_squared(verts[i], x) < tolerance * tolerance) {
        return i;
      }
    }
    verts.append(x);
    return int(verts.size() - 1);
  };
  for (const Polygon &polygon : polyhedron) {
    Vector<int> face;
    for (const float3 &x : polygon) {
      const int v = vert_index(x);
      if (face.is_empty() || (face.last() != v && face.first() != v)) {
        face.append(v);
      }
    }
    if (face.size() >= 3) {
      corner_verts.extend(face);
      face_sizes.append(face.size());
    }
  }
  Mesh *mesh = BKE_mesh_new_nomain(verts.size(), 0, face_sizes.size(), corner_verts.size());
  mesh->vert_positions_for_write().copy_from(verts);
  mesh->corner_verts_for_write().copy_from(corner_verts);
  MutableSpan<int> offsets = mesh->face_offsets_for_write();
  int offset = 0;
  for (const int i : face_sizes.index_range()) {
    offsets[i] = offset;
    offset += face_sizes[i];
  }
  offsets.last() = offset;
  bke::mesh_calc_edges(*mesh, false, false);
  /* Mark all faces of the cell as inside faces. The boolean keeps this on the cut faces. */
  bke::SpanAttributeWriter<bool> inside =
      mesh->attributes_for_write().lookup_or_add_for_write_span<bool>("inside",
                                                                      AttrDomain::Face);
  inside.span.fill(true);
  inside.finish();
  return mesh;
}

static float signed_volume(const Mesh &mesh)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  double volume = 0.0;
  for (const int3 &tri : mesh.corner_tris()) {
    volume += math::dot(positions[corner_verts[tri[0]]],
                        math::cross(positions[corner_verts[tri[1]]],
                                    positions[corner_verts[tri[2]]])) /
              6.0;
  }
  return float(volume);
}

static Mesh *intersect(const Mesh &mesh,
                       const Mesh &cell,
                       const float4x4 &cell_transform,
                       const geometry::boolean::Solver solver)
{
  const Mesh *operands[2] = {&mesh, &cell};
  const float4x4 transforms[2] = {float4x4::identity(), cell_transform};
  geometry::boolean::BooleanOpParameters op_params;
  op_params.boolean_mode = geometry::boolean::Operation::Intersect;
  geometry::boolean::BooleanError error;
  Mesh *result = geometry::boolean::mesh_boolean(Span<const Mesh *>(operands, 2),
                                                 Span<float4x4>(transforms, 2),
                                                 {},
                                                 op_params,
                                                 solver,
                                                 nullptr,
                                                 &error);
  if (result && error.type != geometry::boolean::BooleanErrorType::NoError) {
    BKE_id_free(nullptr, result);
    return nullptr;
  }
  return result;
}

/**
 * Cut out the piece of one seed. Returns null when the piece is empty or could not be made, which
 * `r_failed` tells apart.
 */
static Mesh *fracture_piece(const Mesh &mesh,
                            const Span<float3> seeds,
                            const int seed,
                            const Bounds<float3> &bounds,
                            const Span<int> order,
                            const float offset,
                            bool &r_failed)
{
  r_failed = false;
  /* The cell is built around its seed, where float precision is best, and moved into place by
   * the boolean. Tolerances scale with the size of the object. */
  const float3 &center = seeds[seed];
  const float tolerance = std::max(math::distance(bounds.min, bounds.max) * 1.0e-6f, 1.0e-7f);
  Polyhedron cell = box_polyhedron(bounds.min - center, bounds.max - center);
  for (const int other : order) {
    if (other == seed) {
      continue;
    }
    const float3 delta = seeds[other] - center;
    const float distance = math::length(delta);
    if (distance < tolerance) {
      continue;
    }
    /* No plane farther than the farthest corner of the cell can cut it. */
    float radius = 0.0f;
    for (const Polygon &polygon : cell) {
      for (const float3 &x : polygon) {
        radius = std::max(radius, math::length(x));
      }
    }
    if (distance * 0.5f > radius) {
      break;
    }
    const float3 normal = delta / distance;
    clip(cell, normal * (distance * 0.5f - offset), normal, tolerance);
    if (cell.size() < 4) {
      return nullptr;
    }
  }
  Mesh *cell_mesh = polyhedron_to_mesh(cell, tolerance);
  const float cell_volume = signed_volume(*cell_mesh);
  const float4x4 cell_transform = math::from_location<float4x4>(center);

  /* A piece can never be larger than its cell. A larger result means the boolean failed, so try
   * the exact solver, and give up on this piece if that fails too. */
  const auto valid = [&](const Mesh *result) {
    return result != nullptr && signed_volume(*result) <= cell_volume * 1.001f + 1.0e-9f;
  };
  Mesh *result = intersect(mesh, *cell_mesh, cell_transform, geometry::boolean::Solver::Manifold);
  if (!valid(result)) {
    if (result) {
      BKE_id_free(nullptr, result);
    }
    result = intersect(mesh, *cell_mesh, cell_transform, geometry::boolean::Solver::MeshArr);
    if (!valid(result)) {
      if (result) {
        BKE_id_free(nullptr, result);
      }
      result = nullptr;
      r_failed = true;
    }
  }
  BKE_id_free(nullptr, cell_mesh);
  if (result && result->verts_num == 0) {
    BKE_id_free(nullptr, result);
    return nullptr;
  }
  return result;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet mesh_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const GeometrySet points_set = params.extract_input<GeometrySet>("Points"_ustr);
  const float offset = std::max(params.extract_input<float>("Cut Plane Offset"_ustr), 0.0f);

  const Mesh *mesh = mesh_set.get_mesh();
  Span<float3> seeds;
  if (const PointCloud *points = points_set.get_pointcloud()) {
    seeds = points->positions();
  }
  else if (const Mesh *points_mesh = points_set.get_mesh()) {
    seeds = points_mesh->vert_positions();
  }
  if (mesh == nullptr || mesh->faces_num == 0 || seeds.is_empty()) {
    params.set_output("Mesh"_ustr, mesh_set);
    return;
  }

  const Bounds<float3> mesh_bounds = *bounds::min_max(mesh->vert_positions());
  Bounds<float3> bounds = mesh_bounds;
  for (const float3 &seed : seeds) {
    bounds.min = math::min(bounds.min, seed);
    bounds.max = math::max(bounds.max, seed);
  }
  const float3 pad = (bounds.max - bounds.min) * 0.1f + float3(1.0e-3f);
  bounds.min -= pad;
  bounds.max += pad;

  Array<GeometrySet> pieces(seeds.size());
  std::atomic<int> failed_count = 0;
  threading::parallel_for(seeds.index_range(), 1, [&](const IndexRange range) {
    for (const int seed : range) {
      /* Other seeds sorted by distance, so the cell can stop clipping early. */
      Array<int> order(seeds.size());
      for (const int i : order.index_range()) {
        order[i] = i;
      }
      const float3 &center = seeds[seed];
      std::sort(order.begin(), order.end(), [&](const int a, const int b) {
        return math::distance_squared(seeds[a], center) < math::distance_squared(seeds[b], center);
      });
      bool failed = false;
      Mesh *piece = fracture_piece(*mesh, seeds, seed, bounds, order, offset, failed);
      if (failed) {
        failed_count++;
      }
      if (piece == nullptr) {
        continue;
      }
      bke::SpanAttributeWriter<int> ids =
          piece->attributes_for_write().lookup_or_add_for_write_only_span<int>("rbd_piece",
                                                                               AttrDomain::Point);
      ids.span.fill(seed);
      ids.finish();
      pieces[seed] = GeometrySet::from_mesh(piece);
    }
  });

  if (failed_count > 0) {
    params.error_message_add(NodeWarningType::Warning,
                             fmt::format("{} pieces could not be cut and were left out",
                                         failed_count.load()));
  }
  GeometrySet result = geometry::join_geometries(pieces, {});
  params.set_output("Mesh"_ustr, std::move(result));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVoronoiFracture"_ustr);
  ntype.ui_name = "Voronoi Fracture";
  ntype.ui_description =
      "Cut a closed mesh into pieces around seed points, for rigid body destruction";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_voronoi_fracture_cc
