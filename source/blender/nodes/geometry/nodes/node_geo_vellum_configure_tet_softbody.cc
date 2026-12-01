/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Tetrahedral Soft Body: fills a closed mesh with tetrahedra for the Vellum
 * Solver, so it behaves as a solid soft body that keeps its volume, like rubber or jelly.
 *
 * The tetrahedra come from a grid of cubes covering the mesh, each cube split into six
 * tetrahedra along its main diagonal; neighboring cubes split the same way, so the tetrahedra
 * fit together. Every tetrahedron is an elastic element (stable Neo-Hookean, solved with XPBD as
 * in Macklin and Mueller 2021): one constraint resists changes of shape and one changes of volume,
 * and they turn inverted tetrahedra back smoothly. Tetrahedra are stored as four corner faces
 * marked `vellum_tet`.
 *
 * The original mesh is output separately with every vertex bound to the tetrahedron it lies in
 * (by barycentric weights). After the simulation, Vellum Tet Deform moves it with the simulated
 * tetrahedra, so the detailed mesh, its UVs and materials never go through the solver, as with
 * Houdini's embedded tetrahedral soft bodies.
 */

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_mesh.hh"

#include "node_geo_vellum.hh"
#include "node_geo_vellum_ui.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_configure_tet_softbody_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Closed mesh to turn into a soft body");
  b.add_output<decl::Geometry>("Geometry"_ustr)
      .description("Tetrahedra for the Vellum Solver");
  b.add_output<decl::Geometry>("Embedded Mesh"_ustr)
      .propagate_all_geometry()
      .description("The original mesh bound to the tetrahedra. Deform it with Vellum Tet Deform "
                   "after the simulation");
  b.add_input<decl::Int>("Resolution"_ustr)
      .default_value(10)
      .min(1)
      .max(200)
      .description("Number of cubes of tetrahedra along the longest side of the mesh");
  b.add_input<decl::Float>("Density"_ustr)
      .default_value(1000.0f)
      .min(0.001f)
      .description("Kilograms per cubic meter");
  b.add_input<decl::Float>("Thickness"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Collision radius of the points. Zero uses a quarter of the cube size");
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Shape Stiffness"_ustr)
        .default_value(1.0e5f)
        .min(0.0f)
        .description("Resistance to changing shape, in pascals (shear modulus). About 1e3 for "
                     "jelly, 1e5 for soft rubber, 1e6 and more for hard rubber");
    p.add_input<decl::Float>("Volume Stiffness"_ustr)
        .default_value(1.0e6f)
        .min(0.0f)
        .description("Resistance to changing volume, in pascals. Ten times the shape stiffness "
                     "or more keeps the volume");
  }
}

/** Corners of the six tetrahedra of a cube, along its main diagonal, by axis permutation. */
static const int3 axis_orders[6] = {
    {0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};

static int3 offset_of(const int axis)
{
  int3 o(0);
  o[axis] = 1;
  return o;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet mesh_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const int resolution = std::clamp(params.extract_input<int>("Resolution"_ustr), 1, 200);
  const float density = std::max(params.extract_input<float>("Density"_ustr), 1.0e-3f);
  float thickness = std::max(params.extract_input<float>("Thickness"_ustr), 0.0f);
  const float shear = std::max(params.extract_input<float>("Shape Stiffness"_ustr), 0.0f);
  const float bulk = std::max(params.extract_input<float>("Volume Stiffness"_ustr), 0.0f);

  const Mesh *mesh = mesh_set.get_mesh();
  if (mesh == nullptr || mesh->verts_num == 0 || mesh->faces_num == 0) {
    params.set_output("Geometry"_ustr, GeometrySet());
    params.set_output("Embedded Mesh"_ustr, std::move(mesh_set));
    return;
  }
  const Span<float3> positions = mesh->vert_positions();
  const Bounds<float3> bounds = *bounds::min_max(positions);
  const float3 size = math::max(bounds.max - bounds.min, float3(1.0e-6f));
  const float h = math::reduce_max(size) / float(resolution);
  if (thickness <= 0.0f) {
    thickness = 0.25f * h;
  }
  const float3 origin = bounds.min - float3(1.0e-4f * h);
  const int3 cells = math::max(int3(math::ceil((size + float3(2.0e-4f * h)) / h)), int3(1));
  const int64_t cells_num = int64_t(cells.x) * cells.y * cells.z;
  if (cells_num > 4'000'000) {
    params.error_message_add(NodeWarningType::Error, TIP_("Too many tetrahedra, lower the resolution"));
    params.set_output("Geometry"_ustr, GeometrySet());
    params.set_output("Embedded Mesh"_ustr, std::move(mesh_set));
    return;
  }
  const auto cell_index = [&](const int3 &c) {
    return (int64_t(c.z) * cells.y + c.y) * cells.x + c.x;
  };
  const auto cell_of = [&](const float3 &p) {
    return math::clamp(int3(math::floor((p - origin) / h)), int3(0), cells - 1);
  };

  /* Cubes to fill: inside the mesh, near its surface, or holding one of its vertices. */
  const bke::bvh::Tree &tree = mesh->bvh_tris();
  static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                       math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                       math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
  Array<bool> used(cells_num, false);
  threading::parallel_for(IndexRange(cells.z), 1, [&](const IndexRange range) {
    for (const int z : range) {
      for (const int y : IndexRange(cells.y)) {
        for (const int x : IndexRange(cells.x)) {
          const float3 center = origin + (float3(x, y, z) + float3(0.5f)) * h;
          bool inside = tree.closest_point(center, 0.87f * h).has_value();
          if (!inside) {
            int votes = 0;
            for (const float3 &direction : directions) {
              int crossings = 0;
              tree.ray_intersect_all(bke::bvh::Ray(center, direction),
                                     [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
              votes += crossings % 2;
            }
            inside = votes >= 2;
          }
          used[cell_index(int3(x, y, z))] = inside;
        }
      }
    }
  });
  for (const float3 &p : positions) {
    used[cell_index(cell_of(p))] = true;
  }

  /* Grid corners of the used cubes become the points. */
  const int3 corners = cells + 1;
  const auto corner_index = [&](const int3 &c) {
    return (int64_t(c.z) * corners.y + c.y) * corners.x + c.x;
  };
  Map<int64_t, int> point_of_corner;
  Vector<float3> points;
  Vector<int4> tets;
  /* First tetrahedron of each used cube, -1 for unused. */
  Array<int> first_tet(cells_num, -1);
  for (const int z : IndexRange(cells.z)) {
    for (const int y : IndexRange(cells.y)) {
      for (const int x : IndexRange(cells.x)) {
        const int3 c(x, y, z);
        if (!used[cell_index(c)]) {
          continue;
        }
        const auto point = [&](const int3 &corner) {
          return point_of_corner.lookup_or_add_cb(corner_index(corner), [&]() {
            points.append(origin + float3(corner) * h);
            return int(points.size() - 1);
          });
        };
        first_tet[cell_index(c)] = tets.size();
        for (const int3 &order : axis_orders) {
          const int3 v1 = c + offset_of(order[0]);
          const int3 v2 = v1 + offset_of(order[1]);
          tets.append(int4(point(c), point(v1), point(v2), point(c + int3(1))));
        }
      }
    }
  }

  /* Bind the original vertices: the tetrahedron of a point in a cube follows from the order of
   * its coordinates in the cube, and the weights are their differences. */
  GeometrySet embedded_set = mesh_set;
  {
    Mesh &embedded = *embedded_set.get_mesh_for_write();
    bke::MutableAttributeAccessor attributes = embedded.attributes_for_write();
    bke::SpanAttributeWriter<int> tet_attr = attributes.lookup_or_add_for_write_only_span<int>(
        "vellum_embed_tet", AttrDomain::Point);
    bke::SpanAttributeWriter<float3> weights =
        attributes.lookup_or_add_for_write_only_span<float3>("vellum_embed_weights",
                                                             AttrDomain::Point);
    const Span<float3> embedded_positions = embedded.vert_positions();
    threading::parallel_for(embedded_positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        const float3 &p = embedded_positions[i];
        const int3 c = cell_of(p);
        const float3 u = math::clamp((p - origin) / h - float3(c), float3(0.0f), float3(1.0f));
        /* Axes by decreasing coordinate. */
        int3 order(0, 1, 2);
        if (u[order[0]] < u[order[1]]) {
          std::swap(order[0], order[1]);
        }
        if (u[order[1]] < u[order[2]]) {
          std::swap(order[1], order[2]);
        }
        if (u[order[0]] < u[order[1]]) {
          std::swap(order[0], order[1]);
        }
        int k = 0;
        for (; k < 6; k++) {
          if (axis_orders[k] == order) {
            break;
          }
        }
        tet_attr.span[i] = first_tet[cell_index(c)] + k;
        /* Weights of the corners v1, v2, v3; v0 gets the rest. */
        weights.span[i] = float3(u[order[0]] - u[order[1]], u[order[1]] - u[order[2]], u[order[2]]);
      }
    });
    tet_attr.finish();
    weights.finish();
  }

  /* The tetrahedra mesh: one four corner face per tetrahedron. */
  Mesh *result = bke::mesh_new_no_attributes(points.size(), 0, tets.size(), tets.size() * 4);
  result->vert_positions_for_write().copy_from(points);
  MutableSpan<int> face_offsets = result->face_offsets_for_write();
  MutableSpan<int> corner_verts = result->corner_verts_for_write();
  for (const int t : tets.index_range()) {
    face_offsets[t] = t * 4;
    for (const int k : IndexRange(4)) {
      corner_verts[t * 4 + k] = tets[t][k];
    }
  }
  face_offsets.last() = tets.size() * 4;
  bke::mesh_calc_edges(*result, false, false);
  /* The two diagonals each face misses. */
  Vector<int2> pairs;
  for (const int4 &t : tets) {
    pairs.append(int2(t[0], t[2]));
    pairs.append(int2(t[1], t[3]));
  }
  vellum::append_edges(*result, vellum::filter_new_pairs(*result, pairs));

  bke::MutableAttributeAccessor attributes = result->attributes_for_write();
  /* Mass from the volume of the tetrahedra around each point. */
  bke::SpanAttributeWriter<float> mass = attributes.lookup_or_add_for_write_only_span<float>(
      vellum::mass_name, AttrDomain::Point);
  mass.span.fill(0.0f);
  const float tet_mass = density * h * h * h / 6.0f;
  for (const int4 &t : tets) {
    for (const int k : IndexRange(4)) {
      mass.span[t[k]] += tet_mass * 0.25f;
    }
  }
  mass.finish();
  bke::SpanAttributeWriter<bool> is_tet = attributes.lookup_or_add_for_write_only_span<bool>(
      vellum::tet_name, AttrDomain::Face);
  is_tet.span.fill(true);
  is_tet.finish();
  bke::SpanAttributeWriter<float> tet_rest = attributes.lookup_or_add_for_write_only_span<float>(
      vellum::tet_rest_volume_name, AttrDomain::Face);
  std::array<bke::SpanAttributeWriter<float3>, 3> inv_rest;
  for (const int k : IndexRange(3)) {
    inv_rest[k] = attributes.lookup_or_add_for_write_only_span<float3>(
        vellum::tet_inv_rest_names[k], AttrDomain::Face);
  }
  for (const int t : tets.index_range()) {
    const int4 &v = tets[t];
    float3x3 rest;
    rest[0] = points[v[1]] - points[v[0]];
    rest[1] = points[v[2]] - points[v[0]];
    rest[2] = points[v[3]] - points[v[0]];
    tet_rest.span[t] = math::determinant(rest) / 6.0f;
    const float3x3 inverse = math::invert(rest);
    for (const int k : IndexRange(3)) {
      inv_rest[k].span[t] = inverse[k];
    }
  }
  tet_rest.finish();
  for (bke::SpanAttributeWriter<float3> &writer : inv_rest) {
    writer.finish();
  }
  bke::SpanAttributeWriter<float> shear_attr =
      attributes.lookup_or_add_for_write_only_span<float>(vellum::tet_shear_name, AttrDomain::Face);
  shear_attr.span.fill(shear);
  shear_attr.finish();
  bke::SpanAttributeWriter<float> bulk_attr = attributes.lookup_or_add_for_write_only_span<float>(
      vellum::tet_bulk_name, AttrDomain::Face);
  bulk_attr.span.fill(bulk);
  bulk_attr.finish();
  vellum::set_radius(*result,
                     IndexMask(result->verts_num),
                     Array<float>(result->verts_num, thickness).as_span());

  params.set_output("Geometry"_ustr, GeometrySet::from_mesh(result));
  params.set_output("Embedded Mesh"_ustr, std::move(embedded_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureTetSoftBody"_ustr);
  ntype.ui_name = "Vellum Configure Tetrahedral Soft Body";
  ntype.ui_description =
      "Fill a closed mesh with tetrahedra that keep their shape and volume, for a solid soft "
      "body in the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_tet_softbody_cc
