/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Tet Deform: moves a mesh bound by Vellum Configure Tetrahedral Soft Body with the
 * simulated tetrahedra. Every vertex follows its tetrahedron by its barycentric weights, and gets
 * the interpolated velocity for motion blur.
 */

#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_tet_deform_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("The Embedded Mesh output of Vellum Configure Tetrahedral Soft Body");
  b.add_input<decl::Geometry>("Tetrahedra"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("The simulated tetrahedra from the Vellum Solver");
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet mesh_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const GeometrySet tet_set = params.extract_input<GeometrySet>("Tetrahedra"_ustr);
  const Mesh *tets_mesh = tet_set.get_mesh();
  if (tets_mesh == nullptr) {
    params.set_output("Mesh"_ustr, std::move(mesh_set));
    return;
  }
  const Span<float3> cage = tets_mesh->vert_positions();
  const OffsetIndices<int> faces = tets_mesh->faces();
  const Span<int> corner_verts = tets_mesh->corner_verts();
  const VArraySpan<float3> cage_velocity = *tets_mesh->attributes().lookup_or_default<float3>(
      vellum::velocity_name, AttrDomain::Point, float3(0.0f));
  bool missing = false;
  geometry::foreach_real_geometry(mesh_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh()) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
    const VArraySpan<int> tet = *attributes.lookup<int>("vellum_embed_tet", AttrDomain::Point);
    const VArraySpan<float3> weights = *attributes.lookup<float3>("vellum_embed_weights",
                                                                  AttrDomain::Point);
    if (tet.is_empty() || weights.is_empty()) {
      missing = true;
      return;
    }
    MutableSpan<float3> positions = mesh.vert_positions_for_write();
    bke::SpanAttributeWriter<float3> velocity =
        attributes.lookup_or_add_for_write_only_span<float3>(vellum::velocity_name,
                                                             AttrDomain::Point);
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        const int t = tet[i];
        if (t < 0 || t >= faces.size() || faces[t].size() != 4) {
          velocity.span[i] = float3(0.0f);
          continue;
        }
        const Span<int> v = corner_verts.slice(faces[t]);
        const float3 &w = weights[i];
        const float w0 = 1.0f - w.x - w.y - w.z;
        positions[i] = cage[v[0]] * w0 + cage[v[1]] * w.x + cage[v[2]] * w.y + cage[v[3]] * w.z;
        velocity.span[i] = cage_velocity[v[0]] * w0 + cage_velocity[v[1]] * w.x +
                           cage_velocity[v[2]] * w.y + cage_velocity[v[3]] * w.z;
      }
    });
    velocity.finish();
    mesh.tag_positions_changed();
  });
  if (missing) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("The mesh is not bound to tetrahedra. Use the Embedded Mesh "
                                  "output of Vellum Configure Tetrahedral Soft Body"));
  }
  params.set_output("Mesh"_ustr, std::move(mesh_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumTetDeform"_ustr);
  ntype.ui_name = "Vellum Tet Deform";
  ntype.ui_description =
      "Move a mesh bound to tetrahedra with the simulated tetrahedral soft body";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_tet_deform_cc
