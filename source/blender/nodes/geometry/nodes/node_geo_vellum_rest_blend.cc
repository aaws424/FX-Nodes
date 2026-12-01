/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Rest Blend: moves the rest state of Vellum constraints towards the current shape or a
 * target shape. Inside the simulation zone, after the solver, this makes deformation permanent
 * (plasticity). Before the zone, with a Rest Geometry, it makes the geometry want to take another
 * shape with the same points, for example to grow, shrink or morph.
 */

#include "BLI_array.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_rest_blend_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh set up with Vellum Configure nodes");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Points whose rest state changes");
  b.add_input<decl::Geometry>("Rest Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description(
          "Target shape with the same number of points. Without it, the current shape is used");
  b.add_input<decl::Float>("Blend"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("How far the rest state moves to the target. Small values inside the "
                   "simulation zone give a slow, plastic deformation");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const GeometrySet rest_set = params.extract_input<GeometrySet>("Rest Geometry"_ustr);
  const float blend = std::clamp(params.extract_input<float>("Blend"_ustr), 0.0f, 1.0f);

  Span<float3> rest_positions;
  if (const Mesh *mesh = rest_set.get_mesh()) {
    rest_positions = mesh->vert_positions();
  }
  else if (const PointCloud *points = rest_set.get_pointcloud()) {
    rest_positions = points->positions();
  }

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh() || blend == 0.0f) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    if (!rest_positions.is_empty() && rest_positions.size() != mesh.verts_num) {
      params.error_message_add(NodeWarningType::Warning,
                               TIP_("Rest Geometry needs the same number of points"));
      return;
    }
    const bke::MeshFieldContext context(mesh, AttrDomain::Point);
    fn::FieldEvaluator evaluator(context, mesh.verts_num);
    evaluator.add(selection_field);
    evaluator.evaluate();
    const Array<bool> selected(VArraySpan<bool>(evaluator.get_evaluated<bool>(0)));
    const Array<float3> target(rest_positions.is_empty() ? mesh.vert_positions() :
                                                           rest_positions);
    vellum::blend_rest_state(mesh, target, selected, blend);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumRestBlend"_ustr);
  ntype.ui_name = "Vellum Rest Blend";
  ntype.ui_description =
      "Move the rest state of Vellum constraints towards the current or a target shape";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_rest_blend_cc
