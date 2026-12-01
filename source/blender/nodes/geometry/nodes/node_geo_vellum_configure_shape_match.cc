/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Shape Match: Make each connected piece keep its shape like a soft or rigid body, for the Vellum Solver.
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_configure_shape_match_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh to add constraints to");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Points to constrain");
  b.add_input<decl::Float>("Thickness"_ustr)
      .default_value(0.01f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field()
      .description("Collision radius of each point");
  b.add_input<decl::Int>("Group ID"_ustr)
      .default_value(-1)
      .evaluated_geometry_field()
      .description("Points with the same ID of zero or more are one rigid shape, also when they "
                   "are not connected, like a box filled with grains. -1 uses connected pieces");
  b.add_input<decl::Float>("Stiffness"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("How strongly each piece returns to its shape. 1 is rigid");
  b.add_input<decl::Float>("Breaking Threshold"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .evaluated_geometry_field()
      .description("Constraints break when stretched more than this times their rest length. 0 "
                   "never breaks");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> thickness_field = params.extract_input<Field<float>>("Thickness"_ustr);
  const Field<float> break_field = params.extract_input<Field<float>>("Breaking Threshold"_ustr);
  const Field<int> group_field = params.extract_input<Field<int>>("Group ID"_ustr);
  const float shape_stiffness = std::clamp(params.extract_input<float>("Stiffness"_ustr), 0.0f, 1.0f);
  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh()) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    const bke::MeshFieldContext context(mesh, AttrDomain::Point);
    fn::FieldEvaluator evaluator(context, mesh.verts_num);
    evaluator.set_selection(selection_field);
    evaluator.add(thickness_field);
    evaluator.add(break_field);
    evaluator.add(group_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (selection.is_empty()) {
      return;
    }
    const Array<float> thickness(VArraySpan<float>(evaluator.get_evaluated<float>(0)));
    const Array<float> breaks(VArraySpan<float>(evaluator.get_evaluated<float>(1)));
    const Array<int> groups(VArraySpan<int>(evaluator.get_evaluated<int>(2)));
    Array<bool> selected(mesh.verts_num, false);
    selection.to_bools(selected);
    vellum::ensure_pieces(mesh);
    const Span<float3> positions = mesh.vert_positions();
    bke::SpanAttributeWriter<float> shape =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::shape_name, AttrDomain::Point);
    bke::SpanAttributeWriter<float3> rest_position =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float3>(
            vellum::rest_position_name, AttrDomain::Point);
    selection.foreach_index([&](const int i) {
      shape.span[i] = shape_stiffness;
      rest_position.span[i] = positions[i];
    });
    shape.finish();
    rest_position.finish();
    {
      bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
      const bool existed = attributes.contains(vellum::shape_group_name);
      bke::SpanAttributeWriter<int> group = attributes.lookup_or_add_for_write_span<int>(
          vellum::shape_group_name, AttrDomain::Point);
      if (!existed) {
        group.span.fill(-1);
      }
      selection.foreach_index([&](const int i) { group.span[i] = groups[i]; });
      group.finish();
    }

    vellum::set_radius(mesh, selection, thickness);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureShapeMatch"_ustr);
  ntype.ui_name = "Vellum Configure Shape Match";
  ntype.ui_description = "Make each connected piece keep its shape like a soft or rigid body, for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_shape_match_cc
