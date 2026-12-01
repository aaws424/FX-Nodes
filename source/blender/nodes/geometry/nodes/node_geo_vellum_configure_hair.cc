/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Hair: Set up the edges of a mesh as hair or strings with stretch and bend constraints for the Vellum Solver.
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
#include "node_geo_vellum_ui.hh"

namespace blender::nodes::node_geo_vellum_configure_hair_cc {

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
  b.add_input<decl::Float>("Density"_ustr)
      .default_value(0.01f)
      .min(0.0f)
      .description("Mass per meter of strand, in kilograms");
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0e7f)
        .min(0.0f)
        .description("Per point, a field. Resistance to stretching. Very high values are rigid")
        .evaluated_geometry_field();
    p.add_input<decl::Float>("Bend Stiffness"_ustr)
        .default_value(10.0f)
        .min(0.0f)
        .description("Per point, a field. Resistance to bending along the strands")
        .evaluated_geometry_field();
    vellum::declare_stiffness_options(p);
  }
  vellum::declare_breaking(b, vellum::BREAK_STRETCH_RATIO, 0.0f);
  vellum::declare_plasticity(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> thickness_field = params.extract_input<Field<float>>("Thickness"_ustr);
  const Field<float> break_field = params.extract_input<Field<float>>("Breaking Threshold"_ustr);
  const Field<float> stretch_stiffness_field = params.extract_input<Field<float>>("Stretch Stiffness"_ustr);
  const Field<float> bend_stiffness_field = params.extract_input<Field<float>>("Bend Stiffness"_ustr);
  const float density = std::max(params.extract_input<float>("Density"_ustr), 0.0f);
  const vellum::ConstraintOptions options = vellum::read_options(params);
  vellum::ConstraintOptions bend_options = options;
  bend_options.break_type = vellum::BREAK_NONE;
  bend_options.plastic_threshold = 0.0f;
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
    evaluator.add(stretch_stiffness_field);
    evaluator.add(bend_stiffness_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (selection.is_empty()) {
      return;
    }
    const Array<float> thickness(VArraySpan<float>(evaluator.get_evaluated<float>(0)));
    const Array<float> breaks(VArraySpan<float>(evaluator.get_evaluated<float>(1)));
    const Array<float> stretch_stiffness(
        VArraySpan<float>(evaluator.get_evaluated<float>(2)));
    const Array<float> bend_stiffness(
        VArraySpan<float>(evaluator.get_evaluated<float>(3)));
    Array<bool> selected(mesh.verts_num, false);
    selection.to_bools(selected);
    /* Bend: connect the two neighbors of every point that has exactly two edges. */
    Array<int> offsets;
    Array<int> indices;
    const GroupedSpan<int> vert_to_edge = bke::mesh::build_vert_to_edge_map(
        mesh.edges(), mesh.verts_num, offsets, indices);
    Vector<int2> bend_pairs;
    selection.foreach_index([&](const int i) {
      if (vert_to_edge[i].size() != 2) {
        return;
      }
      const int2 a = mesh.edges()[vert_to_edge[i][0]];
      const int2 b = mesh.edges()[vert_to_edge[i][1]];
      const int na = a[0] == i ? a[1] : a[0];
      const int nb = b[0] == i ? b[1] : b[0];
      if (selected[na] && selected[nb]) {
        bend_pairs.append(int2(na, nb));
      }
    });
    /* Stretch along the edges of the mesh. */
    Vector<int> stretch_edges;
    for (const int i : mesh.edges().index_range()) {
      const int2 edge = mesh.edges()[i];
      if (selected[edge[0]] && selected[edge[1]]) {
        stretch_edges.append(i);
      }
    }
    vellum::set_constraints(
        mesh, stretch_edges, vellum::ConstraintType::Stretch, stretch_stiffness, breaks, options);
    const Vector<int2> new_pairs = vellum::filter_new_pairs(mesh, bend_pairs);
    const IndexRange bend_range = vellum::append_edges(mesh, new_pairs);
    Vector<int> bend_edges;
    for (const int i : bend_range) {
      bend_edges.append(i);
    }
    /* Only stretch constraints break, like in Houdini. */
    vellum::set_constraints(mesh,
                            bend_edges,
                            vellum::ConstraintType::Bend,
                            bend_stiffness,
                            Array<float>(mesh.verts_num, 0.0f), bend_options);
    /* Mass from the strand length around each point: half of each edge it is part of. */
    {
      const Span<float3> mass_positions = mesh.vert_positions();
      Array<float> length(mesh.verts_num, 0.0f);
      for (const int2 &edge : mesh.edges()) {
        const float half = math::distance(mass_positions[edge[0]], mass_positions[edge[1]]) * 0.5f;
        length[edge[0]] += half;
        length[edge[1]] += half;
      }
      bke::SpanAttributeWriter<float> mass =
          mesh.attributes_for_write().lookup_or_add_for_write_span<float>(vellum::mass_name,
                                                                          AttrDomain::Point);
      selection.foreach_index(
          [&](const int i) { mass.span[i] = std::max(length[i] * density, 1.0e-6f); });
      mass.finish();
    }

    vellum::set_radius(mesh, selection, thickness);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureHair"_ustr);
  ntype.ui_name = "Vellum Configure Hair";
  ntype.ui_description = "Set up the edges of a mesh as hair or strings with stretch and bend constraints for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_hair_cc
