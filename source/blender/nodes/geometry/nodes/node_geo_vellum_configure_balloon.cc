/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Balloon: Set up a closed mesh as cloth that keeps its volume with pressure, for the Vellum Solver.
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

namespace blender::nodes::node_geo_vellum_configure_balloon_cc {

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
      .default_value(0.2f)
      .min(0.0f)
      .description("Mass per square meter of surface, in kilograms. Light fabric is about 0.1, "
                   "heavy fabric about 0.5");
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0e7f)
        .min(0.0f)
        .description("Per point, a field. Resistance to stretching. Very high values are rigid")
        .evaluated_geometry_field();
    p.add_input<decl::Float>("Bend Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Per point, a field. Resistance to bending across faces")
        .evaluated_geometry_field();
    p.add_input<decl::Float>("Pressure Stiffness"_ustr)
        .default_value(1.0e10f)
        .min(0.0f)
        .description("How strongly the volume is kept. Very high values keep it exactly");
    p.add_input<decl::Float>("Rest Volume Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Target volume as a factor of the starting volume. Above 1 inflates");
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
  const float pressure_stiffness = params.extract_input<float>("Pressure Stiffness"_ustr);
  const float rest_volume_scale = params.extract_input<float>("Rest Volume Scale"_ustr);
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
    /* Bend: connect the two points opposite to every edge shared by two triangles. */
    const Span<int> corner_verts = mesh.corner_verts();
    Map<int2, int> first_opposite;
    Vector<int2> bend_pairs;
    for (const int3 &tri : mesh.corner_tris()) {
      const int3 verts(corner_verts[tri[0]], corner_verts[tri[1]], corner_verts[tri[2]]);
      if (!selected[verts[0]] || !selected[verts[1]] || !selected[verts[2]]) {
        continue;
      }
      for (const int k : IndexRange(3)) {
        const int2 shared = vellum::ordered(int2(verts[k], verts[(k + 1) % 3]));
        const int opposite = verts[(k + 2) % 3];
        if (const int *other = first_opposite.lookup_ptr(shared)) {
          bend_pairs.append(int2(*other, opposite));
        }
        else {
          first_opposite.add(shared, opposite);
        }
      }
    }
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
    /* Mass from the area around each point: a third of each triangle it is part of. */
    {
      const Span<float3> mass_positions = mesh.vert_positions();
      const Span<int> mass_corner_verts = mesh.corner_verts();
      Array<float> area(mesh.verts_num, 0.0f);
      for (const int3 &tri : mesh.corner_tris()) {
        const int a = mass_corner_verts[tri[0]];
        const int b = mass_corner_verts[tri[1]];
        const int c = mass_corner_verts[tri[2]];
        const float third = math::length(math::cross(mass_positions[b] - mass_positions[a],
                                                      mass_positions[c] - mass_positions[a])) /
                            6.0f;
        area[a] += third;
        area[b] += third;
        area[c] += third;
      }
      bke::SpanAttributeWriter<float> mass =
          mesh.attributes_for_write().lookup_or_add_for_write_span<float>(vellum::mass_name,
                                                                          AttrDomain::Point);
      selection.foreach_index(
          [&](const int i) { mass.span[i] = std::max(area[i] * density, 1.0e-6f); });
      mass.finish();
    }
    /* Pressure: remember the volume of each piece. */
    const Array<int> pieces = vellum::ensure_pieces(mesh);
    int pieces_num = 0;
    for (const int piece : pieces) {
      pieces_num = std::max(pieces_num, piece + 1);
    }
    const Array<float> volumes = vellum::piece_volumes(
        mesh.vert_positions(), mesh.corner_verts(), mesh.corner_tris(), pieces, pieces_num);
    bke::SpanAttributeWriter<float> pressure =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::pressure_name, AttrDomain::Point);
    bke::SpanAttributeWriter<float> pressure_scale =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::pressure_scale_name, AttrDomain::Point);
    bke::SpanAttributeWriter<float> rest_volume =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::rest_volume_name, AttrDomain::Point);
    selection.foreach_index([&](const int i) {
      pressure.span[i] = pressure_stiffness;
      pressure_scale.span[i] = rest_volume_scale;
      rest_volume.span[i] = volumes[pieces[i]];
    });
    pressure.finish();
    pressure_scale.finish();
    rest_volume.finish();

    vellum::set_radius(mesh, selection, thickness);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureBalloon"_ustr);
  ntype.ui_name = "Vellum Configure Balloon";
  ntype.ui_description = "Set up a closed mesh as cloth that keeps its volume with pressure, for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_balloon_cc
