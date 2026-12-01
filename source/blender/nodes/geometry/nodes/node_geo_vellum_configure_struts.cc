/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Struts: Add strut constraints between nearby points to keep a shape from collapsing, for the Vellum Solver.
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

namespace blender::nodes::node_geo_vellum_configure_struts_cc {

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
  b.add_input<decl::Float>("Max Length"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Points closer than this are connected with struts");
  b.add_input<decl::Int>("Max Struts"_ustr)
      .default_value(4)
      .min(1)
      .description("Number of struts created from each point, to its farthest points in range");
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0e4f)
        .min(0.0f)
        .description("Per point, a field. Stiffness of the struts")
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
  const float max_length = std::max(params.extract_input<float>("Max Length"_ustr), 1.0e-6f);
  const int max_struts = std::max(params.extract_input<int>("Max Struts"_ustr), 1);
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
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (selection.is_empty()) {
      return;
    }
    const Array<float> thickness(VArraySpan<float>(evaluator.get_evaluated<float>(0)));
    const Array<float> breaks(VArraySpan<float>(evaluator.get_evaluated<float>(1)));
    const Array<float> stretch_stiffness(
        VArraySpan<float>(evaluator.get_evaluated<float>(2)));
    Array<bool> selected(mesh.verts_num, false);
    selection.to_bools(selected);
    /* Connect each point to its farthest points within the length, which spans the shape
     * best. */
    const Span<float3> positions = mesh.vert_positions();
    const PointHash hash(positions, max_length);
    Vector<int2> pairs;
    Vector<std::pair<float, int>> candidates;
    selection.foreach_index([&](const int i) {
      candidates.clear();
      hash.foreach_in_radius(positions[i], max_length, [&](const int j, const float distance_sq) {
        if (j != i && selected[j]) {
          candidates.append({-distance_sq, j});
        }
      });
      const int count = std::min<int>(max_struts, candidates.size());
      std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end());
      for (const int k : IndexRange(count)) {
        pairs.append(int2(i, candidates[k].second));
      }
    });
    const Vector<int2> new_pairs = vellum::filter_new_pairs(mesh, pairs);
    const IndexRange range = vellum::append_edges(mesh, new_pairs);
    Vector<int> strut_edges;
    for (const int i : range) {
      strut_edges.append(i);
    }
    vellum::set_constraints(
        mesh, strut_edges, vellum::ConstraintType::Strut, stretch_stiffness, breaks, options);

    vellum::set_radius(mesh, selection, thickness);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureStruts"_ustr);
  ntype.ui_name = "Vellum Configure Struts";
  ntype.ui_description = "Add strut constraints between nearby points to keep a shape from collapsing, for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_struts_cc
