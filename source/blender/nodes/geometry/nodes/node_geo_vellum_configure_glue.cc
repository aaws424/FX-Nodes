/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Glue: Glue nearby points of different pieces together with breakable constraints, for the Vellum Solver.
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

namespace blender::nodes::node_geo_vellum_configure_glue_cc {

enum GlueTo : int {
  GLUE_ANY = 0,
  GLUE_SAME_CLUSTER = 1,
  GLUE_OTHER_CLUSTERS = 2,
};

static const EnumPropertyItem glue_to_items[] = {
    {GLUE_ANY, "ANY", 0, N_("Any Piece"), N_("Glue to the closest points of any other piece")},
    {GLUE_SAME_CLUSTER,
     "SAME",
     0,
     N_("Same Cluster"),
     N_("Glue only pieces with the same cluster, to make chunks")},
    {GLUE_OTHER_CLUSTERS,
     "OTHER",
     0,
     N_("Other Clusters"),
     N_("Glue only pieces of different clusters, to hold chunks to each other")},
    {0, nullptr, 0, nullptr, nullptr},
};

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
  b.add_input<decl::Float>("Search Radius"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Points of other pieces closer than this are glued");
  b.add_input<decl::Int>("Max Glue"_ustr)
      .default_value(1)
      .min(1)
      .description("Number of glue constraints from each point, to its closest points of other pieces");
  {
    auto &p = b.add_panel("Clusters"_ustr).default_closed(true);
    p.add_input<decl::Menu>("Glue To"_ustr)
        .static_items(glue_to_items)
        .default_value(GLUE_ANY)
        .optional_label()
        .description("Which pieces glue to each other, by their cluster");
    p.add_input<decl::Int>("Cluster"_ustr)
        .default_value(0)
        .evaluated_geometry_field()
        .description("Cluster of each point, for example from a Voronoi chunk index. Glue Same "
                     "Cluster holds chunks together, Other Clusters glues the chunks to each "
                     "other");
  }
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0e8f)
        .min(0.0f)
        .description("Per point, a field. Stiffness of the glue")
        .evaluated_geometry_field();
    vellum::declare_stiffness_options(p);
  }
  vellum::declare_breaking(b, vellum::BREAK_STRETCH_DISTANCE, 0.02f);
  vellum::declare_plasticity(b);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<int> cluster_field = params.extract_input<Field<int>>("Cluster"_ustr);
  const GlueTo glue_to = params.extract_input<GlueTo>("Glue To"_ustr);
  const Field<float> break_field = params.extract_input<Field<float>>("Breaking Threshold"_ustr);
  const Field<float> stretch_stiffness_field = params.extract_input<Field<float>>("Stretch Stiffness"_ustr);
  const float search_radius = std::max(params.extract_input<float>("Search Radius"_ustr), 1.0e-6f);
  const int max_glue = std::max(params.extract_input<int>("Max Glue"_ustr), 1);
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
    evaluator.add(cluster_field);
    evaluator.add(break_field);
    evaluator.add(stretch_stiffness_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (selection.is_empty()) {
      return;
    }
    const Array<int> clusters(VArraySpan<int>(evaluator.get_evaluated<int>(0)));
    const Array<float> breaks(VArraySpan<float>(evaluator.get_evaluated<float>(1)));
    const Array<float> stretch_stiffness(
        VArraySpan<float>(evaluator.get_evaluated<float>(2)));
    Array<bool> selected(mesh.verts_num, false);
    selection.to_bools(selected);
    const Array<int> pieces = vellum::ensure_pieces(mesh);
    const Span<float3> positions = mesh.vert_positions();
    const PointHash hash(positions, search_radius);
    Vector<int2> pairs;
    Vector<std::pair<float, int>> candidates;
    selection.foreach_index([&](const int i) {
      candidates.clear();
      hash.foreach_in_radius(positions[i], search_radius, [&](const int j, const float distance_sq) {
        if (!selected[j] || pieces[j] == pieces[i]) {
          return;
        }
        if ((glue_to == GLUE_SAME_CLUSTER && clusters[j] != clusters[i]) ||
            (glue_to == GLUE_OTHER_CLUSTERS && clusters[j] == clusters[i]))
        {
          return;
        }
        {
          candidates.append({distance_sq, j});
        }
      });
      const int count = std::min<int>(max_glue, candidates.size());
      std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end());
      for (const int k : IndexRange(count)) {
        pairs.append(int2(i, candidates[k].second));
      }
    });
    const Vector<int2> new_pairs = vellum::filter_new_pairs(mesh, pairs);
    const IndexRange range = vellum::append_edges(mesh, new_pairs);
    Vector<int> glue_edges;
    for (const int i : range) {
      glue_edges.append(i);
    }
    vellum::set_constraints(
        mesh, glue_edges, vellum::ConstraintType::Glue, stretch_stiffness, breaks, options);

    /* The collision radius stays what the cloth, grain or other constraint node set. */
    vellum::ensure_mass(mesh);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureGlue"_ustr);
  ntype.ui_name = "Vellum Configure Glue";
  ntype.ui_description = "Glue nearby points of different pieces together with breakable constraints, for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_glue_cc
