/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Tear: splits the mesh along broken stretch constraints, so torn cloth separates instead
 * of only hanging loose. Use it after the Vellum Solver, inside the simulation zone.
 */

#include "BLI_index_mask.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_mesh_split_edges.hh"

#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_tear_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh from the Vellum Solver");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Broken edges that are allowed to split");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const AttributeFilter &attribute_filter = params.get_attribute_filter("Geometry"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    const Mesh *mesh = geometry_set.get_mesh();
    if (mesh == nullptr || mesh->faces_num == 0) {
      return;
    }
    const bke::AttributeAccessor attributes = mesh->attributes();
    if (!attributes.contains(vellum::broken_name)) {
      return;
    }
    const VArraySpan<bool> broken = *attributes.lookup<bool>(vellum::broken_name,
                                                             AttrDomain::Edge);
    const VArraySpan<int> types = *attributes.lookup_or_default<int>(
        vellum::type_name, AttrDomain::Edge, 0);

    const bke::MeshFieldContext context(*mesh, AttrDomain::Edge);
    fn::FieldEvaluator evaluator(context, mesh->edges_num);
    evaluator.add(selection_field);
    evaluator.evaluate();
    const VArraySpan<bool> selection = evaluator.get_evaluated<bool>(0);

    IndexMaskMemory memory;
    const IndexMask to_split = IndexMask::from_predicate(
        IndexRange(mesh->edges_num), memory, [&](const int i) {
          return broken[i] && selection[i] && types[i] == int(vellum::ConstraintType::Stretch);
        });
    if (to_split.is_empty()) {
      return;
    }
    geometry::split_edges(*geometry_set.get_mesh_for_write(), to_split, attribute_filter);
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumTear"_ustr);
  ntype.ui_name = "Vellum Tear";
  ntype.ui_description =
      "Split the mesh along broken stretch constraints. Use after the Vellum Solver, inside the "
      "simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_tear_cc
