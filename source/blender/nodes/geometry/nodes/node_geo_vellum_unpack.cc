/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Unpack: cleans up Vellum geometry for display and rendering after the simulation zone.
 * Removes the extra edges that only exist as bend, strut and glue constraints, and the vellum_*
 * attributes. In Houdini constraints live in separate geometry that is packed and unpacked; here
 * they are part of the mesh, so unpacking only has to remove them.
 */

#include "BLI_array.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"
#include "GEO_mesh_copy_selection.hh"

#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_unpack_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Simulated Vellum mesh");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Remove Constraint Edges"_ustr)
      .default_value(true)
      .description("Remove edges that only exist as bend, strut or glue constraints");
  b.add_input<decl::Bool>("Remove Attributes"_ustr)
      .default_value(true)
      .description("Remove the vellum_* attributes. The velocity is kept for motion blur");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const bool remove_edges = params.extract_input<bool>("Remove Constraint Edges"_ustr);
  const bool remove_attributes = params.extract_input<bool>("Remove Attributes"_ustr);
  const AttributeFilter &attribute_filter = params.get_attribute_filter("Geometry"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh()) {
      return;
    }
    if (remove_edges) {
      const Mesh &mesh = *geometry_set.get_mesh();
      const VArraySpan<int> types = *mesh.attributes().lookup_or_default<int>(
          vellum::type_name, AttrDomain::Edge, 0);
      Array<bool> keep(mesh.edges_num);
      bool any_removed = false;
      for (const int i : keep.index_range()) {
        keep[i] = types[i] <= int(vellum::ConstraintType::Stretch);
        any_removed |= !keep[i];
      }
      if (any_removed) {
        if (const std::optional<Mesh *> result = geometry::mesh_copy_selection_keep_verts(
                mesh, VArray<bool>::from_span(keep), AttrDomain::Edge, attribute_filter))
        {
          geometry_set.replace_mesh(*result);
        }
      }
    }
    if (remove_attributes) {
      Mesh &mesh = *geometry_set.get_mesh_for_write();
      bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
      Vector<std::string> names;
      attributes.foreach_attribute([&](const bke::AttributeIter &iter) {
        const bool constraint_attribute = iter.domain == AttrDomain::Edge &&
                                          std::find(std::begin(vellum::constraint_attribute_names),
                                                    std::end(vellum::constraint_attribute_names),
                                                    iter.name) !=
                                              std::end(vellum::constraint_attribute_names);
        if (iter.name.startswith("vellum_") || constraint_attribute) {
          names.append(iter.name);
        }
      });
      for (const std::string &name : names) {
        attributes.remove(name);
      }
    }
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumUnpack"_ustr);
  ntype.ui_name = "Vellum Unpack";
  ntype.ui_description =
      "Remove Vellum constraint edges and attributes, for display and rendering after the "
      "simulation";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_unpack_cc
