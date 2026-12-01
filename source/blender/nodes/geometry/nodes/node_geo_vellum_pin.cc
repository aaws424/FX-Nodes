/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Pin: Pin points so the Vellum Solver does not move them, or moves them to the Pin Target.
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_pin_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Geometry to pin points of");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Points to change");
  b.add_input<decl::Bool>("Pin"_ustr)
      .default_value(true)
      .description("Pin the selected points, or unpin them when off");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const bool pin = params.extract_input<bool>("Pin"_ustr);
  const auto apply = [&](const fn::FieldContext &context,
                         const int size,
                         bke::MutableAttributeAccessor attributes) {
    fn::FieldEvaluator evaluator(context, size);
    evaluator.set_selection(selection_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    bke::SpanAttributeWriter<bool> pins = attributes.lookup_or_add_for_write_span<bool>(
        vellum::pin_name, AttrDomain::Point);
    selection.foreach_index([&](const int i) { pins.span[i] = pin; });
    pins.finish();
  };
  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (geometry_set.has_mesh()) {
      Mesh &mesh = *geometry_set.get_mesh_for_write();
      apply(bke::MeshFieldContext(mesh, AttrDomain::Point),
            mesh.verts_num,
            mesh.attributes_for_write());
    }
    if (geometry_set.has_pointcloud()) {
      PointCloud &points = *geometry_set.get_pointcloud_for_write();
      apply(bke::PointCloudFieldContext(points), points.totpoint, points.attributes_for_write());
    }
  });
  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumPin"_ustr);
  ntype.ui_name = "Vellum Pin";
  ntype.ui_description = "Pin points so the Vellum Solver does not move them, or moves them to the Pin Target";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_pin_cc
