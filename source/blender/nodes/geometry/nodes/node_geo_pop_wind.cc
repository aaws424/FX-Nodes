/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * POP Wind: Push points towards a wind velocity, with air resistance. Changes the "velocity" point attribute, so use it inside a simulation zone
 * before the node that moves the points, like the Vellum Solver.
 */

#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_curves.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_pop.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pop_wind_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh,
                       GeometryComponent::Type::PointCloud,
                       GeometryComponent::Type::Curve})
      .description("Points to apply the force to");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  b.add_input<decl::Bool>("Ignore Mass"_ustr)
      .default_value(false)
      .description("Accelerate all points the same, whatever their mass. Use it for light "
                   "points, like Vellum cloth, where the force would otherwise be far too "
                   "strong");
  b.add_input<decl::Vector>("Wind Velocity"_ustr)
      .default_value(float3(1.0f, 0.0f, 0.0f))
      .subtype(PROP_VELOCITY)
      .evaluated_geometry_field()
      .description("Velocity of the wind");
  b.add_input<decl::Float>("Air Resistance"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .evaluated_geometry_field()
      .description("How quickly the velocity reaches the wind velocity");
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const float dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const bool ignore_mass = params.extract_input<bool>("Ignore Mass"_ustr);
  const Field<float3> wind_field = params.extract_input<Field<float3>>("Wind Velocity"_ustr);
  const Field<float> air_field = params.extract_input<Field<float>>("Air Resistance"_ustr);

  const auto apply = [&](const fn::FieldContext &context,
                         const int size,
                         const Span<float3> positions,
                         bke::MutableAttributeAccessor attributes) {
    fn::FieldEvaluator evaluator(context, size);
    evaluator.set_selection(selection_field);
    evaluator.add(wind_field);
    evaluator.add(air_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    const VArraySpan<float3> wind = evaluator.get_evaluated<float3>(0);
    const VArraySpan<float> air = evaluator.get_evaluated<float>(1);
    bke::SpanAttributeWriter<float3> velocities =
        attributes.lookup_or_add_for_write_span<float3>("velocity", AttrDomain::Point);
    if (!velocities) {
      return;
    }
    /* Houdini's per point controls: mass, stopped and a scale attribute. */
    const Array<float> response = pop::point_response(attributes, size, "airresist", ignore_mass);
    selection.foreach_index(
        [&](const int i) {
      float3 &v = velocities.span[i];
      /* Exponential approach, stable for any time step. */
      v += (wind[i] - v) * (1.0f - std::exp(-air[i] * response[i] * dt));
    },
        exec_mode::grain_size(2048));
    velocities.finish();
  };

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (geometry_set.has_mesh()) {
      Mesh &mesh = *geometry_set.get_mesh_for_write();
      apply(bke::MeshFieldContext(mesh, AttrDomain::Point),
            mesh.verts_num,
            mesh.vert_positions(),
            mesh.attributes_for_write());
    }
    if (geometry_set.has_pointcloud()) {
      PointCloud &points = *geometry_set.get_pointcloud_for_write();
      apply(bke::PointCloudFieldContext(points),
            points.totpoint,
            points.positions(),
            points.attributes_for_write());
    }
    if (geometry_set.has_curves()) {
      Curves &curves_id = *geometry_set.get_curves_for_write();
      bke::CurvesGeometry &curves = curves_id.geometry.wrap();
      apply(bke::CurvesFieldContext(curves_id, AttrDomain::Point),
            curves.points_num(),
            curves.positions(),
            curves.attributes_for_write());
    }
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodePOPWind"_ustr);
  ntype.ui_name = "POP Wind";
  ntype.ui_description = "Push points towards a wind velocity, with air resistance";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pop_wind_cc
