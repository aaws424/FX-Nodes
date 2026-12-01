/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * POP Curl Noise: Add swirling turbulent motion from curl noise, which does not bunch points up. Changes the "velocity" point attribute, so use it inside a simulation zone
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

namespace blender::nodes::node_geo_pop_curl_noise_cc {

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
  b.add_input<decl::Float>("Amplitude"_ustr)
      .default_value(1.0f)
      .evaluated_geometry_field()
      .description("Strength of the swirling acceleration");
  {
    auto &p = b.add_panel("Noise"_ustr).default_closed(true);
    p.add_input<decl::Float>("Swirl Size"_ustr)
        .default_value(1.0f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Size of the swirls");
    p.add_input<decl::Float>("Detail"_ustr)
        .default_value(2.0f)
        .min(0.0f)
        .max(15.0f)
        .description("Number of smaller swirls on top of the large ones");
    p.add_input<decl::Float>("Roughness"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Strength of the smaller swirls");
    p.add_input<decl::Vector>("Offset"_ustr)
        .default_value(float3(0.0f))
        .description("Moves the noise. Animate it, for example with the scene time, to make the "
                     "swirls change");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const float dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const bool ignore_mass = params.extract_input<bool>("Ignore Mass"_ustr);
  const Field<float> amplitude_field = params.extract_input<Field<float>>("Amplitude"_ustr);
  const float swirl_size = std::max(params.extract_input<float>("Swirl Size"_ustr), 0.001f);
  const float detail = params.extract_input<float>("Detail"_ustr);
  const float roughness = params.extract_input<float>("Roughness"_ustr);
  const float3 offset = params.extract_input<float3>("Offset"_ustr);
  /* Three unrelated noise fields form a vector potential. Its curl is divergence free. */
  const auto potential = [&](const float3 &q) {
    return float3(
        noise::perlin_fbm<float3>(q, detail, roughness, 2.0f, true) - 0.5f,
        noise::perlin_fbm<float3>(q + float3(31.4f, 7.7f, 19.1f), detail, roughness, 2.0f, true) -
            0.5f,
        noise::perlin_fbm<float3>(q + float3(-13.2f, 47.3f, 3.9f), detail, roughness, 2.0f, true) -
            0.5f);
  };

  const auto apply = [&](const fn::FieldContext &context,
                         const int size,
                         const Span<float3> positions,
                         bke::MutableAttributeAccessor attributes) {
    fn::FieldEvaluator evaluator(context, size);
    evaluator.set_selection(selection_field);
    evaluator.add(amplitude_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    const VArraySpan<float> amplitude = evaluator.get_evaluated<float>(0);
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
      const float3 &p = positions[i];
      const float3 q = p / swirl_size + offset;
      const float e = 1.0e-3f;
      const float3 dx = (potential(q + float3(e, 0, 0)) - potential(q - float3(e, 0, 0))) / (2 * e);
      const float3 dy = (potential(q + float3(0, e, 0)) - potential(q - float3(0, e, 0))) / (2 * e);
      const float3 dz = (potential(q + float3(0, 0, e)) - potential(q - float3(0, 0, e))) / (2 * e);
      const float3 curl(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x);
      v += curl * (amplitude[i] * response[i] * dt);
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

  geo_node_type_base(&ntype, "GeometryNodePOPCurlNoise"_ustr);
  ntype.ui_name = "POP Curl Noise";
  ntype.ui_description = "Add swirling turbulent motion from curl noise, which does not bunch points up";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pop_curl_noise_cc
