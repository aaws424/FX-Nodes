/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * FLIP Source: fills the inside of a closed mesh with fluid particles for the FLIP Solver. The
 * particles sit on a slightly jittered grid with the particle separation as spacing, which puts
 * eight particles in each cell of the solver's grid.
 */

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "node_geo_flip.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_source_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Closed mesh whose inside is filled with fluid");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Distance between particles. Use the same value in the FLIP Solver");
  b.add_input<decl::Vector>("Velocity"_ustr)
      .subtype(PROP_VELOCITY)
      .description("Starting velocity of the fluid");
  b.add_input<decl::Float>("Jitter"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Random offset of the particles, as a fraction of the separation");
  b.add_input<decl::Int>("Seed"_ustr);
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet mesh_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float3 velocity = params.extract_input<float3>("Velocity"_ustr);
  const float jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  const int seed = params.extract_input<int>("Seed"_ustr);

  const Mesh *mesh = mesh_set.get_mesh();
  if (mesh == nullptr || mesh->faces_num == 0) {
    params.set_output("Points"_ustr, GeometrySet());
    return;
  }
  const std::optional<Vector<float3>> filled = flip::fill_mesh(*mesh, separation, jitter, seed);
  if (!filled) {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("Too many particles, increase the particle separation"));
    params.set_output("Points"_ustr, GeometrySet());
    return;
  }
  const Span<float3> positions = *filled;

  PointCloud *pointcloud = bke::pointcloud_new_no_attributes(PointCloudType::Points,
                                                                positions.size());
  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  attributes.add("position", AttrDomain::Point, bke::AttrType::Float3, bke::AttributeInitConstruct());
  pointcloud->positions_for_write().copy_from(positions);
  bke::SpanAttributeWriter<float3> velocities = attributes.lookup_or_add_for_write_only_span<float3>(
      "velocity", AttrDomain::Point);
  velocities.span.fill(velocity);
  velocities.finish();
  bke::SpanAttributeWriter<float> radii = attributes.lookup_or_add_for_write_only_span<float>(
      "radius", AttrDomain::Point);
  radii.span.fill(separation * 0.5f);
  radii.finish();
  params.set_output("Points"_ustr, GeometrySet::from_pointcloud(pointcloud));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeFLIPSource"_ustr);
  ntype.ui_name = "FLIP Source";
  ntype.ui_description = "Fill a closed mesh with fluid particles for the FLIP Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_source_cc
