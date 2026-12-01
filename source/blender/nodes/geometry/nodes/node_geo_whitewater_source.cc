/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Whitewater Source: emits whitewater particles (spray, foam and bubbles) from liquid particles,
 * where the liquid breaks, churns or splashes. Each criterion maps a value through a range to a
 * 0 to 1 emission strength, times its weight; the strengths add up:
 * - Curvature: sharp, outward moving crests. Measured per particle as how far it is from the
 *   center of its neighbors, in separations, which is large on edges and crests. Only where the
 *   liquid moves outward, within the maximum velocity angle of the surface normal.
 * - Acceleration: sudden changes of velocity, like impacts that trap air.
 * - Vorticity: churning liquid.
 * Slow liquid does not emit. Uses the `velocity`, `acceleration` and `vorticity` attributes the
 * FLIP Solver writes. Use the output in a simulation zone with the Whitewater Solver.
 */

#include <cmath>

#include "BLI_array.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_pointcloud.hh"

#include "node_geo_point_hash.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_whitewater_source_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Fluid"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Liquid particles from the FLIP Solver");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Separation of the liquid particles, the same as in the FLIP Solver");
  b.add_input<decl::Float>("Emission Rate"_ustr)
      .default_value(20.0f)
      .min(0.0f)
      .description("Whitewater particles per second from a liquid particle at full strength");
  b.add_input<decl::Float>("Min Speed"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .subtype(PROP_VELOCITY)
      .description("Liquid slower than this does not emit");
  b.add_output<decl::Geometry>("Whitewater"_ustr);
  {
    auto &p = b.add_panel("Curvature"_ustr).default_closed(true);
    p.add_input<decl::Float>("Curvature"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Weight of emission from crests and edges");
    p.add_input<decl::Float>("Curvature Min"_ustr)
        .default_value(0.3f)
        .min(0.0f)
        .description("Curvature where emission starts, in separations from the neighbors' center");
    p.add_input<decl::Float>("Curvature Max"_ustr)
        .default_value(0.8f)
        .min(0.0f)
        .description("Curvature of full emission");
    p.add_input<decl::Float>("Max Velocity Angle"_ustr)
        .default_value(DEG2RADF(45.0f))
        .min(0.0f)
        .max(M_PI)
        .subtype(PROP_ANGLE)
        .description("Crests only emit where the liquid moves outward within this angle of the "
                     "surface normal");
  }
  {
    auto &p = b.add_panel("Acceleration"_ustr).default_closed(true);
    p.add_input<decl::Float>("Acceleration"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .description("Weight of emission from sudden changes of velocity");
    p.add_input<decl::Float>("Acceleration Min"_ustr).default_value(10.0f).min(0.0f);
    p.add_input<decl::Float>("Acceleration Max"_ustr).default_value(50.0f).min(0.0f);
  }
  {
    auto &p = b.add_panel("Vorticity"_ustr).default_closed(true);
    p.add_input<decl::Float>("Vorticity"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .description("Weight of emission from churning liquid");
    p.add_input<decl::Float>("Vorticity Min"_ustr).default_value(5.0f).min(0.0f);
    p.add_input<decl::Float>("Vorticity Max"_ustr).default_value(20.0f).min(0.0f);
  }
  {
    auto &p = b.add_panel("Particles"_ustr).default_closed(true);
    p.add_input<decl::Float>("Lifespan"_ustr)
        .default_value(2.0f)
        .min(0.0f)
        .subtype(PROP_TIME_ABSOLUTE)
        .description("Average life of whitewater particles, in seconds");
    p.add_input<decl::Float>("Particle Scale"_ustr)
        .default_value(0.25f)
        .min(0.0f)
        .description("Radius of whitewater particles as a fraction of the particle separation");
    p.add_input<decl::Int>("Seed"_ustr).description("Use the frame to vary emission over time");
  }
}

static float remap(const float value, const float lo, const float hi)
{
  if (hi <= lo) {
    return value >= hi ? 1.0f : 0.0f;
  }
  return std::clamp((value - lo) / (hi - lo), 0.0f, 1.0f);
}

static float random(const uint32_t a, const uint32_t b)
{
  uint32_t h = a * 0x9e3779b1u ^ (b * 0x85ebca6bu + 0x2545f491u);
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  h *= 0x846ca68bu;
  h ^= h >> 16;
  return float(h >> 8) * (1.0f / 16777216.0f);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet fluid_set = params.extract_input<GeometrySet>("Fluid"_ustr);
  const float dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float rate = std::max(params.extract_input<float>("Emission Rate"_ustr), 0.0f);
  const float min_speed = params.extract_input<float>("Min Speed"_ustr);
  const float curvature_weight = params.extract_input<float>("Curvature"_ustr);
  const float curvature_min = params.extract_input<float>("Curvature Min"_ustr);
  const float curvature_max = params.extract_input<float>("Curvature Max"_ustr);
  const float max_angle = params.extract_input<float>("Max Velocity Angle"_ustr);
  const float acceleration_weight = params.extract_input<float>("Acceleration"_ustr);
  const float acceleration_min = params.extract_input<float>("Acceleration Min"_ustr);
  const float acceleration_max = params.extract_input<float>("Acceleration Max"_ustr);
  const float vorticity_weight = params.extract_input<float>("Vorticity"_ustr);
  const float vorticity_min = params.extract_input<float>("Vorticity Min"_ustr);
  const float vorticity_max = params.extract_input<float>("Vorticity Max"_ustr);
  const float lifespan = std::max(params.extract_input<float>("Lifespan"_ustr), 0.0f);
  const float scale = std::max(params.extract_input<float>("Particle Scale"_ustr), 0.0f);
  const int seed = params.extract_input<int>("Seed"_ustr);

  const PointCloud *fluid = fluid_set.get_pointcloud();
  if (fluid == nullptr || fluid->totpoint == 0 || dt == 0.0f || rate == 0.0f) {
    params.set_output("Whitewater"_ustr, GeometrySet());
    return;
  }
  const Span<float3> positions = fluid->positions();
  const bke::AttributeAccessor attributes = fluid->attributes();
  const VArraySpan<float3> velocities = *attributes.lookup_or_default<float3>(
      "velocity", AttrDomain::Point, float3(0.0f));
  const VArraySpan<float3> accelerations = *attributes.lookup_or_default<float3>(
      "acceleration", AttrDomain::Point, float3(0.0f));
  const VArraySpan<float3> vorticities = *attributes.lookup_or_default<float3>(
      "vorticity", AttrDomain::Point, float3(0.0f));

  const float reach = separation * 2.0f;
  const PointHash hash(positions, reach);
  const float min_cos = std::cos(max_angle);

  struct New {
    float3 position;
    float3 velocity;
    float life;
  };
  threading::EnumerableThreadSpecific<Vector<New>> thread_new;
  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    Vector<New> &emitted = thread_new.local();
    for (const int i : range) {
      const float3 &v = velocities[i];
      const float speed = math::length(v);
      if (speed < min_speed) {
        continue;
      }
      float strength = 0.0f;
      /* Curvature: offset from the neighbors' center. */
      if (curvature_weight > 0.0f) {
        float3 center(0.0f);
        int count = 0;
        hash.foreach_in_radius(positions[i], reach, [&](const int j, const float /*d*/) {
          center += positions[j];
          count++;
        });
        const float3 offset = positions[i] - center / float(std::max(count, 1));
        const float curvature = math::length(offset) / separation;
        if (curvature > 1.0e-6f) {
          const float3 normal = offset / math::length(offset);
          if (math::dot(v / speed, normal) >= min_cos) {
            strength += curvature_weight * remap(curvature, curvature_min, curvature_max);
          }
        }
      }
      strength += acceleration_weight *
                  remap(math::length(accelerations[i]), acceleration_min, acceleration_max);
      strength += vorticity_weight *
                  remap(math::length(vorticities[i]), vorticity_min, vorticity_max);
      if (strength <= 0.0f) {
        continue;
      }
      /* Whole particles, plus a chance for the fraction. */
      const float expected = std::min(strength, 1.0f) * rate * dt;
      int count = int(expected);
      if (random(i, seed * 3 + 1) < expected - float(count)) {
        count++;
      }
      for (const int k : IndexRange(count)) {
        const uint32_t key = uint32_t(i) * 64u + uint32_t(k);
        const float3 jitter = (noise::hash_float_to_float3(float3(float(key), float(seed), 0.5f)) -
                               float3(0.5f)) *
                              separation;
        const float life = lifespan * (0.5f + random(key, seed * 7 + 3));
        emitted.append({positions[i] + jitter, v, life});
      }
    }
  });
  Vector<New> all;
  for (Vector<New> &local : thread_new) {
    all.extend(local);
  }

  PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points, all.size());
  bke::MutableAttributeAccessor dst = result->attributes_for_write();
  dst.add("position", AttrDomain::Point, bke::AttrType::Float3, bke::AttributeInitConstruct());
  MutableSpan<float3> out_positions = result->positions_for_write();
  bke::SpanAttributeWriter<float3> out_velocity = dst.lookup_or_add_for_write_only_span<float3>(
      "velocity", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_life = dst.lookup_or_add_for_write_only_span<float>(
      "ww_life", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_age = dst.lookup_or_add_for_write_only_span<float>(
      "age", AttrDomain::Point);
  bke::SpanAttributeWriter<float> out_radius = dst.lookup_or_add_for_write_only_span<float>(
      "radius", AttrDomain::Point);
  for (const int i : all.index_range()) {
    out_positions[i] = all[i].position;
    out_velocity.span[i] = all[i].velocity;
    out_life.span[i] = all[i].life;
    out_age.span[i] = 0.0f;
    out_radius.span[i] = separation * scale;
  }
  out_velocity.finish();
  out_life.finish();
  out_age.finish();
  out_radius.finish();
  params.set_output("Whitewater"_ustr, GeometrySet::from_pointcloud(result));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeWhitewaterSource"_ustr);
  ntype.ui_name = "Whitewater Source";
  ntype.ui_description =
      "Emit spray, foam and bubble particles where liquid breaks, churns or splashes";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_whitewater_source_cc
