/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Whitewater Solver: moves whitewater particles by one time step, next to the liquid of the FLIP
 * Solver. Each particle is classified by its depth, from how many liquid particles are around it:
 * - Spray, above the surface: falls with gravity and air drag.
 * - Foam, at the surface: carried by the liquid's velocity.
 * - Bubbles, below the surface: carried by the liquid and rising by buoyancy.
 * A bubble that reaches the surface turns into foam, and foam thrown into the air into spray.
 * Each type ages at its own rate; particles are removed at the end of their life.
 *
 * Writes `spray`, `foam` and `bubble` (0 or 1) and `age`, for shading.
 */

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_index_mask.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_pointcloud.hh"

#include "node_geo_point_hash.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_whitewater_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Whitewater"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Whitewater particles, from Whitewater Source joined with the previous frame");
  b.add_output<decl::Geometry>("Whitewater"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Geometry>("Fluid"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Liquid particles from the FLIP Solver, for velocity and depth");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Separation of the liquid particles, the same as in the FLIP Solver");
  {
    auto &p = b.add_panel("Classification"_ustr).default_closed(true);
    p.add_input<decl::Int>("Spray Max Neighbors"_ustr)
        .default_value(3)
        .min(0)
        .description("Particles with fewer liquid neighbors than this are spray");
    p.add_input<decl::Int>("Bubble Min Neighbors"_ustr)
        .default_value(14)
        .min(1)
        .description("Particles with at least this many liquid neighbors are bubbles; in between "
                     "they are foam");
  }
  {
    auto &p = b.add_panel("Forces"_ustr).default_closed(true);
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
    p.add_input<decl::Float>("Spray Drag"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .description("Air resistance of spray, per second");
    p.add_input<decl::Float>("Foam Advection"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How closely foam follows the liquid");
    p.add_input<decl::Float>("Bubble Advection"_ustr)
        .default_value(0.8f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How closely bubbles follow the liquid");
    p.add_input<decl::Float>("Buoyancy"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Upward acceleration of bubbles, as a fraction of gravity");
  }
  {
    auto &p = b.add_panel("Foam"_ustr).default_closed(true);
    p.add_input<decl::Float>("Clumping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("How strongly foam pulls together with nearby foam, into patches and lines");
    p.add_input<decl::Float>("Clumping Radius"_ustr)
        .default_value(0.2f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Distance over which foam pulls together");
    p.add_input<decl::Float>("Repellant"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("How strongly foam pushes away from foam that is very close. With clumping, "
                     "foam forms a pattern of cells with open water in between");
    p.add_input<decl::Float>("Repellant Radius"_ustr)
        .default_value(0.08f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Foam closer than this pushes apart");
  }
  {
    auto &p = b.add_panel("Aging"_ustr).default_closed(true);
    p.add_input<decl::Float>("Spray Aging"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("How fast spray ages compared to its lifespan");
    p.add_input<decl::Float>("Foam Aging"_ustr).default_value(1.0f).min(0.0f);
    p.add_input<decl::Float>("Bubble Aging"_ustr).default_value(2.0f).min(0.0f);
  }
  {
    auto &p = b.add_panel("Limits"_ustr).default_closed(true);
    p.add_input<decl::Float>("Ground Position"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Spray that falls below this height is removed");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet whitewater_set = params.extract_input<GeometrySet>("Whitewater"_ustr);
  const GeometrySet fluid_set = params.extract_input<GeometrySet>("Fluid"_ustr);
  const float dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float3 gravity = params.extract_input<float3>("Gravity"_ustr);
  const int spray_max = params.extract_input<int>("Spray Max Neighbors"_ustr);
  const int bubble_min = params.extract_input<int>("Bubble Min Neighbors"_ustr);
  const float drag = std::max(params.extract_input<float>("Spray Drag"_ustr), 0.0f);
  const float foam_advection = std::clamp(params.extract_input<float>("Foam Advection"_ustr),
                                          0.0f,
                                          1.0f);
  const float bubble_advection = std::clamp(params.extract_input<float>("Bubble Advection"_ustr),
                                            0.0f,
                                            1.0f);
  const float buoyancy = params.extract_input<float>("Buoyancy"_ustr);
  const float spray_aging = params.extract_input<float>("Spray Aging"_ustr);
  const float foam_aging = params.extract_input<float>("Foam Aging"_ustr);
  const float bubble_aging = params.extract_input<float>("Bubble Aging"_ustr);
  const float ground = params.extract_input<float>("Ground Position"_ustr);
  const float clumping = std::max(params.extract_input<float>("Clumping"_ustr), 0.0f);
  const float clumping_radius = std::max(params.extract_input<float>("Clumping Radius"_ustr),
                                         0.001f);
  const float repellant = std::max(params.extract_input<float>("Repellant"_ustr), 0.0f);
  const float repellant_radius = std::max(params.extract_input<float>("Repellant Radius"_ustr),
                                          0.001f);

  const PointCloud *whitewater = whitewater_set.get_pointcloud();
  if (whitewater == nullptr || whitewater->totpoint == 0 || dt == 0.0f) {
    params.set_output("Whitewater"_ustr, std::move(whitewater_set));
    return;
  }
  Span<float3> fluid_positions;
  VArraySpan<float3> fluid_velocities;
  if (const PointCloud *fluid = fluid_set.get_pointcloud()) {
    fluid_positions = fluid->positions();
    fluid_velocities = *fluid->attributes().lookup_or_default<float3>(
        "velocity", AttrDomain::Point, float3(0.0f));
  }
  const float reach = separation * 2.0f;
  const PointHash hash(fluid_positions, reach);

  PointCloud &points = *whitewater_set.get_pointcloud_for_write();
  MutableSpan<float3> positions = points.positions_for_write();
  bke::MutableAttributeAccessor attributes = points.attributes_for_write();
  bke::SpanAttributeWriter<float3> velocities = attributes.lookup_or_add_for_write_span<float3>(
      "velocity", AttrDomain::Point);
  bke::SpanAttributeWriter<float> ages = attributes.lookup_or_add_for_write_span<float>(
      "age", AttrDomain::Point);
  const VArraySpan<float> lives = *attributes.lookup_or_default<float>(
      "ww_life", AttrDomain::Point, 2.0f);
  bke::SpanAttributeWriter<float> spray = attributes.lookup_or_add_for_write_span<float>(
      "spray", AttrDomain::Point);
  bke::SpanAttributeWriter<float> foam = attributes.lookup_or_add_for_write_span<float>(
      "foam", AttrDomain::Point);
  bke::SpanAttributeWriter<float> bubble = attributes.lookup_or_add_for_write_span<float>(
      "bubble", AttrDomain::Point);
  Array<bool> keep(points.totpoint, true);
  const float inv_reach_sq = 1.0f / (reach * reach);

  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      /* Liquid around the particle: how many, and their average velocity. */
      int neighbors = 0;
      float weight = 0.0f;
      float3 fluid_velocity(0.0f);
      hash.foreach_in_radius(positions[i], reach, [&](const int j, const float distance_sq) {
        neighbors++;
        const float s = 1.0f - distance_sq * inv_reach_sq;
        const float w = s * s * s;
        weight += w;
        fluid_velocity += fluid_velocities[j] * w;
      });
      if (weight > 0.0f) {
        fluid_velocity /= weight;
      }
      float3 &v = velocities.span[i];
      float aging;
      if (neighbors < spray_max) {
        /* Spray: ballistic with air drag. */
        v = (v + gravity * dt) * std::exp(-drag * dt);
        aging = spray_aging;
        spray.span[i] = 1.0f;
        foam.span[i] = 0.0f;
        bubble.span[i] = 0.0f;
      }
      else if (neighbors < bubble_min) {
        /* Foam: carried by the liquid. */
        v = math::interpolate(v, fluid_velocity, foam_advection);
        aging = foam_aging;
        spray.span[i] = 0.0f;
        foam.span[i] = 1.0f;
        bubble.span[i] = 0.0f;
      }
      else {
        /* Bubbles: carried by the liquid and rising. */
        v = math::interpolate(v, fluid_velocity, bubble_advection) -
            gravity * (buoyancy * dt);
        aging = bubble_aging;
        spray.span[i] = 0.0f;
        foam.span[i] = 0.0f;
        bubble.span[i] = 1.0f;
      }
      positions[i] += v * dt;
      ages.span[i] += dt * aging;
      if (ages.span[i] > lives[i] || positions[i].z < ground) {
        keep[i] = false;
      }
    }
  });
  /* Foam pulls together and pushes apart from very close foam, sideways on the surface. */
  if (clumping > 0.0f || repellant > 0.0f) {
    const float reach = std::max(clumping > 0.0f ? clumping_radius : 0.0f,
                                 repellant > 0.0f ? repellant_radius : 0.0f);
    const Array<float3> start(positions.as_span());
    const PointHash foam_hash(start, reach);
    threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        if (foam.span[i] == 0.0f || !keep[i]) {
          continue;
        }
        float3 pull(0.0f);
        float3 push(0.0f);
        float pull_weight = 0.0f;
        foam_hash.foreach_in_radius(start[i], reach, [&](const int j, const float distance_sq) {
          if (j == i || foam.span[j] == 0.0f) {
            return;
          }
          const float distance = std::sqrt(distance_sq);
          const float3 offset = start[j] - start[i];
          if (distance < clumping_radius) {
            const float w = 1.0f - distance / clumping_radius;
            pull += offset * w;
            pull_weight += w;
          }
          if (distance < repellant_radius && distance > 1.0e-6f) {
            const float w = 1.0f - distance / repellant_radius;
            push -= offset / distance * (w * repellant_radius);
          }
        });
        float3 move(0.0f);
        if (pull_weight > 0.0f) {
          move += pull / pull_weight * std::min(clumping * dt, 1.0f);
        }
        move += push * std::min(repellant * dt, 1.0f);
        move.z = 0.0f;
        positions[i] += move;
      }
    });
  }
  velocities.finish();
  ages.finish();
  spray.finish();
  foam.finish();
  bubble.finish();
  points.tag_positions_changed();

  /* Remove particles at the end of their life. */
  IndexMaskMemory memory;
  const IndexMask kept = IndexMask::from_bools(keep, memory);
  if (kept.size() != points.totpoint) {
    PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points, kept.size());
    bke::MutableAttributeAccessor dst = result->attributes_for_write();
    points.attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain != AttrDomain::Point) {
        return;
      }
      bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
          iter.name, AttrDomain::Point, iter.data_type);
      if (writer) {
        array_utils::gather(iter.get().varray, kept, writer.span);
        writer.finish();
      }
    });
    whitewater_set.replace_pointcloud(result);
  }
  params.set_output("Whitewater"_ustr, std::move(whitewater_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeWhitewaterSolver"_ustr);
  ntype.ui_name = "Whitewater Solver";
  ntype.ui_description =
      "Move spray, foam and bubble particles with the liquid by one time step. Use it inside a "
      "simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_whitewater_solver_cc
