/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Coupling of point based solvers (Vellum, FLIP) with rigid bodies from the RBD Solver.
 *
 * The bodies are loaded from their instances, points are pushed out of the bodies' meshes, and
 * the bodies get the reaction, either:
 * - As momentum: the bodies do not move during the other solver's step, and the momentum the
 *   points gain is added to the bodies' velocities for the next frame. Stable for liquids, where
 *   many light particles push.
 * - As position: the bodies take their share of each push right away, by mass, and are stopped by
 *   the ground. This lets constrained points, like pinned cloth, hold a heavy body up.
 */

#include <optional>

#include "BLI_array.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_axis_angle.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_geometry_set.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"

#include "node_geo_rbd.hh"

namespace blender::nodes::rbd {

struct BodySet {
  Vector<const Mesh *> meshes;
  Array<float3> position;
  Array<float3x3> rotation;
  Array<float3> velocity;
  Array<float3> angular_velocity;
  Array<float> inv_mass;
  Array<float3x3> inv_inertia_world;
  Array<float> bounding_radius;
  /* Position coupling: how far the points moved each body during this step. */
  Array<float3> displacement;
  Array<float3> rotation_change;
  /* Momentum coupling: the momentum the points gave each body, and its moment. */
  Array<float3> impulse;
  Array<float3> angular_impulse;
  /**
   * Whether the RBD Solver already moved the bodies this step (RBD Solver before this solver).
   * Otherwise (this solver first) the bodies stay where they are during the step and only get
   * velocity changes, which the RBD Solver then integrates. Found from step counters, so both
   * orders work.
   */
  bool rbd_stepped = true;
  int rbd_steps = 0;

  int size() const
  {
    return meshes.size();
  }

  /** Body transform at the substep fraction `t` of the step, including position pushes. */
  float4x4 transform(const int body, const float t, const float delta_time) const
  {
    const float back = rbd_stepped ? (1.0f - t) * delta_time : 0.0f;
    const float3 location = position[body] - velocity[body] * back + displacement[body];
    const float3 turn = rotation_change[body] - angular_velocity[body] * back;
    const float angle = math::length(turn);
    float3x3 r = rotation[body];
    if (angle > 1.0e-9f) {
      r = math::from_rotation<float3x3>(math::AxisAngle(turn / angle, angle)) * r;
    }
    float4x4 result = float4x4(r);
    result.location() = location;
    return result;
  }

  float3 point_velocity(const int body, const float3 &point, const float3 &center) const
  {
    return velocity[body] + math::cross(angular_velocity[body], point - center);
  }
};

/** The rigid bodies of an instances geometry, as the RBD Solver left them. */
inline std::optional<BodySet> load_bodies(const bke::GeometrySet &set)
{
  const bke::Instances *instances = set.get_instances();
  if (instances == nullptr || instances->instances_num() == 0) {
    return std::nullopt;
  }
  BodySet bodies;
  const int bodies_num = instances->instances_num();
  const bke::AttributeAccessor attributes = instances->attributes();
  const VArraySpan<float> masses = *attributes.lookup_or_default<float>(
      mass_name, bke::AttrDomain::Instance, 1.0f);
  const VArraySpan<float4x4> inv_inertias = *attributes.lookup_or_default<float4x4>(
      inv_inertia_name, bke::AttrDomain::Instance, float4x4::identity());
  const VArraySpan<bool> actives = *attributes.lookup_or_default<bool>(
      active_name, bke::AttrDomain::Instance, true);
  const VArraySpan<float3> velocities = *attributes.lookup_or_default<float3>(
      velocity_name, bke::AttrDomain::Instance, float3(0.0f));
  const VArraySpan<float3> angular = *attributes.lookup_or_default<float3>(
      angular_velocity_name, bke::AttrDomain::Instance, float3(0.0f));
  bodies.position.reinitialize(bodies_num);
  bodies.rotation.reinitialize(bodies_num);
  bodies.velocity = Array<float3>(Span<float3>(velocities));
  bodies.angular_velocity = Array<float3>(Span<float3>(angular));
  bodies.inv_mass.reinitialize(bodies_num);
  bodies.inv_inertia_world.reinitialize(bodies_num);
  bodies.bounding_radius = Array<float>(bodies_num, 0.0f);
  bodies.displacement = Array<float3>(bodies_num, float3(0.0f));
  bodies.rotation_change = Array<float3>(bodies_num, float3(0.0f));
  bodies.impulse = Array<float3>(bodies_num, float3(0.0f));
  bodies.angular_impulse = Array<float3>(bodies_num, float3(0.0f));
  const Span<float4x4> transforms = instances->transforms();
  const Span<int> handles = instances->reference_handles();
  const Span<bke::InstanceReference> references = instances->references();
  for (const int i : IndexRange(bodies_num)) {
    const float3x3 rotation = math::normalize(transforms[i].view<3, 3>());
    bodies.position[i] = transforms[i].location();
    bodies.rotation[i] = rotation;
    bodies.inv_mass[i] = (actives[i] && masses[i] > 0.0f) ? 1.0f / masses[i] : 0.0f;
    bodies.inv_inertia_world[i] = bodies.inv_mass[i] > 0.0f ?
                                      rotation *
                                          (float3x3(inv_inertias[i]) * bodies.inv_mass[i]) *
                                          math::transpose(rotation) :
                                      float3x3::zero();
    const bke::InstanceReference &reference = references[handles[i]];
    const Mesh *mesh = reference.type() == bke::InstanceReference::Type::GeometrySet ?
                           reference.geometry_set().get_mesh() :
                           nullptr;
    if (mesh && mesh->faces_num == 0) {
      mesh = nullptr;
    }
    bodies.meshes.append(mesh);
    if (mesh) {
      for (const float3 &v : mesh->vert_positions()) {
        bodies.bounding_radius[i] = std::max(bodies.bounding_radius[i], math::length(v));
      }
    }
  }
  const VArraySpan<int> rbd_steps = *attributes.lookup_or_default<int>(
      "rbd_steps", bke::AttrDomain::Instance, 0);
  const VArraySpan<int> coupled_steps = *attributes.lookup_or_default<int>(
      "rbd_coupled_steps", bke::AttrDomain::Instance, 0);
  bodies.rbd_steps = rbd_steps[0];
  bodies.rbd_stepped = rbd_steps[0] > coupled_steps[0];
  return bodies;
}

/** Write the coupling's effect back to the instances: moves and velocity changes. */
inline void store_bodies(const BodySet &bodies, bke::GeometrySet &set, const float delta_time)
{
  bke::Instances &instances = *set.get_instances_for_write();
  MutableSpan<float4x4> transforms = instances.transforms_for_write();
  bke::MutableAttributeAccessor attributes = instances.attributes_for_write();
  bke::SpanAttributeWriter<float3> velocities = attributes.lookup_or_add_for_write_span<float3>(
      velocity_name, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> angular = attributes.lookup_or_add_for_write_span<float3>(
      angular_velocity_name, bke::AttrDomain::Instance);
  bke::SpanAttributeWriter<float> sleep_time = attributes.lookup_or_add_for_write_span<float>(
      "rbd_sleep_time", bke::AttrDomain::Instance);
  for (const int i : IndexRange(bodies.size())) {
    const bool moved = math::length_squared(bodies.displacement[i]) > 0.0f ||
                       math::length_squared(bodies.rotation_change[i]) > 0.0f;
    const bool pushed = math::length_squared(bodies.impulse[i]) > 0.0f;
    if (!moved && !pushed) {
      continue;
    }
    if (moved) {
      if (bodies.rbd_stepped) {
        const float3 scale = math::to_scale(transforms[i]);
        transforms[i] = bodies.transform(i, 1.0f, delta_time) *
                        math::from_scale<float4x4>(scale);
      }
      velocities.span[i] += bodies.displacement[i] / delta_time;
      angular.span[i] += bodies.rotation_change[i] / delta_time;
    }
    if (pushed) {
      velocities.span[i] += bodies.impulse[i] * bodies.inv_mass[i];
      angular.span[i] += bodies.inv_inertia_world[i] * bodies.angular_impulse[i];
    }
    sleep_time.span[i] = 0.0f;
  }
  velocities.finish();
  angular.finish();
  sleep_time.finish();
  bke::SpanAttributeWriter<int> coupled = attributes.lookup_or_add_for_write_span<int>(
      "rbd_coupled_steps", bke::AttrDomain::Instance);
  coupled.span.fill(bodies.rbd_stepped ? bodies.rbd_steps : bodies.rbd_steps + 1);
  coupled.finish();
}

enum class Coupling {
  /** Points move out, the body gets their momentum later. */
  Momentum,
  /** Points and body share each push by their masses. */
  Position,
  /**
   * The body moves out of the points, which stay. Run after constrained points (like cloth) were
   * solved: what still pushes into the body is the support of the constraints, which holds a body
   * up however heavy it is.
   */
  MoveBodies,
};

/**
 * Push points out of the bodies' meshes at the substep fraction `t`. A point that crossed a body
 * surface during the substep goes back to the side it came from; a point closer than its radius
 * is pushed out along the face normal. Friction removes sliding against the body's surface.
 * Returns true when any point touched a body.
 */
inline bool push_points_out(BodySet &bodies,
                            MutableSpan<float3> positions,
                            const Span<float3> previous,
                            const Span<float> radii,
                            const Span<float> inv_mass,
                            const float friction,
                            const float t,
                            const float h,
                            const float delta_time,
                            const Coupling coupling,
                            const Span<bool> supported = {},
                            const bool only_loose = false,
                            const float support_weight = 1.0f)
{
  const int bodies_num = bodies.size();
  Array<float4x4> transforms(bodies_num);
  Array<float4x4> inverse(bodies_num);
  /* Where the body was at the previous substep, so a moving body sweeps through the points. */
  Array<float4x4> inverse_previous(bodies_num);
  const float t_previous = std::max(t - h / std::max(delta_time, 1.0e-9f), 0.0f);
  for (const int b : IndexRange(bodies_num)) {
    transforms[b] = bodies.transform(b, t, delta_time);
    inverse[b] = math::invert(transforms[b]);
    inverse_previous[b] = math::invert(bodies.transform(b, t_previous, delta_time));
  }
  struct Push {
    int body;
    float3 arm;
    float3 amount;
  };
  threading::EnumerableThreadSpecific<Vector<Push>> thread_pushes;
  threading::parallel_for(positions.index_range(), 256, [&](const IndexRange range) {
    Vector<Push> &pushes = thread_pushes.local();
    for (const int i : range) {
      if (inv_mass[i] == 0.0f || (only_loose && !supported.is_empty() && supported[i])) {
        continue;
      }
      for (const int b : IndexRange(bodies_num)) {
        const Mesh *mesh = bodies.meshes[b];
        if (mesh == nullptr) {
          continue;
        }
        const float reach = bodies.bounding_radius[b] + radii[i] +
                            math::distance(positions[i], previous[i]);
        if (math::distance_squared(positions[i], transforms[b].location()) > reach * reach) {
          continue;
        }
        const bke::bvh::Tree &tree = mesh->bvh_tris();
        const float3 local = math::transform_point(inverse[b], positions[i]);
        const float3 local_previous = math::transform_point(inverse_previous[b], previous[i]);
        float3 target_local;
        bool hit = false;
        const float3 motion = local - local_previous;
        const float motion_length = math::length(motion);
        if (motion_length > 1.0e-9f) {
          const bke::bvh::Ray ray(local_previous, motion / motion_length, motion_length);
          if (const std::optional<bke::bvh::RayHit> ray_hit = tree.ray_intersect(ray)) {
            float3 normal = math::normalize(ray_hit->normal);
            if (math::dot(normal, motion) > 0.0f) {
              normal = -normal;
            }
            target_local = ray_hit->position(ray) + normal * radii[i];
            hit = true;
          }
        }
        if (!hit) {
          if (const std::optional<bke::bvh::ClosestPointResult> nearest = tree.closest_point(
                  local, radii[i]))
          {
            const Span<float3> body_positions = mesh->vert_positions();
            const Span<int> corner_verts = mesh->corner_verts();
            const int3 &tri = mesh->corner_tris()[nearest->index];
            float3 normal = math::normalize(
                math::cross(body_positions[corner_verts[tri[1]]] -
                                body_positions[corner_verts[tri[0]]],
                            body_positions[corner_verts[tri[2]]] -
                                body_positions[corner_verts[tri[0]]]));
            if (math::dot(local_previous - nearest->position, normal) < 0.0f) {
              normal = -normal;
            }
            target_local = nearest->position + normal * radii[i];
            hit = true;
          }
        }
        if (!hit) {
          continue;
        }
        const float3 correction = math::transform_point(transforms[b], target_local) -
                                  positions[i];
        const float length = math::length(correction);
        if (length < 1.0e-9f) {
          continue;
        }
        const float3 normal = correction / length;
        const float3 center = transforms[b].location();
        const float3 arm = positions[i] - center;
        if (coupling == Coupling::MoveBodies) {
          /* Loose points like grains do not shove bodies out: that made them jitter. Only
           * constrained points, like cloth, carry a body this way. */
          if (!supported.is_empty() && !supported[i]) {
            continue;
          }
          /* Only where the body moves into the points, like a weight falling on cloth. Points
           * that move into a still body are pushed by the Position pass instead. */
          const float3 body_velocity = bodies.point_velocity(
              b, positions[i], transforms[b].location());
          if (bodies.inv_mass[b] > 0.0f && math::dot(body_velocity, correction / length) > 2.0f * h * 9.81f) {
            pushes.append({b, positions[i] - transforms[b].location(), -correction});
          }
          continue;
        }
        float share = 1.0f;
        if (coupling == Coupling::Position && bodies.inv_mass[b] > 0.0f) {
          const float3 arm_cross = math::cross(arm, normal);
          const float body_w = bodies.inv_mass[b] +
                               math::dot(arm_cross, bodies.inv_inertia_world[b] * arm_cross);
          /* A loose point under the body is held by the pile below it, so it counts as much
           * heavier than the body: the body moves out of the sand instead of pushing the grains
           * aside and sinking, however heavy it is. */
          const bool below = correction.z < -0.5f * length;
          const float point_w = (below && !supported.is_empty() && !supported[i]) ?
                                    std::min(inv_mass[i], body_w) * support_weight :
                                    inv_mass[i];
          share = point_w / (point_w + body_w);
        }
        const float3 before = positions[i];
        positions[i] += correction * share;
        /* Friction against the moving surface of the body. */
        const float3 surface_motion = bodies.point_velocity(b, positions[i], center) * h;
        const float3 slide = positions[i] - previous[i] - surface_motion;
        const float3 tangential = slide - normal * math::dot(slide, normal);
        positions[i] -= tangential * (friction * share);
        if (bodies.inv_mass[b] == 0.0f) {
          continue;
        }
        if (coupling == Coupling::Position) {
          pushes.append({b, arm, -correction * (1.0f - share)});
        }
        else {
          /* The momentum the point gained, given back to the body. */
          pushes.append({b, arm, -(positions[i] - before) * (1.0f / (inv_mass[i] * h))});
        }
      }
    }
  });
  Array<float3> linear(bodies_num, float3(0.0f));
  Array<float3> angular(bodies_num, float3(0.0f));
  Array<int> counts(bodies_num, 0);
  bool any = false;
  for (Vector<Push> &pushes : thread_pushes) {
    for (const Push &push : pushes) {
      linear[push.body] += push.amount;
      angular[push.body] += math::cross(push.arm, push.amount);
      counts[push.body]++;
      any = true;
    }
  }
  for (const int b : IndexRange(bodies_num)) {
    if (counts[b] == 0) {
      continue;
    }
    if (coupling == Coupling::MoveBodies) {
      /* Many points push the same way; the body moves by their average. */
      /* Half: the rest pushes the points, so the cloth sags under the weight. */
      const float average = 0.5f / float(counts[b]);
      bodies.displacement[b] += linear[b] * average;
      bodies.rotation_change[b] += bodies.inv_inertia_world[b] * angular[b] * average /
                                   std::max(bodies.inv_mass[b], 1.0e-9f);
    }
    else if (coupling == Coupling::Position) {
      /* The average push: many contacts pushing at once, like a box resting on sand, added up
       * to a large overshoot and made the body shake. */
      const float relaxation = 1.0f / float(counts[b]);
      bodies.displacement[b] += linear[b] * relaxation;
      bodies.rotation_change[b] += bodies.inv_inertia_world[b] * angular[b] * relaxation /
                                   std::max(bodies.inv_mass[b], 1.0e-9f);
    }
    else {
      bodies.impulse[b] += linear[b];
      bodies.angular_impulse[b] += angular[b];
    }
  }
  return any;
}

/**
 * Position coupling: the bodies move during the other solver's step, so the ground has to stop
 * them there too. A body whose mesh dips below the ground is lifted out and stops falling.
 */
inline void ground_bodies(BodySet &bodies,
                          const float ground,
                          const float t,
                          const float delta_time)
{
  for (const int b : IndexRange(bodies.size())) {
    const Mesh *mesh = bodies.meshes[b];
    if (mesh == nullptr || bodies.inv_mass[b] == 0.0f) {
      continue;
    }
    const float4x4 transform = bodies.transform(b, t, delta_time);
    float lowest = std::numeric_limits<float>::max();
    for (const float3 &v : mesh->vert_positions()) {
      lowest = std::min(lowest, math::transform_point(transform, v).z);
    }
    if (lowest < ground) {
      bodies.displacement[b].z += ground - lowest;
      /* It no longer falls, also not later in the step. */
      bodies.velocity[b].z = std::max(bodies.velocity[b].z, 0.0f);
    }
  }
}

}  // namespace blender::nodes::rbd
