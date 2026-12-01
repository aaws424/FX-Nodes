/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * RBD Solver: advances rigid body instances from RBD Configure by one time step. Use it inside a
 * simulation zone with the zone's Delta Time.
 *
 * Position based rigid bodies with substeps (after Müller et al. 2020, "Detailed Rigid Body
 * Simulation with Extended Position Based Dynamics"). Bodies collide through spheres sampled on
 * their surfaces. Each substep:
 * 1. Gravity is added and the bodies are moved and rotated by their velocities.
 * 2. Contacts between bodies, with the ground and with the collision mesh are found and pushed
 *    apart, with friction.
 * 3. Velocities are the change in position and rotation divided by the substep time.
 * 4. A velocity pass applies bounce to the contacts and removes the extra separation speed
 *    that the position corrections add.
 * Glue constraints from RBD Constraints From Proximity hold pieces together until the force on
 * them is larger than their strength.
 * Pieces that stay slow for long enough fall asleep and stop moving until something hits them.
 * An animated collider is given with its previous frame, so it moves smoothly in substeps.
 */

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_rbd.hh"
#include "node_geo_fx_collider.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rbd_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Instance)
      .description("Rigid body instances from RBD Configure");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  {
    auto &p = b.add_panel("Solver"_ustr);
    p.add_input<decl::Int>("Substeps"_ustr)
        .default_value(10)
        .min(1)
        .max(1000)
        .description("Smaller steps per time step. More substeps make stacking and fast pieces "
                     "more reliable");
  }
  {
    auto &p = b.add_panel("Forces"_ustr).default_closed(true);
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
    p.add_input<decl::Float>("Linear Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Slows down movement over time");
    p.add_input<decl::Float>("Angular Damping"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .description("Slows down spinning over time");
  }
  {
    auto &p = b.add_panel("Contacts"_ustr).default_closed(true);
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(2.0f)
        .description("How much pieces resist sliding along each other and the ground");
    p.add_input<decl::Float>("Bounce"_ustr)
        .default_value(0.2f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How much speed is kept when pieces hit something. 0 stops, 1 bounces back "
                     "fully");
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Mesh the pieces collide with. Use Object Info in relative space");
    p.add_input<decl::Geometry>("Previous Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description(
            "The collision geometry of the previous frame, to make an animated collider move "
            "smoothly and push pieces. Pass the collider through the simulation zone and connect "
            "its value from the Simulation Input. Without it, the collider does not move");
    p.add_input<decl::Bool>("Ground Plane"_ustr).default_value(true);
    p.add_input<decl::Float>("Ground Position"_ustr).default_value(0.0f).subtype(PROP_DISTANCE);
  }
  {
    auto &p = b.add_panel("Sleeping"_ustr).default_closed(true);
    p.add_input<decl::Bool>("Sleep"_ustr)
        .default_value(true)
        .description("Pieces that stay slow fall asleep and stop being simulated until hit");
    p.add_input<decl::Float>("Sleep Speed"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .subtype(PROP_VELOCITY)
        .description("Pieces slower than this, in meters per second, start falling asleep");
    p.add_input<decl::Float>("Sleep Time"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .subtype(PROP_TIME_ABSOLUTE)
        .description("Seconds a piece must stay slow before it falls asleep");
  }
}

struct Settings {
  float delta_time;
  int substeps;
  float3 gravity;
  float friction;
  float bounce;
  bool sleep;
  float sleep_speed;
  float sleep_time;
  float linear_damping;
  float angular_damping;
  bool ground;
  float ground_height;
};

struct Body {
  float3 position;
  math::Quaternion rotation;
  float3 velocity;
  float3 angular_velocity;
  float inv_mass;
  float3x3 inv_inertia_local;
  float radius;
  /* Scales of the solver's friction and bounce, from the `friction` and `bounce` attributes. */
  float friction = 1.0f;
  float bounce = 1.0f;
  /* Mass of an awake body. Sleeping bodies act as if they were fixed. */
  float awake_inv_mass;
  float3x3 awake_inv_inertia_local;
  bool asleep = false;
  bool woken = false;
  /* State at the start of the substep, for velocities and friction. */
  float3 previous_position;
  math::Quaternion previous_rotation;
  /* Derived from the rotation, updated while solving. */
  float3x3 rotation_matrix;
  float3x3 inv_inertia_world;
  Span<float3> samples;

  void wake()
  {
    if (!asleep) {
      return;
    }
    asleep = false;
    woken = true;
    inv_mass = awake_inv_mass;
    inv_inertia_local = awake_inv_inertia_local;
    update_derived();
  }

  float3 point_velocity(const float3 &arm) const
  {
    return velocity + math::cross(angular_velocity, arm);
  }

  void update_derived()
  {
    rotation_matrix = math::from_rotation<float3x3>(rotation);
    inv_inertia_world = rotation_matrix * inv_inertia_local * math::transpose(rotation_matrix);
  }

  float3 world(const float3 &local) const
  {
    return position + rotation_matrix * local;
  }

  float3 previous_world(const float3 &local) const
  {
    return previous_position + math::from_rotation<float3x3>(previous_rotation) * local;
  }

  /** Inverse mass for a correction along `direction` at the offset `arm` from the center. */
  float generalized_inv_mass(const float3 &arm, const float3 &direction) const
  {
    if (inv_mass == 0.0f) {
      return 0.0f;
    }
    const float3 r_cross_n = math::cross(arm, direction);
    return inv_mass + math::dot(r_cross_n, inv_inertia_world * r_cross_n);
  }

  /** Rotate by the angular correction `p` (an angular impulse, divided by the inertia). */
  void rotate(const float3 &p)
  {
    if (inv_mass == 0.0f) {
      return;
    }
    const float3 omega = inv_inertia_world * p;
    const math::Quaternion spin(0.0f, omega.x, omega.y, omega.z);
    const math::Quaternion delta = spin * rotation;
    rotation = math::normalize(math::Quaternion(rotation.w + 0.5f * delta.w,
                                                rotation.x + 0.5f * delta.x,
                                                rotation.y + 0.5f * delta.y,
                                                rotation.z + 0.5f * delta.z));
    update_derived();
  }

  float angular_inv_mass(const float3 &axis) const
  {
    return inv_mass == 0.0f ? 0.0f : math::dot(axis, inv_inertia_world * axis);
  }

  /** Apply a positional correction `p` at the offset `arm` from the center. */
  void apply(const float3 &arm, const float3 &p)
  {
    if (inv_mass == 0.0f) {
      return;
    }
    position += p * inv_mass;
    const float3 omega = inv_inertia_world * math::cross(arm, p);
    const math::Quaternion spin(0.0f, omega.x, omega.y, omega.z);
    const math::Quaternion delta = spin * rotation;
    rotation = math::normalize(math::Quaternion(rotation.w + 0.5f * delta.w,
                                                rotation.x + 0.5f * delta.x,
                                                rotation.y + 0.5f * delta.y,
                                                rotation.z + 0.5f * delta.z));
    update_derived();
  }
};

/** A contact that pushed this substep, for the velocity pass. */
struct ActiveContact {
  Body *a;
  Body *b;
  float3 local_a;
  float3 local_b;
  float3 normal;
  float3 surface_velocity;
  float approach_speed;
};

/**
 * Body A sample against body B sample, or against a surface when `b` is null. The surface moved
 * by `surface_motion` during this substep.
 */
static std::optional<ActiveContact> solve_contact(Body &a,
                                                  const float3 &local_a,
                                                  Body *b,
                                                  const float3 &local_b,
                                                  const float3 &static_point,
                                                  const float3 &static_normal,
                                                  const float3 &surface_motion,
                                                  const float substep_time,
                                                  const float friction)
{
  const float3 pa = a.world(local_a);
  float3 normal;
  float penetration;
  float3 pb;
  if (b) {
    pb = b->world(local_b);
    const float3 delta = pa - pb;
    const float distance = math::length(delta);
    penetration = a.radius + b->radius - distance;
    normal = distance > 1.0e-9f ? delta / distance : float3(0.0f, 0.0f, 1.0f);
  }
  else {
    pb = static_point;
    normal = static_normal;
    penetration = a.radius - math::dot(pa - static_point, normal);
  }
  if (penetration <= 0.0f) {
    return std::nullopt;
  }
  const float3 arm_a = pa - a.position;
  const float3 arm_b = b ? pb - b->position : float3(0.0f);
  const float w = a.generalized_inv_mass(arm_a, normal) +
                  (b ? b->generalized_inv_mass(arm_b, normal) : 0.0f);
  if (w <= 0.0f) {
    return std::nullopt;
  }
  /* Speed towards each other before the correction, for bounce. */
  const float3 surface_velocity = surface_motion / substep_time;
  const float3 relative = a.point_velocity(arm_a) -
                          (b ? b->point_velocity(arm_b) : surface_velocity);
  ActiveContact contact{&a, b, local_a, local_b, normal, surface_velocity,
                        math::dot(relative, normal)};
  const float normal_lambda = penetration / w;
  a.apply(arm_a, normal * normal_lambda);
  if (b) {
    b->apply(arm_b, -normal * normal_lambda);
  }

  /* Friction: undo the sliding of the contact points during this substep, up to the friction
   * limit. */
  const float3 slide_a = a.world(local_a) - a.previous_world(local_a);
  const float3 slide_b = b ? b->world(local_b) - b->previous_world(local_b) : surface_motion;
  const float3 slide = slide_a - slide_b;
  const float3 tangential = slide - normal * math::dot(slide, normal);
  const float sliding = math::length(tangential);
  if (sliding < 1.0e-9f) {
    return contact;
  }
  const float3 direction = tangential / sliding;
  const float3 arm_a2 = a.world(local_a) - a.position;
  const float3 arm_b2 = b ? b->world(local_b) - b->position : float3(0.0f);
  const float wt = a.generalized_inv_mass(arm_a2, direction) +
                   (b ? b->generalized_inv_mass(arm_b2, direction) : 0.0f);
  if (wt <= 0.0f) {
    return contact;
  }
  const float friction_lambda = std::min(sliding / wt, friction * normal_lambda);
  a.apply(arm_a2, -direction * friction_lambda);
  if (b) {
    b->apply(arm_b2, direction * friction_lambda);
  }
  return contact;
}

/** Apply a velocity change `dv` along `normal` at the contact, split by the inverse masses. */
/**
 * Velocity correction for all contacts between two bodies (or a body and a surface), merged into
 * one contact at their average point. Correcting many contact points one after another would
 * also spin the body and add energy.
 */
struct MergedContact {
  Body *a = nullptr;
  Body *b = nullptr;
  float3 point_sum = float3(0.0f);
  float3 normal_sum = float3(0.0f);
  float3 surface_velocity_sum = float3(0.0f);
  float approach_sum = 0.0f;
  /* The fastest approach among the samples: the speed of the impact itself. Samples away from
   * the first touching point approach slower, the average would bounce too little. */
  float approach_min = 0.0f;
  int count = 0;
};

static void solve_contact_velocity(const MergedContact &m,
                                   const float bounce,
                                   const float rest_speed)
{
  Body &a = *m.a;
  const float inv_count = 1.0f / float(m.count);
  const float3 normal = math::normalize(m.normal_sum);
  if (math::length_squared(normal) < 0.5f) {
    return;
  }
  const float3 point = m.point_sum * inv_count;
  const float3 surface_velocity = m.surface_velocity_sum * inv_count;
  const float approach_speed = m.approach_min < 0.0f ? m.approach_min :
                                                      m.approach_sum * inv_count;
  const float3 arm_a = point - a.position;
  const float3 arm_b = m.b ? point - m.b->position : float3(0.0f);
  const float3 relative = a.point_velocity(arm_a) -
                          (m.b ? m.b->point_velocity(arm_b) : surface_velocity);
  const float speed = math::dot(relative, normal);
  /* The position correction pushes overlapping pieces apart, which adds speed. Remove it:
   * - Real impacts leave with the bounce speed.
   * - Slow contacts, like resting pieces, stop, so they do not jitter.
   * - Contacts that were already moving apart, like right after a bounce, keep their speed. */
  float target;
  if (approach_speed < -rest_speed) {
    target = -bounce * approach_speed;
  }
  else if (approach_speed < 0.0f) {
    target = 0.0f;
  }
  else {
    target = approach_speed;
  }
  const float change = target - speed;
  const float w = a.generalized_inv_mass(arm_a, normal) +
                  (m.b ? m.b->generalized_inv_mass(arm_b, normal) : 0.0f);
  if (w <= 0.0f || change == 0.0f) {
    return;
  }
  const float3 impulse = normal * (change / w);
  if (a.inv_mass > 0.0f) {
    a.velocity += impulse * a.inv_mass;
    a.angular_velocity += a.inv_inertia_world * math::cross(arm_a, impulse);
  }
  if (m.b && m.b->inv_mass > 0.0f) {
    m.b->velocity -= impulse * m.b->inv_mass;
    m.b->angular_velocity -= m.b->inv_inertia_world * math::cross(arm_b, impulse);
  }
}

/** Glue between two bodies, keeping their relative position and rotation. */
struct Joint {
  int a, b;
  float3 local_a, local_b;
  math::Quaternion rest_rotation;
  float strength;
  int edge;
  bool broken;
};

static void solve_joint(Joint &joint, MutableSpan<Body> bodies, const float h)
{
  Body &a = bodies[joint.a];
  Body &b = bodies[joint.b];
  if (a.inv_mass == 0.0f && b.inv_mass == 0.0f) {
    return;
  }
  float force = 0.0f;
  float torque = 0.0f;
  /* Keep the glue points of both pieces together. */
  const float3 pa = a.world(joint.local_a);
  const float3 pb = b.world(joint.local_b);
  const float3 delta = pb - pa;
  const float distance = math::length(delta);
  if (distance > 1.0e-7f) {
    const float3 n = delta / distance;
    const float3 arm_a = pa - a.position;
    const float3 arm_b = pb - b.position;
    const float w = a.generalized_inv_mass(arm_a, n) + b.generalized_inv_mass(arm_b, n);
    if (w > 0.0f) {
      const float lambda = distance / w;
      a.apply(arm_a, n * lambda);
      b.apply(arm_b, -n * lambda);
      force = lambda / (h * h);
    }
  }
  /* Keep the relative rotation. */
  const math::Quaternion target = a.rotation * joint.rest_rotation;
  const math::Quaternion error = b.rotation *
                                 math::Quaternion(target.w, -target.x, -target.y, -target.z);
  float3 theta = float3(error.x, error.y, error.z) * 2.0f;
  if (error.w < 0.0f) {
    theta = -theta;
  }
  const float angle = math::length(theta);
  if (angle > 1.0e-6f) {
    const float3 axis = theta / angle;
    const float w = a.angular_inv_mass(axis) + b.angular_inv_mass(axis);
    if (w > 0.0f) {
      const float lambda = angle / w;
      a.rotate(axis * lambda);
      b.rotate(-axis * lambda);
      torque = lambda / (h * h);
    }
  }
  if (joint.strength > 0.0f) {
    const float lever = std::max(math::length(joint.local_a) + math::length(joint.local_b),
                                 0.01f);
    if (force > joint.strength || torque > joint.strength * lever) {
      joint.broken = true;
    }
  }
}

struct Sample {
  int body;
  float3 local;
};

struct Contact {
  int a, b;
  float3 local_a, local_b;
};

struct StaticContact {
  int body;
  float3 local;
  float3 point;
  float3 normal;
  float3 motion;
};

/** The collider, which may move from its previous to its current shape during the step. */
struct Collider {
  const Mesh *current = nullptr;
  Span<float3> previous_positions;

  bool animated() const
  {
    return !previous_positions.is_empty();
  }
};

static void step(MutableSpan<Body> bodies,
                 const Span<Sample> samples,
                 const Collider &collider,
                 MutableSpan<Joint> joints,
                 const Settings &settings)
{
  /* An animated collider gets a mesh at its position for each substep. */
  Mesh *moving = collider.animated() ? BKE_mesh_copy_for_eval(*collider.current) : nullptr;
  const Span<float3> current_positions = collider.current ? collider.current->vert_positions() :
                                                            Span<float3>();
  const Span<int> collider_corner_verts = collider.current ? collider.current->corner_verts() :
                                                             Span<int>();
  const Span<int3> collider_tris = collider.current ? collider.current->corner_tris() :
                                                      Span<int3>();
  const float h = settings.delta_time / float(settings.substeps);
  float max_radius = 0.0f;
  for (const Body &body : bodies) {
    max_radius = std::max(max_radius, body.radius);
  }
  Array<float3> world(samples.size());
  std::optional<Bounds<float3>> collider_bounds;
  if (collider.current) {
    collider_bounds = bounds::min_max(current_positions);
    if (collider.animated()) {
      collider_bounds = bounds::merge(*collider_bounds,
                                      *bounds::min_max(collider.previous_positions));
    }
  }

  for (const int substep : IndexRange(settings.substeps)) {
    const float t = float(substep + 1) / float(settings.substeps);
    const Mesh *collider_now = collider.current;
    if (moving) {
      MutableSpan<float3> positions = moving->vert_positions_for_write();
      for (const int i : positions.index_range()) {
        positions[i] = math::interpolate(collider.previous_positions[i], current_positions[i], t);
      }
      moving->tag_positions_changed();
      collider_now = moving;
    }
    /* 1. Move. */
    threading::parallel_for(bodies.index_range(), 64, [&](const IndexRange range) {
      for (Body &body : bodies.slice(range)) {
        body.previous_position = body.position;
        body.previous_rotation = body.rotation;
        if (body.inv_mass == 0.0f) {
          body.update_derived();
          continue;
        }
        body.velocity += settings.gravity * h;
        body.position += body.velocity * h;
        const float3 &w = body.angular_velocity;
        const math::Quaternion spin = math::Quaternion(0.0f, w.x, w.y, w.z) * body.rotation;
        body.rotation = math::normalize(math::Quaternion(body.rotation.w + 0.5f * h * spin.w,
                                                         body.rotation.x + 0.5f * h * spin.x,
                                                         body.rotation.y + 0.5f * h * spin.y,
                                                         body.rotation.z + 0.5f * h * spin.z));
        body.update_derived();
      }
    });

    /* 2. Find contacts. */
    threading::parallel_for(samples.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        world[i] = bodies[samples[i].body].world(samples[i].local);
      }
    });
    const PointHash hash(world, 2.0f * max_radius);
    threading::EnumerableThreadSpecific<Vector<Contact>> thread_contacts;
    threading::EnumerableThreadSpecific<Vector<StaticContact>> thread_static;
    const bke::bvh::Tree *tree = collider_now ? &collider_now->bvh_tris() : nullptr;
    threading::EnumerableThreadSpecific<Vector<int>> thread_wake;
    threading::parallel_for(samples.index_range(), 1024, [&](const IndexRange range) {
      Vector<Contact> &contacts = thread_contacts.local();
      Vector<StaticContact> &static_contacts = thread_static.local();
      for (const int i : range) {
        const Sample &s = samples[i];
        const Body &body = bodies[s.body];
        /* Sleeping and inactive bodies do not search; awake bodies find them. */
        if (body.inv_mass == 0.0f) {
          continue;
        }
        hash.foreach_in_radius(
            world[i], body.radius + max_radius, [&](const int j, const float distance_sq) {
              const Sample &o = samples[j];
              if (o.body == s.body) {
                return;
              }
              const Body &other = bodies[o.body];
              if (other.inv_mass > 0.0f && j <= i) {
                return;
              }
              /* A moving piece that touches a sleeping one wakes it. */
              if (body.asleep && !other.asleep &&
                  math::length(other.velocity) > settings.sleep_speed)
              {
                thread_wake.local().append(s.body);
              }
              if (other.asleep && !body.asleep &&
                  math::length(body.velocity) > settings.sleep_speed)
              {
                thread_wake.local().append(o.body);
              }
              const float reach = body.radius + other.radius;
              if (distance_sq < reach * reach) {
                contacts.append({s.body, o.body, s.local, o.local});
              }
            });
        if (settings.ground && world[i].z < settings.ground_height + body.radius) {
          static_contacts.append({s.body,
                                  s.local,
                                  float3(world[i].x, world[i].y, settings.ground_height),
                                  float3(0.0f, 0.0f, 1.0f),
                                  float3(0.0f)});
        }
        const float pad = body.radius;
        const bool near_collider = collider_bounds &&
                                   world[i].x > collider_bounds->min.x - pad &&
                                   world[i].y > collider_bounds->min.y - pad &&
                                   world[i].z > collider_bounds->min.z - pad &&
                                   world[i].x < collider_bounds->max.x + pad &&
                                   world[i].y < collider_bounds->max.y + pad &&
                                   world[i].z < collider_bounds->max.z + pad;
        if (tree && near_collider) {
          if (const std::optional<bke::bvh::ClosestPointResult> nearest = tree->closest_point(
                  world[i], body.radius))
          {
            /* Push out along the face normal, which points outwards on closed colliders. The
             * direction to the sample would point inwards once the sample is inside. */
            const int3 &face_tri = collider_tris[nearest->index];
            const Span<float3> now_positions = collider_now->vert_positions();
            const float3 &p0 = now_positions[collider_corner_verts[face_tri[0]]];
            const float3 &p1 = now_positions[collider_corner_verts[face_tri[1]]];
            const float3 &p2 = now_positions[collider_corner_verts[face_tri[2]]];
            const float3 face_normal = math::normalize(math::cross(p1 - p0, p2 - p0));
            if (math::length_squared(face_normal) > 0.5f) {
              /* How far the collider surface moved at this point during the substep. */
              float3 motion(0.0f);
              if (collider.animated()) {
                const int3 &tri = collider_tris[nearest->index];
                for (const int k : IndexRange(3)) {
                  const int v = collider_corner_verts[tri[k]];
                  motion += (current_positions[v] - collider.previous_positions[v]) *
                            (nearest->bary_coord[k] / float(settings.substeps));
                }
              }
              static_contacts.append({s.body, s.local, nearest->position, face_normal, motion});
            }
          }
        }
      }
    });

    for (Vector<int> &wake : thread_wake) {
      for (const int i : wake) {
        bodies[i].wake();
      }
    }

    /* Solve contacts one after another; each moves the bodies the next one sees. */
    Vector<ActiveContact> active;
    for (Vector<Contact> &contacts : thread_contacts) {
      for (const Contact &c : contacts) {
        if (const std::optional<ActiveContact> a = solve_contact(bodies[c.a],
                                                                  c.local_a,
                                                                  &bodies[c.b],
                                                                  c.local_b,
                                                                  float3(0.0f),
                                                                  float3(0.0f),
                                                                  float3(0.0f),
                                                                  h,
                                                                  settings.friction *
                                                                      0.5f *
                                                                      (bodies[c.a].friction +
                                                                       bodies[c.b].friction)))
        {
          active.append(*a);
        }
      }
    }
    for (Vector<StaticContact> &contacts : thread_static) {
      for (const StaticContact &c : contacts) {
        if (const std::optional<ActiveContact> a = solve_contact(bodies[c.body],
                                                                  c.local,
                                                                  nullptr,
                                                                  float3(0.0f),
                                                                  c.point,
                                                                  c.normal,
                                                                  c.motion,
                                                                  h,
                                                                  settings.friction *
                                                                      bodies[c.body].friction))
        {
          active.append(*a);
        }
      }
    }

    /* Glue, twice per substep so it stays stiff. */
    for ([[maybe_unused]] const int pass : IndexRange(2)) {
      for (Joint &joint : joints) {
        if (!joint.broken) {
          solve_joint(joint, bodies, h);
        }
      }
    }

    /* 3. Velocities from the change in position and rotation. */
    const float linear_keep = std::exp(-settings.linear_damping * h);
    const float angular_keep = std::exp(-settings.angular_damping * h);
    threading::parallel_for(bodies.index_range(), 64, [&](const IndexRange range) {
      for (Body &body : bodies.slice(range)) {
        if (body.inv_mass == 0.0f) {
          continue;
        }
        body.velocity = (body.position - body.previous_position) / h * linear_keep;
        const math::Quaternion &p = body.previous_rotation;
        const math::Quaternion delta = body.rotation *
                                       math::Quaternion(p.w, -p.x, -p.y, -p.z);
        float3 omega = float3(delta.x, delta.y, delta.z) * (2.0f / h);
        if (delta.w < 0.0f) {
          omega = -omega;
        }
        body.angular_velocity = omega * angular_keep;
      }
    });

    /* 4. Bounce, and remove the separation speed added by position corrections. */
    const float rest_speed = 2.0f * math::length(settings.gravity) * h;
    Map<std::pair<Body *, Body *>, MergedContact> merged;
    for (const ActiveContact &c : active) {
      MergedContact &m = merged.lookup_or_add_default({c.a, c.b});
      m.a = c.a;
      m.b = c.b;
      m.point_sum += c.a->world(c.local_a);
      m.normal_sum += c.normal;
      m.surface_velocity_sum += c.surface_velocity;
      m.approach_sum += c.approach_speed;
      m.approach_min = std::min(m.approach_min, c.approach_speed);
      m.count++;
    }
    for (const MergedContact &m : merged.values()) {
      const float bounce_scale = m.b ? 0.5f * (m.a->bounce + m.b->bounce) : m.a->bounce;
      solve_contact_velocity(m, std::clamp(settings.bounce * bounce_scale, 0.0f, 1.0f), rest_speed);
    }
  }
  if (moving) {
    BKE_id_free(nullptr, moving);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet collision_set = fx::collision_geometry(params.extract_input<GeometrySet>("Collision Geometry"_ustr));
  const GeometrySet previous_collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Previous Collision Geometry"_ustr));
  Settings settings;
  settings.delta_time = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  settings.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  settings.gravity = params.extract_input<float3>("Gravity"_ustr);
  settings.friction = std::max(params.extract_input<float>("Friction"_ustr), 0.0f);
  settings.bounce = std::clamp(params.extract_input<float>("Bounce"_ustr), 0.0f, 1.0f);
  settings.sleep = params.extract_input<bool>("Sleep"_ustr);
  settings.sleep_speed = std::max(params.extract_input<float>("Sleep Speed"_ustr), 0.0f);
  settings.sleep_time = std::max(params.extract_input<float>("Sleep Time"_ustr), 0.0f);
  settings.linear_damping = std::max(params.extract_input<float>("Linear Damping"_ustr), 0.0f);
  settings.angular_damping = std::max(params.extract_input<float>("Angular Damping"_ustr), 0.0f);
  settings.ground = params.extract_input<bool>("Ground Plane"_ustr);
  settings.ground_height = params.extract_input<float>("Ground Position"_ustr);

  bke::Instances *instances = geometry_set.get_instances_for_write();
  if (instances == nullptr || instances->instances_num() == 0 || settings.delta_time == 0.0f) {
    params.set_output("Geometry"_ustr, std::move(geometry_set));
    return;
  }
  Collider collider;
  collider.current = collision_set.get_mesh();
  if (collider.current && collider.current->faces_num == 0) {
    collider.current = nullptr;
  }
  if (collider.current) {
    const Mesh *previous = previous_collision_set.get_mesh();
    if (previous && previous != collider.current &&
        previous->verts_num == collider.current->verts_num)
    {
      collider.previous_positions = previous->vert_positions();
    }
    else if (previous && previous->verts_num != collider.current->verts_num) {
      params.error_message_add(
          NodeWarningType::Warning,
          TIP_("Previous Collision Geometry needs the same number of points, it is ignored"));
    }
  }

  bke::MutableAttributeAccessor attributes = instances->attributes_for_write();
  const VArraySpan<float> masses = *attributes.lookup_or_default<float>(
      rbd::mass_name, AttrDomain::Instance, 1.0f);
  const VArraySpan<float4x4> inv_inertias = *attributes.lookup_or_default<float4x4>(
      rbd::inv_inertia_name, AttrDomain::Instance, float4x4::identity());
  const VArraySpan<bool> actives = *attributes.lookup_or_default<bool>(
      rbd::active_name, AttrDomain::Instance, true);
  const VArraySpan<float> radii = *attributes.lookup_or_default<float>(
      rbd::radius_name, AttrDomain::Instance, 0.025f);
  const VArraySpan<float> frictions = *attributes.lookup_or_default<float>(
      rbd::friction_name, AttrDomain::Instance, 1.0f);
  const VArraySpan<float> bounces = *attributes.lookup_or_default<float>(
      rbd::bounce_name, AttrDomain::Instance, 1.0f);
  bke::SpanAttributeWriter<float3> velocities = attributes.lookup_or_add_for_write_span<float3>(
      rbd::velocity_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> angular_velocities =
      attributes.lookup_or_add_for_write_span<float3>(rbd::angular_velocity_name,
                                                      AttrDomain::Instance);
  /* Seconds each piece has been slow, it sleeps after the Sleep Time. */
  bke::SpanAttributeWriter<float> sleep_times = attributes.lookup_or_add_for_write_span<float>(
      "rbd_sleep_time", AttrDomain::Instance);

  /* Collision samples for each referenced mesh, made once per step. */
  const Span<bke::InstanceReference> references = instances->references();
  const Span<int> handles = instances->reference_handles();
  MutableSpan<float4x4> transforms = instances->transforms_for_write();
  Array<Body> bodies(instances->instances_num());
  Vector<Sample> samples;
  for (const int i : bodies.index_range()) {
    Body &body = bodies[i];
    const float4x4 &transform = transforms[i];
    body.position = transform.location();
    body.rotation = math::normalize(math::to_quaternion(math::normalize(transform.view<3, 3>())));
    body.velocity = velocities.span[i];
    body.angular_velocity = angular_velocities.span[i];
    body.inv_mass = (actives[i] && masses[i] > 0.0f) ? 1.0f / masses[i] : 0.0f;
    body.friction = std::max(frictions[i], 0.0f);
    body.bounce = std::max(bounces[i], 0.0f);
    /* The inverse inertia is stored per kilogram. */
    body.inv_inertia_local = body.inv_mass > 0.0f ? float3x3(inv_inertias[i]) * body.inv_mass :
                                                    float3x3::zero();
    body.awake_inv_mass = body.inv_mass;
    body.awake_inv_inertia_local = body.inv_inertia_local;
    if (settings.sleep && body.inv_mass > 0.0f && sleep_times.span[i] >= settings.sleep_time) {
      /* Sleeping pieces act fixed until something wakes them. */
      body.asleep = true;
      body.inv_mass = 0.0f;
      body.inv_inertia_local = float3x3::zero();
      body.velocity = float3(0.0f);
      body.angular_velocity = float3(0.0f);
    }
    body.radius = std::max(radii[i], 1.0e-5f);
    body.update_derived();

    const bke::InstanceReference &reference = references[handles[i]];
    if (reference.type() != bke::InstanceReference::Type::GeometrySet) {
      continue;
    }
    const Mesh *mesh = reference.geometry_set().get_mesh();
    if (mesh == nullptr) {
      continue;
    }
    const Span<float3> local = rbd::cached_sample_surface(
        *mesh, body.radius * 2.0f, body.radius);
    body.samples = local;
    for (const float3 &s : local) {
      samples.append({i, s});
    }
  }

  /* Glue constraints from RBD Constraints From Proximity, stored as a mesh next to the
   * instances. */
  Vector<Joint> joints;
  const Mesh *network = geometry_set.get_mesh();
  if (network && network->verts_num == bodies.size() &&
      network->attributes().contains("rbd_anchor_a"))
  {
    const bke::AttributeAccessor network_attributes = network->attributes();
    const VArraySpan<float3> anchor_a = *network_attributes.lookup<float3>("rbd_anchor_a",
                                                                           AttrDomain::Edge);
    const VArraySpan<float3> anchor_b = *network_attributes.lookup_or_default<float3>(
        "rbd_anchor_b", AttrDomain::Edge, float3(0.0f));
    const VArraySpan<math::Quaternion> rest = *network_attributes.lookup_or_default<
        math::Quaternion>("rbd_rest_rotation", AttrDomain::Edge, math::Quaternion::identity());
    const VArraySpan<float> strength = *network_attributes.lookup_or_default<float>(
        "rbd_strength", AttrDomain::Edge, 0.0f);
    const VArraySpan<bool> broken = *network_attributes.lookup_or_default<bool>(
        "rbd_broken", AttrDomain::Edge, false);
    const Span<int2> edges = network->edges();
    for (const int e : edges.index_range()) {
      if (!broken[e]) {
        joints.append({edges[e][0],
                       edges[e][1],
                       anchor_a[e],
                       anchor_b[e],
                       rest[e],
                       strength[e],
                       e,
                       false});
      }
    }
  }

  step(bodies, samples, collider, joints, settings);

  /* Store broken glue, and move the network points to the pieces. */
  if (network && !joints.is_empty()) {
    Mesh &network_write = *geometry_set.get_mesh_for_write();
    bke::SpanAttributeWriter<bool> broken =
        network_write.attributes_for_write().lookup_or_add_for_write_span<bool>(
            "rbd_broken", AttrDomain::Edge);
    for (const Joint &joint : joints) {
      if (joint.broken) {
        broken.span[joint.edge] = true;
      }
    }
    broken.finish();
    MutableSpan<float3> centers = network_write.vert_positions_for_write();
    for (const int i : bodies.index_range()) {
      centers[i] = bodies[i].position;
    }
    network_write.tag_positions_changed();
  }

  for (const int i : bodies.index_range()) {
    const Body &body = bodies[i];
    transforms[i] = math::from_loc_rot<float4x4>(body.position, body.rotation);
    velocities.span[i] = body.velocity;
    angular_velocities.span[i] = body.angular_velocity;
    if (!settings.sleep || body.awake_inv_mass == 0.0f || body.woken) {
      sleep_times.span[i] = 0.0f;
    }
    else if (!body.asleep) {
      /* Angular speed is compared at the scale of the piece, roughly a few times its spacing. */
      const bool slow = math::length(body.velocity) < settings.sleep_speed &&
                        math::length(body.angular_velocity) * 0.25f < settings.sleep_speed;
      sleep_times.span[i] = slow ? sleep_times.span[i] + settings.delta_time : 0.0f;
    }
  }
  velocities.finish();
  angular_velocities.finish();
  sleep_times.finish();
  /* Count the steps, so Vellum and FLIP know whether this solver ran before them. */
  {
    bke::SpanAttributeWriter<int> steps = attributes.lookup_or_add_for_write_span<int>(
        "rbd_steps", AttrDomain::Instance);
    const int next = steps.span.is_empty() ? 1 : steps.span[0] + 1;
    steps.span.fill(next);
    steps.finish();
  }

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRBDSolver"_ustr);
  ntype.ui_name = "RBD Solver";
  ntype.ui_description =
      "Simulate rigid body instances from RBD Configure by one time step. Use it inside a "
      "simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rbd_solver_cc
