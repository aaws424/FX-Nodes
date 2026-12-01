/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Solver: advances a mesh set up with the Vellum Configure nodes by one time step. Use it
 * inside a simulation zone, with the zone's Delta Time.
 *
 * Extended position based dynamics (XPBD) with substeps:
 * 1. Gravity is added to the velocity and the points are moved.
 * 2. Pinned points are moved towards the pin target.
 * 3. Constraints are solved, colored so each color runs in parallel (Gauss-Seidel), then the
 *    pressure of closed pieces, then shape matching of pieces.
 * 4. Collisions with the ground, the collision geometry and other points are resolved.
 * 5. The velocity is the position change divided by the substep time.
 *
 * Rigid bodies from the RBD Solver can be given too. Points collide with them, and the pushes
 * are added to the bodies' velocities, which the RBD Solver uses in the next frame.
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_math_axis_angle.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_instances.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_rbd.hh"
#include "node_geo_rbd_coupling.hh"
#include "node_geo_vellum.hh"
#include "node_geo_fx_collider.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh set up with Vellum Configure nodes");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Geometry>("Rigid Bodies"_ustr)
      .supported_type(GeometryComponent::Type::Instance)
      .description("Rigid bodies from the RBD Solver. Points and bodies push each other");
  b.add_output<decl::Geometry>("Rigid Bodies"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("The rigid bodies with the pushes from the points added to their velocities");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  {
    auto &p = b.add_panel("Solver"_ustr);
    p.add_input<decl::Int>("Substeps"_ustr)
        .default_value(5)
        .min(1)
        .max(1000)
        .description("Number of smaller steps per time step. More substeps make constraints "
                     "stiffer and collisions more reliable");
    p.add_input<decl::Int>("Constraint Iterations"_ustr)
        .default_value(10)
        .min(1)
        .max(1000)
        .description("Number of times the constraints are solved in each substep");
  }
  {
    auto &p = b.add_panel("Forces"_ustr).default_closed(true);
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
    p.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Fraction of the velocity removed each second");
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Mesh the points collide with. Use Object Info in relative space");
    p.add_input<decl::Geometry>("Previous Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description(
            "The collision geometry of the previous frame, to make an animated collider move "
            "smoothly and push points. Pass the collider through the simulation zone and connect "
            "its value from the Simulation Input. Without it, the collider does not move");
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How much sliding is removed on contact with the ground, colliders and other "
                     "points");
    p.add_input<decl::Bool>("Self Collisions"_ustr)
        .default_value(true)
        .description("Points collide with other points that they are not constrained to");
    p.add_input<decl::Int>("Collision Passes"_ustr)
        .default_value(3)
        .min(1)
        .max(100)
        .description("Number of times self collisions are solved in each substep. More passes "
                     "stop dense piles like grains from overlapping");
    p.add_input<decl::Bool>("Ground Plane"_ustr).default_value(false);
    p.add_input<decl::Float>("Ground Position"_ustr)
        .default_value(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Height of the ground plane");
  }
  {
    auto &p = b.add_panel("Pinning"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Pin Target"_ustr)
        .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
        .description(
            "Pinned points follow the point with the same index in this geometry, for example the "
            "animated source mesh. Without it, pinned points stay where they are");
  }
}

using Settings = vellum::SolverSettings;

/** Constraints in a compact form for the solver. */
struct Constraints {
  Array<int2> points;
  Array<float> rest;
  Array<float> stiffness;
  Array<float> compliance;
  Array<float> compression_compliance;
  Array<float> damping;
  Array<int> break_type;
  Array<float> break_threshold;
  Array<float> plastic_threshold;
  Array<float> plastic_rate;
  Array<float> plastic_hardening;
  /** Force on each constraint in the last substep, in newtons. */
  Array<float> stress;
  /** Broken during this step. They are skipped from then on. */
  Array<bool> broken;
  Array<bool> is_glue;
  Array<int> edge_index;
  Array<int> color_offsets;
  Array<int> color_indices;
  GroupedSpan<int> by_color;
  /* Constraints of each point, to skip self collisions between constrained points. */
  Array<int> point_offsets;
  Array<int> point_indices;
  GroupedSpan<int> by_point;

  bool connected(const int a, const int b) const
  {
    for (const int c : by_point[a]) {
      if (points[c][0] == b || points[c][1] == b) {
        return true;
      }
    }
    return false;
  }
};

static Constraints gather_constraints(const Mesh &mesh)
{
  const bke::AttributeAccessor attributes = mesh.attributes();
  const Span<int2> edges = mesh.edges();
  const auto get_float = [&](const StringRef name, const float fallback) {
    return VArraySpan<float>(
        *attributes.lookup_or_default<float>(name, AttrDomain::Edge, fallback));
  };
  const VArraySpan<int> types = *attributes.lookup_or_default<int>(
      vellum::type_name, AttrDomain::Edge, 0);
  const VArraySpan<float> rest = get_float(vellum::rest_name, 0.0f);
  const VArraySpan<float> stiffness = get_float(vellum::stiffness_name, 0.0f);
  const VArraySpan<float> breaks = get_float(vellum::break_name, 0.0f);
  const VArraySpan<int> break_types = *attributes.lookup_or_default<int>(
      vellum::break_type_name, AttrDomain::Edge, int(vellum::BREAK_STRETCH_RATIO));
  const VArraySpan<bool> broken = *attributes.lookup_or_default<bool>(
      vellum::broken_name, AttrDomain::Edge, false);
  const bool has_compression = attributes.contains(vellum::compression_name);
  const VArraySpan<float> compression = get_float(vellum::compression_name, 0.0f);
  const VArraySpan<float> damping = get_float(vellum::damping_name, 0.0f);
  const VArraySpan<float> plastic_threshold = get_float(vellum::plastic_threshold_name, 0.0f);
  const VArraySpan<float> plastic_rate = get_float(vellum::plastic_rate_name, 0.0f);
  const VArraySpan<float> plastic_hardening = get_float(vellum::plastic_hardening_name, 0.0f);

  Vector<int> active;
  for (const int i : edges.index_range()) {
    if (types[i] != 0 && !broken[i] && stiffness[i] > 0.0f && edges[i][0] != edges[i][1]) {
      active.append(i);
    }
  }
  const int num = active.size();
  Constraints c;
  c.points.reinitialize(num);
  c.rest.reinitialize(num);
  c.stiffness.reinitialize(num);
  c.compliance.reinitialize(num);
  c.compression_compliance.reinitialize(num);
  c.damping.reinitialize(num);
  c.break_type.reinitialize(num);
  c.break_threshold.reinitialize(num);
  c.plastic_threshold.reinitialize(num);
  c.plastic_rate.reinitialize(num);
  c.plastic_hardening.reinitialize(num);
  c.stress = Array<float>(num, 0.0f);
  c.broken = Array<bool>(num, false);
  c.is_glue.reinitialize(num);
  c.edge_index.reinitialize(num);
  for (const int i : IndexRange(num)) {
    const int edge = active[i];
    c.points[i] = edges[edge];
    c.rest[i] = rest[edge];
    c.stiffness[i] = stiffness[edge];
    c.compliance[i] = 1.0f / stiffness[edge];
    const float compress = has_compression ? compression[edge] : stiffness[edge];
    /* No compression stiffness lets the constraint collapse freely, like a rope. */
    c.compression_compliance[i] = compress > 0.0f ? 1.0f / compress : -1.0f;
    c.damping[i] = std::clamp(damping[edge], 0.0f, 1.0f);
    c.break_type[i] = break_types[edge];
    c.break_threshold[i] = breaks[edge];
    c.plastic_threshold[i] = plastic_threshold[edge];
    c.plastic_rate[i] = plastic_rate[edge];
    c.plastic_hardening[i] = plastic_hardening[edge];
    c.is_glue[i] = types[edge] == int(vellum::ConstraintType::Glue);
    c.edge_index[i] = edge;
  }
  c.by_color = vellum::color_constraints(
      c.points, mesh.verts_num, c.color_offsets, c.color_indices);
  c.by_point = bke::mesh::build_vert_to_edge_map(
      c.points, mesh.verts_num, c.point_offsets, c.point_indices);
  return c;
}

/** Solve all constraints once with XPBD. */
static void solve_constraints(const Constraints &c,
                              const Span<float> inv_mass,
                              const float substep_time,
                              MutableSpan<float> lambdas,
                              MutableSpan<float3> positions)
{
  const float inv_time_sq = 1.0f / (substep_time * substep_time);
  const auto solve = [&](const int i) {
    if (c.broken[i]) {
      return;
    }
    const int a = c.points[i][0];
    const int b = c.points[i][1];
    const float w = inv_mass[a] + inv_mass[b];
    if (w == 0.0f) {
      return;
    }
    const float3 delta = positions[a] - positions[b];
    const float length = math::length(delta);
    if (length < 1.0e-9f) {
      return;
    }
    const float constraint = length - c.rest[i];
    float compliance = c.compliance[i];
    if (constraint < 0.0f) {
      if (c.compression_compliance[i] < 0.0f) {
        return;
      }
      compliance = c.compression_compliance[i];
    }
    const float alpha = compliance * inv_time_sq;
    const float d_lambda = (-constraint - alpha * lambdas[i]) / (w + alpha);
    lambdas[i] += d_lambda;
    const float3 correction = delta * (d_lambda / length);
    positions[a] += correction * inv_mass[a];
    positions[b] -= correction * inv_mass[b];
  };
  for (const int color : c.by_color.index_range()) {
    const Span<int> constraints = c.by_color[color];
    if (color == 64) {
      for (const int i : constraints) {
        solve(i);
      }
      continue;
    }
    threading::parallel_for(constraints.index_range(), 2048, [&](const IndexRange range) {
      for (const int i : constraints.slice(range)) {
        solve(i);
      }
    });
  }
}

/** Remove the sliding motion along a contact normal, scaled by friction. */
static float3 apply_friction(const float3 &displacement, const float3 &normal, const float friction)
{
  const float3 tangential = displacement - normal * math::dot(displacement, normal);
  return -tangential * friction;
}

static void solve_ground(const Settings &settings,
                         const Span<float> friction,
                         const Span<float> radii,
                         const Span<float> inv_mass,
                         const Span<float3> previous,
                         MutableSpan<float3> positions)
{
  threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const float floor = settings.ground_height + radii[i];
      if (inv_mass[i] == 0.0f || positions[i].z >= floor) {
        continue;
      }
      positions[i].z = floor;
      positions[i] += apply_friction(
          positions[i] - previous[i], float3(0.0f, 0.0f, 1.0f), friction[i]);
    }
  });
}

static void solve_collider(const Mesh &collider,
                           const Span<float3> collider_motion,
                           const float max_motion,
                           const bool closed,
                           const Span<float> friction,
                           const Span<float> radii,
                           const Span<float> inv_mass,
                           const Span<float3> previous,
                           MutableSpan<float3> positions)
{
  /* How far the collider surface moved during this substep at a point of a triangle. */
  const auto surface_motion = [&](const int tri_index, const float3 &bary) {
    if (collider_motion.is_empty()) {
      return float3(0.0f);
    }
    const int3 &tri = collider.corner_tris()[tri_index];
    const Span<int> verts = collider.corner_verts();
    return collider_motion[verts[tri[0]]] * bary[0] + collider_motion[verts[tri[1]]] * bary[1] +
           collider_motion[verts[tri[2]]] * bary[2];
  };
  const bke::bvh::Tree &tree = collider.bvh_tris();
  const Span<float3> collider_positions = collider.vert_positions();
  const Span<int> corner_verts = collider.corner_verts();
  const Span<int3> tris = collider.corner_tris();
  const auto face_normal = [&](const int tri_index) {
    const int3 &tri = tris[tri_index];
    const float3 &p0 = collider_positions[corner_verts[tri[0]]];
    const float3 &p1 = collider_positions[corner_verts[tri[1]]];
    const float3 &p2 = collider_positions[corner_verts[tri[2]]];
    return math::normalize(math::cross(p1 - p0, p2 - p0));
  };
  threading::parallel_for(positions.index_range(), 512, [&](const IndexRange range) {
    for (const int i : range) {
      if (inv_mass[i] == 0.0f) {
        continue;
      }
      const float r = radii[i];
      /* Search far enough to find a surface that swept past the point during this substep. */
      const float reach = r + max_motion + math::length(positions[i] - previous[i]);
      const std::optional<bke::bvh::ClosestPointResult> nearest = tree.closest_point(positions[i],
                                                                                     reach);
      if (!nearest) {
        continue;
      }
      const float3 motion = surface_motion(int(nearest->index), nearest->bary_coord);
      /* Where the point was before this substep, seen from the moving surface. Comparing with
       * the old position directly gave the wrong side once the surface moved past the point,
       * which pulled points into the collider and kept them there. */
      const float3 previous_relative = previous[i] + motion;
      float3 normal = face_normal(int(nearest->index));
      /* A closed collider has an inside: its faces point out, so a point inside is always pushed
       * out, even if it got in earlier. An open one keeps points on the side they came from. */
      if (!closed && math::dot(previous_relative - nearest->position, normal) < 0.0f) {
        normal = -normal;
      }
      float3 target = positions[i];
      bool hit_surface = false;
      /* A point that crossed the surface relative to its motion is put back where it crossed. */
      const float3 relative_motion = positions[i] - previous_relative;
      const float relative_length = math::length(relative_motion);
      if (relative_length > r) {
        const bke::bvh::Ray ray(
            previous_relative, relative_motion / relative_length, relative_length + r);
        if (const std::optional<bke::bvh::RayHit> hit = tree.ray_intersect(ray)) {
          float3 hit_normal = face_normal(hit->index);
          if (math::dot(hit_normal, relative_motion) > 0.0f) {
            hit_normal = -hit_normal;
          }
          if (!closed || math::dot(hit_normal, face_normal(hit->index)) > 0.0f) {
            target = hit->position(ray) + hit_normal * r;
            normal = hit_normal;
            hit_surface = true;
          }
        }
      }
      if (!hit_surface) {
        const float depth = r - math::dot(positions[i] - nearest->position, normal);
        if (depth <= 0.0f) {
          continue;
        }
        target = positions[i] + normal * depth;
      }
      positions[i] = target;
      const float3 slide = positions[i] - previous[i] - motion;
      positions[i] += apply_friction(slide, normal, friction[i]);
    }
  });
}

/** True when every edge of the mesh has two faces, so it has an inside. */
static bool mesh_is_closed(const Mesh &mesh)
{
  Array<int> counts(mesh.edges_num, 0);
  for (const int edge : mesh.corner_edges()) {
    counts[edge]++;
  }
  for (const int count : counts) {
    if (count != 2) {
      return false;
    }
  }
  return mesh.edges_num > 0;
}

struct Contacts {
  Array<int> offsets;
  Array<int> others;
};

static Contacts find_contacts(const Span<float3> positions,
                              const Span<float> radii,
                              const float max_radius,
                              const float margin,
                              const Constraints &constraints,
                              const Span<int> pieces,
                              const Set<int2> &glued_pieces,
                              const Span<bool> shaped,
                              const Span<int> shape_key)
{
  const int points_num = positions.size();
  const PointHash hash(positions, 2.0f * max_radius + margin);
  const auto foreach_contact = [&](const int i, const auto &fn) {
    hash.foreach_in_radius(
        positions[i], radii[i] + max_radius + margin, [&](const int j, const float distance_sq) {
          const float reach = radii[i] + radii[j] + margin;
          if (j != i && distance_sq < reach * reach && !constraints.connected(i, j) &&
              (glued_pieces.is_empty() ||
               !glued_pieces.contains(vellum::ordered(int2(pieces[i], pieces[j])))) &&
              /* Points of one shape-matched piece keep their shape, they do not collide with
               * each other, or the two fight and the piece explodes. */
              !(shaped[i] && shaped[j] && shape_key[i] == shape_key[j]))
          {
            fn(j);
          }
        });
  };
  Contacts contacts;
  contacts.offsets.reinitialize(points_num + 1);
  threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      int count = 0;
      foreach_contact(i, [&](const int /*j*/) { count++; });
      contacts.offsets[i] = count;
    }
  });
  const OffsetIndices<int> offsets = offset_indices::accumulate_counts_to_offsets(
      contacts.offsets);
  contacts.others.reinitialize(offsets.total_size());
  threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      int *dst = contacts.others.data() + offsets[i].start();
      foreach_contact(i, [&](const int j) { *dst++ = j; });
    }
  });
  return contacts;
}

static void solve_self_collisions(const Contacts &contacts,
                                  const Span<float> friction,
                                  const Span<float> radii,
                                  const Span<float> inv_mass,
                                  const Span<float> attraction,
                                  const Span<float> attraction_range,
                                  const float3 &up,
                                  const Span<bool> resting,
                                  const bool stacking,
                                  const Span<float3> previous,
                                  MutableSpan<float3> positions,
                                  MutableSpan<float3> buffer)
{
  const OffsetIndices<int> offsets(contacts.offsets);
  /* Friction adds up over the contacts, so a grain held by many neighbors grips more, like real
   * sand, but never removes more than the grain's own motion. That limit is found first and each
   * pair uses the smaller of its two, so both grains of a pair lose the same sliding and friction
   * never pushes a clump as a whole. Limited per grain, it did, and buzzing wet clumps hung in
   * the air. */
  Array<float> friction_scale(positions.size());
  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      float3 sum(0.0f);
      for (const int j : contacts.others.as_span().slice(offsets[i])) {
        const float3 delta = positions[i] - positions[j];
        const float rest = radii[i] + radii[j];
        const float distance_sq = math::length_squared(delta);
        if (distance_sq >= rest * rest || distance_sq < 1.0e-18f) {
          continue;
        }
        const float3 normal = delta / std::sqrt(distance_sq);
        const float3 slide = (positions[i] - previous[i]) - (positions[j] - previous[j]);
        sum += apply_friction(slide, normal, 0.5f * (friction[i] + friction[j]));
      }
      const float limit = math::length(positions[i] - previous[i]);
      const float amount = math::length(sum);
      friction_scale[i] = amount > limit && amount > 0.0f ? limit / amount : 1.0f;
    }
  });
  threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      buffer[i] = positions[i];
      if (inv_mass[i] == 0.0f) {
        continue;
      }
      float3 correction(0.0f);
      float3 friction_correction(0.0f);
      int count = 0;
      for (const int j : contacts.others.as_span().slice(offsets[i])) {
        const float3 delta = positions[i] - positions[j];
        const float rest = radii[i] + radii[j];
        const float distance_sq = math::length_squared(delta);
        if (distance_sq >= rest * rest) {
          /* Only touching grains rub. Wet grains held just apart by attraction got friction
           * too once, but with no force pressing them together that stuck scattered grains to
           * the side of the pile, hanging in the air. */
          continue;
        }
        const float distance = std::sqrt(distance_sq);
        const float3 normal = distance > 1.0e-9f ? delta / distance :
                                                   float3(i < j ? -1.0f : 1.0f, 0.0f, 0.0f);
        /* When stacking, the lower of two grains counts as heavier, so the upper one gives way
         * and a pile carries its weight down to the ground. */
        /* When stacking, the lower of two grains counts as heavier if it rests on something,
         * so the upper one gives way and a pile carries its weight down to the ground. Not in
         * the air: pushing only the upper grains of a falling clump up lifted the clump and it
         * hung in the air. */
        float height = 0.0f;
        if (stacking) {
          height = std::clamp(2.0f * math::dot(positions[i] - positions[j], up) / rest,
                              -20.0f,
                              20.0f);
          if (!(height > 0.0f ? resting[j] : resting[i])) {
            height = 0.0f;
          }
        }
        const float share = inv_mass[j] == 0.0f ?
                                1.0f :
                                1.0f / (1.0f + inv_mass[j] / inv_mass[i] * std::exp(-height));
        if (distance < rest) {
          correction += normal * ((rest - distance) * share);
          count++;
        }
        const float3 slide = (positions[i] - previous[i]) - (positions[j] - previous[j]);
        /* In the air both grains of a pair use the smaller limit, so friction never pushes a
         * flying clump as a whole; next to a resting grain, whose own motion is nothing, that
         * would remove all friction from the pile. */
        const bool anchored = resting.is_empty() || resting[i] || resting[j];
        const float pair_scale = anchored ? friction_scale[i] :
                                            std::min(friction_scale[i], friction_scale[j]);
        friction_correction += apply_friction(slide, normal, 0.5f * (friction[i] + friction[j])) *
                               (2.0f * share * pair_scale);
      }
      if (count > 0) {
        buffer[i] += correction / float(count);
        buffer[i] += friction_correction;
      }
    }
  });
  positions.copy_from(buffer);
}

/** Pressure keeps the volume of a closed piece, shape matching keeps its shape. */
struct Pieces {
  struct Pressure {
    Vector<int3> tris;
    float target_volume;
    float compliance;
  };
  struct Shape {
    Vector<int> points;
    float stiffness;
    float3 rest_center;
  };
  Vector<Pressure> pressures;
  Vector<Shape> shapes;
  Array<float3> rest_positions;
};

static float point_mass(const Span<float> inv_mass, const int i)
{
  /* Pinned points count as very heavy, so the shape follows them. */
  return inv_mass[i] > 0.0f ? 1.0f / inv_mass[i] : 1.0e6f;
}

static Pieces gather_pieces(const Mesh &mesh, const Span<float> inv_mass)
{
  Pieces result;
  const bke::AttributeAccessor attributes = mesh.attributes();
  if (!attributes.contains(vellum::pressure_name) && !attributes.contains(vellum::shape_name)) {
    return result;
  }
  /* Pieces are found from the current connectivity, so joined objects are separate pieces. */
  Array<int> pieces(mesh.verts_num);
  const int pieces_num = vellum::find_pieces(mesh, pieces);
  const VArraySpan<float> pressure = *attributes.lookup_or_default<float>(
      vellum::pressure_name, AttrDomain::Point, 0.0f);
  const VArraySpan<float> pressure_scale = *attributes.lookup_or_default<float>(
      vellum::pressure_scale_name, AttrDomain::Point, 1.0f);
  const VArraySpan<float> rest_volume = *attributes.lookup_or_default<float>(
      vellum::rest_volume_name, AttrDomain::Point, 0.0f);
  const VArraySpan<float> shape = *attributes.lookup_or_default<float>(
      vellum::shape_name, AttrDomain::Point, 0.0f);

  /* Pressure: pieces whose points have a pressure stiffness. */
  Array<int> pressure_of_piece(pieces_num, -1);
  for (const int i : pieces.index_range()) {
    if (pressure[i] > 0.0f && pressure_of_piece[pieces[i]] == -1) {
      pressure_of_piece[pieces[i]] = result.pressures.size();
      result.pressures.append_as();
      Pieces::Pressure &p = result.pressures.last();
      p.target_volume = rest_volume[i] * pressure_scale[i];
      p.compliance = 1.0f / pressure[i];
    }
  }
  if (!result.pressures.is_empty()) {
    const Span<int> corner_verts = mesh.corner_verts();
    for (const int3 &tri : mesh.corner_tris()) {
      const int3 verts(corner_verts[tri[0]], corner_verts[tri[1]], corner_verts[tri[2]]);
      const int index = pressure_of_piece[pieces[verts[0]]];
      if (index != -1) {
        result.pressures[index].tris.append(verts);
      }
    }
  }

  /* Shape matching: pieces whose points have a shape stiffness. */
  if (attributes.contains(vellum::rest_position_name)) {
    const VArraySpan<float3> rest = *attributes.lookup<float3>(vellum::rest_position_name,
                                                               AttrDomain::Point);
    result.rest_positions = Array<float3>(Span<float3>(rest));
    const Array<int> keys = vellum::shape_keys(mesh, pieces, pieces_num);
    Map<int, int> shape_of_key;
    for (const int i : pieces.index_range()) {
      if (shape[i] <= 0.0f) {
        continue;
      }
      const int index = shape_of_key.lookup_or_add_cb(keys[i], [&]() {
        result.shapes.append_as();
        result.shapes.last().stiffness = shape[i];
        return int(result.shapes.size() - 1);
      });
      result.shapes[index].points.append(i);
    }
    for (Pieces::Shape &s : result.shapes) {
      float3 center(0.0f);
      float weight = 0.0f;
      for (const int i : s.points) {
        const float m = point_mass(inv_mass, i);
        center += result.rest_positions[i] * m;
        weight += m;
      }
      s.rest_center = center / weight;
    }
  }
  return result;
}

/** Tetrahedra of tetrahedral soft bodies, colored so tetrahedra of one color share no point. */
struct Tets {
  Array<int4> verts;
  Array<float3x3> inv_rest;
  Array<float> rest_volume;
  Array<float> shear;
  Array<float> bulk;
  /* Rotation of each tetrahedron from the last solve, to start the next one from. */
  mutable Array<math::Quaternion> rotation;
  Vector<Vector<int>> colors;
  /* Tetrahedra that did not fit in 64 colors, solved one by one. */
  Vector<int> uncolored;
};

static Tets gather_tets(const Mesh &mesh)
{
  Tets result;
  const bke::AttributeAccessor attributes = mesh.attributes();
  if (!attributes.contains(vellum::tet_name)) {
    return result;
  }
  const VArraySpan<bool> is_tet = *attributes.lookup<bool>(vellum::tet_name, AttrDomain::Face);
  const VArraySpan<float> rest = *attributes.lookup_or_default<float>(
      vellum::tet_rest_volume_name, AttrDomain::Face, 0.0f);
  const VArraySpan<float> shear = *attributes.lookup_or_default<float>(
      vellum::tet_shear_name, AttrDomain::Face, 0.0f);
  const VArraySpan<float> bulk = *attributes.lookup_or_default<float>(
      vellum::tet_bulk_name, AttrDomain::Face, 0.0f);
  std::array<VArraySpan<float3>, 3> inv_rest;
  for (const int k : IndexRange(3)) {
    inv_rest[k] = *attributes.lookup_or_default<float3>(
        vellum::tet_inv_rest_names[k], AttrDomain::Face, float3(0.0f));
  }
  const OffsetIndices<int> faces = mesh.faces();
  const Span<int> corner_verts = mesh.corner_verts();
  Vector<int> tet_faces;
  for (const int f : faces.index_range()) {
    if (is_tet[f] && faces[f].size() == 4 && rest[f] != 0.0f && (shear[f] > 0.0f || bulk[f] > 0.0f))
    {
      tet_faces.append(f);
    }
  }
  const int num = tet_faces.size();
  result.verts.reinitialize(num);
  result.inv_rest.reinitialize(num);
  result.rest_volume.reinitialize(num);
  result.shear.reinitialize(num);
  result.bulk.reinitialize(num);
  result.rotation = Array<math::Quaternion>(num, math::Quaternion::identity());
  for (const int t : IndexRange(num)) {
    const int f = tet_faces[t];
    const Span<int> v = corner_verts.slice(faces[f]);
    result.verts[t] = int4(v[0], v[1], v[2], v[3]);
    result.inv_rest[t] = float3x3(inv_rest[0][f], inv_rest[1][f], inv_rest[2][f]);
    result.rest_volume[t] = std::abs(rest[f]);
    result.shear[t] = shear[f];
    result.bulk[t] = bulk[f];
  }
  /* Greedy coloring with a bit per color on every point. */
  Array<uint64_t> used(mesh.verts_num, 0);
  for (const int t : IndexRange(num)) {
    const int4 &v = result.verts[t];
    const uint64_t taken = used[v[0]] | used[v[1]] | used[v[2]] | used[v[3]];
    if (taken == ~uint64_t(0)) {
      result.uncolored.append(t);
      continue;
    }
    int color = 0;
    while (taken & (uint64_t(1) << color)) {
      color++;
    }
    if (color >= result.colors.size()) {
      result.colors.resize(color + 1);
    }
    result.colors[color].append(t);
    for (const int k : IndexRange(4)) {
      used[v[k]] |= uint64_t(1) << color;
    }
  }
  return result;
}

/**
 * Elasticity of every tetrahedron with XPBD: a corotated constraint against changes of shape,
 * the distance of the deformation gradient F from its nearest rotation, and the hydrostatic
 * constraint of Macklin and Mueller 2021, det(F) - 1, against changes of volume. The determinant
 * passes smoothly through zero, so inverted tetrahedra turn back without a jump.
 */
static void solve_tets(const Tets &tets,
                       const Span<float> inv_mass,
                       const float substep_time,
                       MutableSpan<float2> lambdas,
                       MutableSpan<float3> positions)
{
  const float inv_time_sq = 1.0f / (substep_time * substep_time);
  /* One XPBD step of a constraint with the gradient `P` with respect to F. */
  const auto project = [&](const int4 &v,
                           const float3x3 &inv_rest,
                           const float3x3 &P,
                           const float constraint,
                           const float alpha,
                           float &lambda) {
    const float3x3 G = P * math::transpose(inv_rest);
    const float3 g1 = G[0], g2 = G[1], g3 = G[2];
    const float3 g0 = -(g1 + g2 + g3);
    const float denominator = inv_mass[v[0]] * math::length_squared(g0) +
                              inv_mass[v[1]] * math::length_squared(g1) +
                              inv_mass[v[2]] * math::length_squared(g2) +
                              inv_mass[v[3]] * math::length_squared(g3);
    if (denominator + alpha < 1.0e-20f) {
      return;
    }
    const float d_lambda = (-constraint - alpha * lambda) / (denominator + alpha);
    lambda += d_lambda;
    positions[v[0]] += g0 * (inv_mass[v[0]] * d_lambda);
    positions[v[1]] += g1 * (inv_mass[v[1]] * d_lambda);
    positions[v[2]] += g2 * (inv_mass[v[2]] * d_lambda);
    positions[v[3]] += g3 * (inv_mass[v[3]] * d_lambda);
  };
  const auto deformation = [&](const int4 &v, const float3x3 &inv_rest) {
    const float3 p0 = positions[v[0]];
    const float3x3 current(positions[v[1]] - p0, positions[v[2]] - p0, positions[v[3]] - p0);
    return current * inv_rest;
  };
  const auto solve = [&](const int t) {
    const int4 &v = tets.verts[t];
    const float3x3 &inv_rest = tets.inv_rest[t];
    const float volume = tets.rest_volume[t];
    const float mu = tets.shear[t];
    const float lambda_bulk = tets.bulk[t];
    if (mu > 0.0f) {
      /* Corotated shape term: the distance of F from its nearest rotation, which pulls back
       * from any distortion in proportion to it. The rotation is found iteratively (Mueller et
       * al. 2016), starting from the one of the last solve. */
      const float3x3 F = deformation(v, inv_rest);
      math::Quaternion &q = tets.rotation[t];
      for ([[maybe_unused]] const int iteration : IndexRange(4)) {
        const float3x3 r = math::from_rotation<float3x3>(q);
        const float3 numerator = math::cross(r[0], F[0]) + math::cross(r[1], F[1]) +
                                 math::cross(r[2], F[2]);
        const float denominator = std::abs(math::dot(r[0], F[0]) + math::dot(r[1], F[1]) +
                                           math::dot(r[2], F[2])) +
                                  1.0e-9f;
        const float3 omega = numerator / denominator;
        const float angle = math::length(omega);
        if (angle < 1.0e-7f) {
          break;
        }
        q = math::normalize(math::to_quaternion(math::AxisAngle(omega / angle, angle)) * q);
      }
      const float3x3 D = F - math::from_rotation<float3x3>(q);
      const float distance = std::sqrt(math::length_squared(D[0]) + math::length_squared(D[1]) +
                                       math::length_squared(D[2]));
      if (distance > 1.0e-9f) {
        project(v,
                inv_rest,
                D * (1.0f / distance),
                distance,
                inv_time_sq / (mu * volume),
                lambdas[t].x);
      }
    }
    if (lambda_bulk > 0.0f) {
      const float3x3 F = deformation(v, inv_rest);
      float3x3 cofactor;
      cofactor[0] = math::cross(F[1], F[2]);
      cofactor[1] = math::cross(F[2], F[0]);
      cofactor[2] = math::cross(F[0], F[1]);
      project(v,
              inv_rest,
              cofactor,
              math::determinant(F) - 1.0f,
              inv_time_sq / (lambda_bulk * volume),
              lambdas[t].y);
    }
  };
  for (const Vector<int> &color : tets.colors) {
    threading::parallel_for(color.index_range(), 1024, [&](const IndexRange range) {
      for (const int k : range) {
        solve(color[k]);
      }
    });
  }
  for (const int t : tets.uncolored) {
    solve(t);
  }
}

/** XPBD volume constraint for every closed piece. */
static void solve_pressure(const Pieces &pieces,
                           const Span<float> inv_mass,
                           const float substep_time,
                           MutableSpan<float> lambdas,
                           MutableSpan<float3> positions)
{
  const float inv_time_sq = 1.0f / (substep_time * substep_time);
  threading::parallel_for(pieces.pressures.index_range(), 1, [&](const IndexRange range) {
    Map<int, float3> gradients;
    for (const int index : range) {
      const Pieces::Pressure &p = pieces.pressures[index];
      float volume = 0.0f;
      gradients.clear();
      for (const int3 &t : p.tris) {
        const float3 a = positions[t[0]];
        const float3 b = positions[t[1]];
        const float3 c = positions[t[2]];
        volume += math::dot(a, math::cross(b, c)) / 6.0f;
        gradients.lookup_or_add(t[0], float3(0.0f)) += math::cross(b, c) / 6.0f;
        gradients.lookup_or_add(t[1], float3(0.0f)) += math::cross(c, a) / 6.0f;
        gradients.lookup_or_add(t[2], float3(0.0f)) += math::cross(a, b) / 6.0f;
      }
      float denominator = 0.0f;
      for (const auto item : gradients.items()) {
        denominator += inv_mass[item.key] * math::length_squared(item.value);
      }
      const float alpha = p.compliance * inv_time_sq;
      if (denominator + alpha < 1.0e-12f) {
        continue;
      }
      const float constraint = volume - p.target_volume;
      const float d_lambda = (-constraint - alpha * lambdas[index]) / (denominator + alpha);
      lambdas[index] += d_lambda;
      for (const auto item : gradients.items()) {
        positions[item.key] += item.value * (inv_mass[item.key] * d_lambda);
      }
    }
  });
}

/** Rotation that best maps the rest shape to the current one, found iteratively. */
static float3x3 extract_rotation(const float3x3 &a)
{
  math::Quaternion q = math::Quaternion::identity();
  for ([[maybe_unused]] const int iteration : IndexRange(20)) {
    const float3x3 r = math::from_rotation<float3x3>(q);
    const float3 numerator = math::cross(r[0], a[0]) + math::cross(r[1], a[1]) +
                             math::cross(r[2], a[2]);
    const float denominator = std::abs(math::dot(r[0], a[0]) + math::dot(r[1], a[1]) +
                                       math::dot(r[2], a[2])) +
                              1.0e-9f;
    const float3 omega = numerator / denominator;
    const float angle = math::length(omega);
    if (angle < 1.0e-9f) {
      break;
    }
    q = math::normalize(math::to_quaternion(math::AxisAngle(omega / angle, angle)) * q);
  }
  return math::from_rotation<float3x3>(q);
}

/** Move the points of each piece towards its rest shape, rotated and moved with the piece. */
static void solve_shapes(const Pieces &pieces,
                         const Span<float> inv_mass,
                         MutableSpan<float3> positions)
{
  threading::parallel_for(pieces.shapes.index_range(), 1, [&](const IndexRange range) {
    for (const int index : range) {
      const Pieces::Shape &s = pieces.shapes[index];
      float3 center(0.0f);
      float weight = 0.0f;
      for (const int i : s.points) {
        const float m = point_mass(inv_mass, i);
        center += positions[i] * m;
        weight += m;
      }
      center /= weight;
      float3x3 a = float3x3::zero();
      for (const int i : s.points) {
        const float m = point_mass(inv_mass, i);
        const float3 p = positions[i] - center;
        const float3 q = pieces.rest_positions[i] - s.rest_center;
        for (const int col : IndexRange(3)) {
          a[col] += p * (q[col] * m);
        }
      }
      const float3x3 rotation = extract_rotation(a);
      for (const int i : s.points) {
        if (inv_mass[i] == 0.0f) {
          continue;
        }
        const float3 goal = center + rotation * (pieces.rest_positions[i] - s.rest_center);
        positions[i] += (goal - positions[i]) * s.stiffness;
      }
    }
  });
}

/**
 * After a substep: damping along constraints, the stress they carry, breaking and plasticity, as
 * in Houdini's Vellum. Breaking every substep, rather than once per step, stops broken glue from
 * still pulling during the rest of the step.
 */
static void update_constraints(Constraints &c,
                               const Span<float> inv_mass,
                               const Span<float> lambdas,
                               const float h,
                               const Span<float3> positions,
                               MutableSpan<float3> velocities)
{
  const float inv_h_sq = 1.0f / (h * h);
  bool any_damping = false;
  for (const float d : c.damping) {
    any_damping |= d > 0.0f;
  }
  if (any_damping) {
    for (const int color : c.by_color.index_range()) {
      const Span<int> constraints = c.by_color[color];
      const auto damp = [&](const int i) {
        if (c.broken[i] || c.damping[i] <= 0.0f) {
          return;
        }
        const int a = c.points[i][0];
        const int b = c.points[i][1];
        const float w = inv_mass[a] + inv_mass[b];
        const float3 delta = positions[a] - positions[b];
        const float length = math::length(delta);
        if (w == 0.0f || length < 1.0e-9f) {
          return;
        }
        const float3 n = delta / length;
        const float along = math::dot(velocities[a] - velocities[b], n) * c.damping[i];
        velocities[a] -= n * (along * inv_mass[a] / w);
        velocities[b] += n * (along * inv_mass[b] / w);
      };
      if (color == 64) {
        for (const int i : constraints) {
          damp(i);
        }
        continue;
      }
      threading::parallel_for(constraints.index_range(), 2048, [&](const IndexRange range) {
        for (const int i : constraints.slice(range)) {
          damp(i);
        }
      });
    }
  }
  threading::parallel_for(c.points.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      if (c.broken[i]) {
        continue;
      }
      const float length = math::distance(positions[c.points[i][0]], positions[c.points[i][1]]);
      /* XPBD: the multiplier over the squared substep time is the force. */
      c.stress[i] = std::abs(lambdas[i]) * inv_h_sq;
      const float threshold = c.break_threshold[i];
      if (threshold > 0.0f) {
        switch (c.break_type[i]) {
          case vellum::BREAK_STRETCH_RATIO:
            c.broken[i] = length > threshold * std::max(c.rest[i], 1.0e-6f);
            break;
          case vellum::BREAK_STRETCH_DISTANCE:
            c.broken[i] = std::abs(length - c.rest[i]) > threshold;
            break;
          case vellum::BREAK_STRETCH_STRESS:
            c.broken[i] = c.stress[i] > threshold;
            break;
          default:
            break;
        }
      }
      if (c.plastic_threshold[i] > 0.0f && c.rest[i] > 1.0e-9f) {
        const float strain = (length - c.rest[i]) / c.rest[i];
        if (std::abs(strain) > c.plastic_threshold[i]) {
          /* Flow towards the length that is just within the threshold. */
          const float target = c.rest[i] *
                               (1.0f + strain - std::copysign(c.plastic_threshold[i], strain));
          const float flow = (target - c.rest[i]) * std::min(c.plastic_rate[i] * h, 1.0f);
          c.rest[i] += flow;
          if (c.plastic_hardening[i] > 0.0f) {
            const float harden = 1.0f + c.plastic_hardening[i] * std::abs(flow) / c.rest[i];
            c.stiffness[i] *= harden;
            c.compliance[i] /= harden;
            if (c.compression_compliance[i] > 0.0f) {
              c.compression_compliance[i] /= harden;
            }
          }
        }
      }
    }
  });
}

static void solve_mesh(Mesh &mesh,
                       const Mesh *collider,
                       const Span<float3> previous_collider_positions,
                       const std::optional<Span<float3>> pin_target,
                       const Settings &settings,
                       rbd::BodySet *rigid = nullptr)
{
  const int points_num = mesh.verts_num;
  if (points_num == 0) {
    return;
  }
  Constraints constraints = gather_constraints(mesh);

  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const VArraySpan<bool> pins = *attributes.lookup_or_default<bool>(
      vellum::pin_name, AttrDomain::Point, false);
  const VArraySpan<float> radii = *attributes.lookup_or_default<float>(
      vellum::radius_name, AttrDomain::Point, 0.01f);
  const VArraySpan<float> masses = *attributes.lookup_or_default<float>(
      vellum::mass_name, AttrDomain::Point, 1.0f);
  const VArraySpan<int> stopped = *attributes.lookup_or_default<int>(
      vellum::stopped_name, AttrDomain::Point, 0);
  const VArraySpan<float> attraction = *attributes.lookup_or_default<float>(
      vellum::attraction_name, AttrDomain::Point, 0.0f);
  const VArraySpan<float> attraction_range = *attributes.lookup_or_default<float>(
      vellum::attraction_range_name, AttrDomain::Point, 0.0f);
  /* Self collision radius, smaller for points that started overlapping. */
  const VArraySpan<float> overlap = *attributes.lookup_or_default<float>(
      vellum::overlap_name, AttrDomain::Point, 0.0f);
  const bool any_overlap = attributes.contains(vellum::overlap_name);
  Array<float> self_radii(points_num);
  for (const int i : IndexRange(points_num)) {
    self_radii[i] = radii[i] * (1.0f - std::clamp(overlap[i], 0.0f, 1.0f));
  }
  float max_range = 0.0f;
  bool any_attraction = false;
  for (const int i : attraction.index_range()) {
    if (attraction[i] > 0.0f) {
      any_attraction = true;
      max_range = std::max(max_range, attraction_range[i]);
    }
  }
  const VArraySpan<float> friction_scale = *attributes.lookup_or_default<float>(
      vellum::friction_name, AttrDomain::Point, 1.0f);
  Array<float> friction(points_num);
  for (const int i : IndexRange(points_num)) {
    friction[i] = std::clamp(settings.friction * friction_scale[i], 0.0f, 1.0f);
  }
  bke::SpanAttributeWriter<float3> velocities = attributes.lookup_or_add_for_write_span<float3>(
      vellum::velocity_name, AttrDomain::Point);
  if (!velocities) {
    return;
  }

  Array<float> inv_mass(points_num);
  float max_radius = 0.0f;
  float max_speed = 0.0f;
  for (const int i : IndexRange(points_num)) {
    /* As in Houdini, a mass of zero and the stopped attribute keep a point still. The mass is
     * read every step, so giving points a mass again releases them, for example to melt. */
    inv_mass[i] = (pins[i] || stopped[i] != 0 || !(masses[i] > 0.0f)) ? 0.0f : 1.0f / masses[i];
    max_radius = std::max(max_radius, radii[i]);
    max_speed = std::max(max_speed, math::length(velocities.span[i]));
  }

  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  const Array<float3> start_positions(positions.as_span());
  /* Points with constraints, which can hold rigid bodies up. */
  Array<bool> supported(points_num, false);
  for (const int2 &c : constraints.points) {
    supported[c[0]] = true;
    supported[c[1]] = true;
  }
  const float h = settings.delta_time / float(settings.substeps);

  /* Contacts are found once per step, with a margin for how far the points can move. */
  Contacts contacts;
  const bool self_collide = settings.self_collisions && max_radius > 0.0f;
  /* Pieces held together by glue do not collide with each other, or the glue and the
   * collisions fight and jitter. Once the glue breaks they collide again (next step). */
  Set<int2> glued_pieces;
  Array<int> piece_ids;
  Array<bool> shaped;
  Array<int> shape_key;
  float margin = 0.0f;
  if (self_collide) {
    /* Capped at a few radii: fast cloth would otherwise find every point near every other
     * (millions of contacts). Points that move further trigger a rebuild in the step loop. */
    margin = max_radius * (1.0f + 2.0f * max_range) +
             std::min((max_speed + math::length(settings.gravity) * settings.delta_time) *
                          settings.delta_time,
                      4.0f * max_radius);
    piece_ids.reinitialize(points_num);
    vellum::find_pieces(mesh, piece_ids);
    const VArraySpan<float> shape_stiffness = *attributes.lookup_or_default<float>(
        vellum::shape_name, AttrDomain::Point, 0.0f);
    shaped.reinitialize(points_num);
    for (const int i : IndexRange(points_num)) {
      shaped[i] = shape_stiffness[i] > 0.0f;
    }
    shape_key = vellum::shape_keys(mesh, piece_ids, piece_ids.is_empty() ? 0 : points_num);
    for (const int i : constraints.points.index_range()) {
      if (constraints.is_glue[i]) {
        const int2 c = constraints.points[i];
        glued_pieces.add(vellum::ordered(int2(piece_ids[c[0]], piece_ids[c[1]])));
      }
    }
  }
  /* Points resting on something: the ground, a collider, a still point, or resting points below
   * them. Found from the bottom up when the contacts are found. */
  Array<bool> resting(self_collide ? points_num : 0, false);
  const auto find_resting = [&]() {
    const OffsetIndices<int> offsets(contacts.offsets);
    const float3 up_dir = math::length(settings.gravity) > 0.0f ?
                              -math::normalize(settings.gravity) :
                              float3(0.0f, 0.0f, 1.0f);
    const bke::bvh::Tree *collider_tree = collider ? &collider->bvh_tris() : nullptr;
    threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        /* Generous, so a pile that hops a little still counts as resting. */
        const float reach = radii[i] * 4.0f;
        resting[i] = inv_mass[i] == 0.0f ||
                     (settings.ground && positions[i].z < settings.ground_height + reach) ||
                     (collider_tree && collider_tree->closest_point(positions[i], reach));
      }
    });
    /* Spread up through the pile, breadth first from the resting points: a point resting on
     * another resting point below it rests too. Contacts are symmetric, so the points above j
     * are among j's contacts. One pass, linear in the number of contacts. */
    Vector<int> queue;
    for (const int i : IndexRange(points_num)) {
      if (resting[i]) {
        queue.append(i);
      }
    }
    for (int64_t next = 0; next < queue.size(); next++) {
      const int j = queue[next];
      for (const int i : contacts.others.as_span().slice(offsets[j])) {
        if (resting[i]) {
          continue;
        }
        const float rest = self_radii[i] + self_radii[j];
        const float3 delta = positions[i] - positions[j];
        if (math::dot(delta, up_dir) > 0.0f &&
            math::length_squared(delta) < math::square(rest * 1.3f))
        {
          resting[i] = true;
          queue.append(i);
        }
      }
    }
  };
  const auto build_contacts = [&]() {
    contacts = find_contacts(positions,
                             self_radii,
                             max_radius,
                             margin,
                             constraints,
                             piece_ids,
                             glued_pieces,
                             shaped,
                             shape_key);
  };
  if (self_collide) {
    build_contacts();
    find_resting();
  }

  Array<float3> previous(points_num);
  Array<float3> buffer(points_num);
  Array<float> lambdas(constraints.points.size());
  const Pieces pieces = gather_pieces(mesh, inv_mass);
  Array<float> pressure_lambdas(pieces.pressures.size());
  const Tets tets = gather_tets(mesh);
  Array<float2> tet_lambdas(tets.verts.size());
  const float damping = std::pow(1.0f - settings.damping, h);

  /* An animated collider gets a mesh at its position for each substep. */
  Mesh *moving = nullptr;
  Array<float3> collider_motion;
  if (collider && previous_collider_positions.size() == collider->verts_num) {
    moving = BKE_mesh_copy_for_eval(*collider);
    /* Where the collider was at the start of the step. */
    moving->vert_positions_for_write().copy_from(previous_collider_positions);
    moving->tag_positions_changed();
    collider_motion.reinitialize(collider->verts_num);
    for (const int i : collider_motion.index_range()) {
      collider_motion[i] = (collider->vert_positions()[i] - previous_collider_positions[i]) /
                           float(settings.substeps);
    }
  }
  float max_motion = 0.0f;
  for (const float3 &motion : collider_motion) {
    max_motion = std::max(max_motion, math::length(motion));
  }
  const bool collider_closed = collider && mesh_is_closed(*collider);
  const float gravity_length = math::length(settings.gravity);
  /* Grains under a rigid body take this part of each push, the body the rest. */
  const float grain_support = 1.0f;
  const float3 up = gravity_length > 0.0f ? -settings.gravity / gravity_length : float3(0.0f);
  const auto collide = [&]() {
    if (moving) {
      solve_collider(*moving,
                     collider_motion,
                     max_motion,
                     collider_closed,
                     friction,
                     radii,
                     inv_mass,
                     previous,
                     positions);
    }
    else if (collider) {
      solve_collider(
          *collider, {}, 0.0f, collider_closed, friction, radii, inv_mass, previous, positions);
    }
  };
  /* How fast colliders and rigid bodies can push points. */
  float drive_speed = max_motion / h;
  if (rigid) {
    for (const int body : IndexRange(rigid->size())) {
      drive_speed = std::max(drive_speed,
                             math::length(rigid->velocity[body]) +
                                 math::length(rigid->angular_velocity[body]) *
                                     rigid->bounding_radius[body]);
    }
  }
  drive_speed *= 1.25f;
  /* Loose points get their speed limited after collisions, see below. Constraints and shape
   * matching can rightly speed points up, so those are left alone. */
  Array<bool> speed_limited(points_num);
  {
    const VArraySpan<float> shape_stiffness = *attributes.lookup_or_default<float>(
        vellum::shape_name, AttrDomain::Point, 0.0f);
    for (const int i : IndexRange(points_num)) {
      speed_limited[i] = self_collide && inv_mass[i] > 0.0f && !supported[i] &&
                         !(shape_stiffness[i] > 0.0f);
    }
  }
  /* Cloth is not moved when removing old overlap, it would stretch; it acts as fixed there.
   * Shape-matched pieces get their shape back after the collisions. */
  Array<float> stack_inv_mass(points_num);
  for (const int i : IndexRange(points_num)) {
    stack_inv_mass[i] = supported[i] ? 0.0f : inv_mass[i];
  }
  /* Points pushed further than the contact margin, by a fast collider for example, need new
   * contacts or they pass through each other. */
  Array<float3> contact_positions;
  if (self_collide) {
    contact_positions = Array<float3>(positions.as_span());
  }

  for (const int step : IndexRange(settings.substeps)) {
    if (self_collide && gravity_length > 0.0f) {
      previous.as_mutable_span().copy_from(positions);
      /* Pre-stabilization: overlap left from before is removed first, without adding speed,
       * the lower grains counting as heavier. Shared evenly, piles and castles slowly sank into
       * themselves; turned into speed, they rose. */
      solve_self_collisions(contacts,
                            friction,
                            self_radii,
                            stack_inv_mass,
                            attraction,
                            attraction_range,
                            up,
                            resting,
                            true,
                            previous,
                            positions,
                            buffer);
      if (settings.ground) {
        solve_ground(settings, friction, radii, stack_inv_mass, previous, positions);
      }
      /* Spreading a heap pushed against a collider must not push grains through it: an open
       * collider like a plane has no inside to push them back out of later. */
      const Mesh *still = moving ? moving : collider;
      if (still) {
        solve_collider(*still,
                       {},
                       0.0f,
                       collider_closed,
                       friction,
                       radii,
                       stack_inv_mass,
                       previous,
                       positions);
      }
    }
    previous.as_mutable_span().copy_from(positions);
    const float t = float(step + 1) / float(settings.substeps);
    if (self_collide && step > 0) {
      const float slack_sq = math::square(0.5f * (margin - 2.0f * max_radius * max_range));
      const bool moved_far = threading::parallel_reduce(
          IndexRange(points_num),
          4096,
          false,
          [&](const IndexRange range, bool far_moved) {
            for (const int i : range) {
              far_moved = far_moved ||
                          math::distance_squared(positions[i], contact_positions[i]) > slack_sq;
            }
            return far_moved;
          },
          [](const bool a, const bool b) { return a || b; });
      if (moved_far) {
        build_contacts();
        find_resting();
        contact_positions.as_mutable_span().copy_from(positions);
      }
    }
    threading::parallel_for(IndexRange(points_num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (inv_mass[i] == 0.0f) {
          if (pin_target) {
            positions[i] = math::interpolate(start_positions[i], (*pin_target)[i], t);
          }
          continue;
        }
        velocities.span[i] = (velocities.span[i] + settings.gravity * h) * damping;
      }
    });
    if (any_attraction && self_collide) {
      /* Attraction, like wet sand: a force between grains that pulls them back together when they
       * separate, up to the range. Attraction 1 holds about five times a grain's weight, so wet
       * piles stand steep and break off in clumps. */
      const OffsetIndices<int> offsets(contacts.offsets);
      const float strength = 5.0f * math::length(settings.gravity) * h;
      threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
        for (const int i : range) {
          if (inv_mass[i] == 0.0f || attraction[i] <= 0.0f) {
            buffer[i] = float3(0.0f);
            continue;
          }
          float3 dv(0.0f);
          float3 damp(0.0f);
          int damp_count = 0;
          for (const int j : contacts.others.as_span().slice(offsets[i])) {
            const float pull = std::min(attraction[i], attraction[j]);
            if (pull <= 0.0f) {
              continue;
            }
            const float3 delta = positions[j] - positions[i];
            const float distance = math::length(delta);
            const float rest = self_radii[i] + self_radii[j];
            const float reach = rest * (1.0f + 0.5f * (attraction_range[i] + attraction_range[j]));
            if (distance >= reach || distance < 1.0e-9f) {
              continue;
            }
            const float3 n = delta / distance;
            /* Like the water bridge between wet grains: nothing while they touch, rising as
             * they are pulled apart, gone once they are further than the range. Pulling at
             * contact squeezed grains into each other. */
            if (distance <= rest) {
              continue;
            }
            const float falloff = (distance - rest) / (reach - rest);
            const float share = 2.0f * inv_mass[i] / (inv_mass[i] + inv_mass[j]);
            /* Never more than closes half the gap in a substep: a stiffer pull overshot and
             * strong attraction made the grains buzz and blow apart. */
            const float separating = math::dot(velocities.span[j] - velocities.span[i], n);
            const float most = std::max(0.5f * (distance - rest) / h + separating, 0.0f);
            dv += n * (std::min(pull * strength * falloff, most) * share);
            /* Damp the motion along the pair, so clumps do not wobble. */
            const float closing = math::dot(velocities.span[j] - velocities.span[i], n);
            damp += n * (closing * std::min(pull * 0.5f, 0.9f) * share);
            damp_count++;
          }
          /* Damping is averaged, so many neighbors do not overshoot. */
          buffer[i] = dv + (damp_count > 0 ? damp * (0.5f / float(damp_count)) : float3(0.0f));
        }
      });
      threading::parallel_for(IndexRange(points_num), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          velocities.span[i] += buffer[i];
        }
      });
    }
    threading::parallel_for(IndexRange(points_num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (inv_mass[i] != 0.0f) {
          positions[i] += velocities.span[i] * h;
        }
      }
    });

    if (moving) {
      MutableSpan<float3> moving_positions = moving->vert_positions_for_write();
      for (const int i : moving_positions.index_range()) {
        moving_positions[i] = math::interpolate(
            previous_collider_positions[i], collider->vert_positions()[i], t);
      }
      moving->tag_positions_changed();
    }

    lambdas.fill(0.0f);
    pressure_lambdas.fill(0.0f);
    tet_lambdas.fill(float2(0.0f));
    for ([[maybe_unused]] const int iteration : IndexRange(settings.iterations)) {
      solve_constraints(constraints, inv_mass, h, lambdas, positions);
      if (!tets.verts.is_empty()) {
        solve_tets(tets, inv_mass, h, tet_lambdas, positions);
      }
      if (!pieces.pressures.is_empty()) {
        solve_pressure(pieces, inv_mass, h, pressure_lambdas, positions);
      }
    }
    if (!pieces.shapes.is_empty()) {
      solve_shapes(pieces, inv_mass, positions);
    }
    if (self_collide) {
      for ([[maybe_unused]] const int pass : IndexRange(settings.collision_passes)) {
        solve_self_collisions(contacts,
                              friction,
                              self_radii,
                              inv_mass,
                              attraction,
                              attraction_range,
                              up,
                              resting,
                              false,
                              previous,
                              positions,
                              buffer);
        /* The ground and rigid bodies in every pass, so support carries through piles of
         * grains: a box on sand is held by the grains below it, which the ground holds. */
        if (settings.ground) {
          solve_ground(settings, friction, radii, inv_mass, previous, positions);
        }
        /* The collider in every pass too, so grains it pushes make room among their
         * neighbors instead of being squeezed back into it. */
        collide();
        if (rigid && rigid->size() > 0) {
          rbd::push_points_out(*rigid,
                               positions,
                               previous,
                               radii,
                               inv_mass,
                               settings.friction,
                               t,
                               h,
                               settings.delta_time,
                               rbd::Coupling::Position,
                               supported,
                               true,
                               grain_support);
        }
      }
    }
    collide();
    if (rigid && rigid->size() > 0) {
      /* The cloth's support moves the bodies out first, then points share what is left. */
      rbd::push_points_out(*rigid,
                           positions,
                           previous,
                           radii,
                           inv_mass,
                           settings.friction,
                           t,
                           h,
                           settings.delta_time,
                           rbd::Coupling::MoveBodies,
                           supported);
      rbd::push_points_out(*rigid, positions, previous, radii, inv_mass, settings.friction, t, h,
                           settings.delta_time, rbd::Coupling::Position, supported, false,
                           grain_support);
      if (settings.ground) {
        rbd::ground_bodies(*rigid, settings.ground_height, t, settings.delta_time);
      }
    }
    if (settings.ground) {
      solve_ground(settings, friction, radii, inv_mass, previous, positions);
    }
    if (!pieces.shapes.is_empty()) {
      /* Again after collisions: ground friction otherwise holds the bottom of a squashed piece
       * where it landed and it never gets its shape back. */
      solve_shapes(pieces, inv_mass, positions);
    }

    threading::parallel_for(IndexRange(points_num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        float3 velocity = (positions[i] - previous[i]) / h;
        if (speed_limited[i]) {
          /* Pushing overlapping grains apart fixes their positions but must not throw them:
           * a loose grain is never faster than it was, or than what pushes it. Without this,
           * grains squeezed between a fast collider and their neighbors shot off. */
          const float limit = std::max(math::length(velocities.span[i]), drive_speed) +
                              math::length(settings.gravity) * h * (1.0f + 10.0f * attraction[i]);
          const float speed = math::length(velocity);
          if (speed > limit) {
            velocity *= limit / speed;
          }
        }
        velocities.span[i] = velocity;
      }
    });
    update_constraints(constraints, inv_mass, lambdas, h, positions, velocities.span);
  }
  velocities.finish();
  if (moving) {
    BKE_id_free(nullptr, moving);
  }
  /* Overlapping points that moved apart get their radius back, never smaller again. */
  if (any_overlap && self_collide) {
    bke::SpanAttributeWriter<float> writer = attributes.lookup_for_write_span<float>(
        vellum::overlap_name);
    if (writer) {
      const OffsetIndices<int> offsets(contacts.offsets);
      threading::parallel_for(IndexRange(points_num), 1024, [&](const IndexRange range) {
        for (const int i : range) {
          if (writer.span[i] <= 0.0f) {
            continue;
          }
          float needed = 0.0f;
          for (const int j : contacts.others.as_span().slice(offsets[i])) {
            const float rest = radii[i] + radii[j];
            if (rest > 0.0f) {
              needed = std::max(needed,
                                1.0f - math::distance(positions[i], positions[j]) / rest);
            }
          }
          writer.span[i] = std::clamp(needed, 0.0f, writer.span[i]);
        }
      });
      writer.finish();
    }
  }

  /* Write what the solver changed back to the constraints. */
  {
    bke::SpanAttributeWriter<bool> broken = attributes.lookup_or_add_for_write_span<bool>(
        vellum::broken_name, AttrDomain::Edge);
    bke::SpanAttributeWriter<float> stress = attributes.lookup_or_add_for_write_span<float>(
        vellum::stress_name, AttrDomain::Edge);
    bool any_plastic = false;
    for (const float threshold : constraints.plastic_threshold) {
      any_plastic |= threshold > 0.0f;
    }
    for (const int i : constraints.points.index_range()) {
      const int edge = constraints.edge_index[i];
      stress.span[edge] = constraints.broken[i] ? 0.0f : constraints.stress[i];
      broken.span[edge] = broken.span[edge] || constraints.broken[i];
    }
    if (any_plastic) {
      bke::SpanAttributeWriter<float> rest = attributes.lookup_for_write_span<float>(
          vellum::rest_name);
      bke::SpanAttributeWriter<float> stiffness = attributes.lookup_for_write_span<float>(
          vellum::stiffness_name);
      for (const int i : constraints.points.index_range()) {
        if (rest) {
          rest.span[constraints.edge_index[i]] = constraints.rest[i];
        }
        if (stiffness) {
          stiffness.span[constraints.edge_index[i]] = constraints.stiffness[i];
        }
      }
      if (rest) {
        rest.finish();
      }
      if (stiffness) {
        stiffness.finish();
      }
    }
    broken.finish();
    stress.finish();
  }
  mesh.tag_positions_changed();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet collision_set = fx::collision_geometry(params.extract_input<GeometrySet>("Collision Geometry"_ustr));
  const GeometrySet previous_collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Previous Collision Geometry"_ustr));
  const GeometrySet pin_set = params.extract_input<GeometrySet>("Pin Target"_ustr);
  GeometrySet rigid_set = params.extract_input<GeometrySet>("Rigid Bodies"_ustr);
  Settings settings;
  settings.delta_time = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  settings.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  settings.iterations = std::max(params.extract_input<int>("Constraint Iterations"_ustr), 1);
  settings.gravity = params.extract_input<float3>("Gravity"_ustr);
  settings.damping = std::clamp(params.extract_input<float>("Velocity Damping"_ustr), 0.0f, 1.0f);
  settings.friction = std::clamp(params.extract_input<float>("Friction"_ustr), 0.0f, 1.0f);
  settings.self_collisions = params.extract_input<bool>("Self Collisions"_ustr);
  settings.collision_passes = std::max(params.extract_input<int>("Collision Passes"_ustr), 1);
  settings.ground = params.extract_input<bool>("Ground Plane"_ustr);
  settings.ground_height = params.extract_input<float>("Ground Position"_ustr);

  if (settings.delta_time == 0.0f) {
    params.set_output("Geometry"_ustr, std::move(geometry_set));
    params.set_output("Rigid Bodies"_ustr, std::move(rigid_set));
    return;
  }

  std::optional<rbd::BodySet> rigid = rbd::load_bodies(rigid_set);

  const Mesh *collider = collision_set.get_mesh();
  if (collider && collider->faces_num == 0) {
    collider = nullptr;
  }
  Span<float3> previous_collider_positions;
  if (const Mesh *previous = previous_collision_set.get_mesh()) {
    if (collider && previous != collider && previous->verts_num == collider->verts_num) {
      previous_collider_positions = previous->vert_positions();
    }
    else if (collider && previous->verts_num != collider->verts_num) {
      params.error_message_add(
          NodeWarningType::Warning,
          TIP_("Previous Collision Geometry needs the same number of points, it is ignored"));
    }
  }
  Span<float3> pin_positions;
  if (const Mesh *mesh = pin_set.get_mesh()) {
    pin_positions = mesh->vert_positions();
  }
  else if (const PointCloud *points = pin_set.get_pointcloud()) {
    pin_positions = points->positions();
  }

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh()) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    std::optional<Span<float3>> pin_target;
    if (!pin_positions.is_empty()) {
      if (pin_positions.size() == mesh.verts_num) {
        pin_target = pin_positions;
      }
      else {
        params.error_message_add(NodeWarningType::Warning,
                                 TIP_("Pin Target needs the same number of points"));
      }
    }
    solve_mesh(mesh,
               collider,
               previous_collider_positions,
               pin_target,
               settings,
               rigid ? &*rigid : nullptr);
  });

  /* The pushes move the bodies and change their velocities. A pushed body also wakes up. */
  if (rigid) {
    rbd::store_bodies(*rigid, rigid_set, settings.delta_time);
  }

  params.set_output("Geometry"_ustr, std::move(geometry_set));
  params.set_output("Rigid Bodies"_ustr, std::move(rigid_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumSolver"_ustr);
  ntype.ui_name = "Vellum Solver";
  ntype.ui_description =
      "Simulate cloth, hair and other Vellum constraints by one time step. Use it inside a "
      "simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_solver_cc

namespace blender::nodes::vellum {

void solve_step(Mesh &mesh,
                const Mesh *collider,
                const std::optional<Span<float3>> pin_target,
                const SolverSettings &settings,
                const Span<float3> previous_collider_positions)
{
  node_geo_vellum_solver_cc::solve_mesh(
      mesh, collider, previous_collider_positions, pin_target, settings);
}

}  // namespace blender::nodes::vellum
