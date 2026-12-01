/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * MPM Solver: advances material points from MPM Source by one time step. Use it inside a
 * simulation zone with the zone's Delta Time.
 *
 * Material Point Method, the moving least squares variant (Hu et al. 2018) with APIC transfer:
 * 1. Every point splats its mass, momentum and internal stress to the 27 nearest nodes of a
 *    background grid (quadratic B-spline weights). The grid spacing is twice the particle
 *    separation, so there are about eight points in a cell.
 * 2. Grid velocities get gravity, then stop at the domain walls and colliders, with friction.
 * 3. Points take the grid velocity and its gradient back, move, and update their deformation
 *    gradient. Each material then limits the deformation it can keep: snow packs and breaks,
 *    grains slide past each other when friction is exceeded, metal and mud yield, water only
 *    keeps its volume change.
 * The number of substeps follows the speed of sound in the stiffest material and the speed of
 * the points, so stiff materials cost more substeps.
 *
 * The material is read per point from the attributes MPM Source writes (`mpm_model`, `density`,
 * `mpm_stiffness`, ...), so different materials can be joined and interact in one solve.
 * Rigid bodies from the RBD Solver collide with the material like colliders, moving with their
 * own velocity, and get the momentum the material loses on them back as impulses: snow and mud
 * hold up or carry boxes, a falling boulder sinks in.
 *
 * Written attributes: `velocity`, the deformation state `mpm_F0..2`, `mpm_C0..2`, `mpm_Jp`,
 * `mpm_plastic_strain` for shading cracks and packing, and `mpm_strain_rate`, how fast a point
 * yields this frame, to emit debris where the material breaks.
 */

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "GEO_join_geometries.hh"

#include "node_geo_fx_collider.hh"
#include "node_geo_mpm.hh"
#include "node_geo_point_hash.hh"
#include "node_geo_rbd_coupling.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_solver_cc {

using mpm::Model;

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Material points from MPM Source");
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step, usually the Delta Time of the simulation zone");
  b.add_input<decl::Geometry>("Rigid Bodies"_ustr)
      .supported_type(GeometryComponent::Type::Instance)
      .description("Rigid bodies from the RBD Solver. They push the material and it pushes them "
                   "back: a box sinks into mud, a boulder ploughs through snow");
  b.add_output<decl::Geometry>("Rigid Bodies"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("The rigid bodies with the material's push added to their velocities. Connect "
                   "them to the RBD Solver for the next frame");
  {
    auto &p = b.add_panel("Container"_ustr);
    p.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Distance between the points, as in MPM Source. The grid cells are twice "
                     "as large");
    p.add_input<decl::Vector>("Domain Min"_ustr)
        .default_value(float3(-2.0f, -2.0f, 0.0f))
        .subtype(PROP_TRANSLATION)
        .description("Lower corner of the simulation box. Its bottom is the ground");
    p.add_input<decl::Vector>("Domain Max"_ustr)
        .default_value(float3(2.0f, 2.0f, 4.0f))
        .subtype(PROP_TRANSLATION)
        .description("Upper corner of the simulation box");
    p.add_input<decl::Bool>("Closed Boundaries"_ustr)
        .default_value(true)
        .description("The box walls stop the material. Otherwise points leaving the box are "
                     "removed");
    p.add_input<decl::Float>("Boundary Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(10.0f)
        .description("Friction of the box walls and ground");
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
  }
  {
    auto &p = b.add_panel("Sources"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Source"_ustr)
        .supported_type(GeometryComponent::Type::PointCloud)
        .description("Points from MPM Source that are added every frame where there is no "
                     "material yet, for continuous emission");
    p.add_input<decl::Bool>("Emit"_ustr)
        .default_value(true)
        .description("Add the source points this frame, can be animated");
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Instance})
        .description("Mesh the material collides with. Its normals must point outward");
    p.add_input<decl::Geometry>("Previous Collision Geometry"_ustr)
        .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::Instance})
        .description("The collision mesh on the previous frame, to push and carry the material "
                     "with an animated collider");
    p.add_input<decl::Float>("Collider Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(10.0f)
        .description("Friction of colliders and rigid bodies against the material. Fluids slide "
                     "without friction");
    p.add_input<decl::Bool>("Sticky"_ustr)
        .default_value(false)
        .description("Material touching the collider sticks to it");
  }
  {
    auto &p = b.add_panel("Solver"_ustr).default_closed(true);
    p.add_input<decl::Float>("CFL Condition"_ustr)
        .default_value(0.6f)
        .min(0.05f)
        .max(1.0f)
        .description("Fraction of a cell a wave or point may travel per substep. Lower is more "
                     "stable and slower");
    p.add_input<decl::Int>("Min Substeps"_ustr).default_value(1).min(1).max(1000);
    p.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(200)
        .min(1)
        .max(5000)
        .description("Upper limit of the substeps per frame. When it is reached, the material "
                     "is made softer for this frame so it stays stable");
    p.add_input<decl::Float>("Velocity Damping"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(100.0f)
        .description("Removes this fraction of the velocity per second");
  }
}

struct Settings {
  float delta_time;
  float separation;
  float dx;
  float3 domain_min;
  float3 domain_max;
  bool closed;
  float boundary_friction;
  float3 gravity;
  float collider_friction;
  bool sticky;
  float cfl;
  int min_substeps;
  int max_substeps;
  float damping;
};

/** Per point material, converted for the solver. */
struct PointMaterial {
  Model model;
  float mu;
  float lambda;
  /** Drucker-Prager friction coefficient. */
  float alpha;
  float cohesion;
  float hardening;
  float critical_compression;
  float critical_stretch;
  float yield_strain;
  float viscosity;
};

/**
 * Singular value decomposition F = U diag(sigma) V^T with rotations for U and V; an inversion
 * shows as a negative last singular value. From the eigenvectors of F^T F (cyclic Jacobi), which
 * is much faster than a general SVD for this one small case.
 */
static void svd(const float3x3 &F,
                float3x3 &U,
                float3 &sigma,
                float3x3 &V,
                const bool warm_start = false)
{
  double a[3][3];
  for (int r = 0; r < 3; r++) {
    for (int c = 0; c < 3; c++) {
      a[r][c] = double(F[r][0]) * F[c][0] + double(F[r][1]) * F[c][1] +
                double(F[r][2]) * F[c][2];
    }
  }
  double v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  if (warm_start) {
    /* Start from the previous rotation: F changes little per substep, so F^T F is then nearly
     * diagonal and one sweep is usually enough. */
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        v[r][c] = V[c][r];
      }
    }
    double av[3][3], vav[3][3];
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        av[r][c] = a[r][0] * v[0][c] + a[r][1] * v[1][c] + a[r][2] * v[2][c];
      }
    }
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        vav[r][c] = v[0][r] * av[0][c] + v[1][r] * av[1][c] + v[2][r] * av[2][c];
      }
    }
    for (int r = 0; r < 3; r++) {
      for (int c = 0; c < 3; c++) {
        a[r][c] = vav[r][c];
      }
    }
  }
  const double scale = a[0][0] + a[1][1] + a[2][2];
  static const int pairs[3][2] = {{0, 1}, {0, 2}, {1, 2}};
  for (int sweep = 0; sweep < 10; sweep++) {
    const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
    if (off <= 1.0e-24 * scale * scale) {
      break;
    }
    for (const auto &pair : pairs) {
      const int p = pair[0], q = pair[1];
      if (std::abs(a[p][q]) < 1.0e-30) {
        continue;
      }
      const double tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
      const double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
      const double c = 1.0 / std::sqrt(1.0 + t * t);
      const double sn = t * c;
      for (int k = 0; k < 3; k++) {
        const double akp = a[k][p], akq = a[k][q];
        a[k][p] = c * akp - sn * akq;
        a[k][q] = sn * akp + c * akq;
      }
      for (int k = 0; k < 3; k++) {
        const double apk = a[p][k], aqk = a[q][k];
        a[p][k] = c * apk - sn * aqk;
        a[q][k] = sn * apk + c * aqk;
      }
      for (int k = 0; k < 3; k++) {
        const double vkp = v[k][p], vkq = v[k][q];
        v[k][p] = c * vkp - sn * vkq;
        v[k][q] = sn * vkp + c * vkq;
      }
    }
  }
  /* Largest eigenvalue first. */
  int order[3] = {0, 1, 2};
  for (int i = 0; i < 2; i++) {
    for (int j = 0; j < 2 - i; j++) {
      if (a[order[j]][order[j]] < a[order[j + 1]][order[j + 1]]) {
        std::swap(order[j], order[j + 1]);
      }
    }
  }
  for (int i = 0; i < 3; i++) {
    V[i] = float3(float(v[0][order[i]]), float(v[1][order[i]]), float(v[2][order[i]]));
  }
  if (math::dot(math::cross(V[0], V[1]), V[2]) < 0.0f) {
    V[2] = -V[2];
  }
  /* U from F V, kept orthonormal also when F is (nearly) singular. */
  float3 u0 = F * V[0];
  float l0 = math::length(u0);
  if (l0 < 1.0e-12f) {
    U = float3x3::identity();
    sigma = float3(0.0f);
    return;
  }
  u0 /= l0;
  float3 u1 = F * V[1];
  u1 -= u0 * math::dot(u0, u1);
  float l1 = math::length(u1);
  if (l1 < 1.0e-6f * l0) {
    u1 = math::abs(u0.x) < 0.9f ? float3(1, 0, 0) : float3(0, 1, 0);
    u1 = math::normalize(u1 - u0 * math::dot(u0, u1));
  }
  else {
    u1 /= l1;
  }
  const float3 u2 = math::cross(u0, u1);
  U[0] = u0;
  U[1] = u1;
  U[2] = u2;
  sigma = float3(math::dot(u0, F * V[0]), math::dot(u1, F * V[1]), math::dot(u2, F * V[2]));
}

static float3x3 diag(const float3 &d)
{
  return math::from_scale<float3x3>(d);
}

static float3x3 outer(const float3 &a, const float3 &b)
{
  float3x3 m;
  m[0] = a * b[0];
  m[1] = a * b[1];
  m[2] = a * b[2];
  return m;
}

static bool finite(const float3x3 &m)
{
  for (int c = 0; c < 3; c++) {
    for (int r = 0; r < 3; r++) {
      if (!std::isfinite(m[c][r])) {
        return false;
      }
    }
  }
  return true;
}

static bool finite(const float3 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

static float snow_hardening(const PointMaterial &m, const float Jp)
{
  return std::clamp(std::exp(m.hardening * (1.0f - Jp)), 0.05f, 5.0f);
}

/** Kirchhoff stress of a point. */
static float3x3 kirchhoff_stress(const PointMaterial &m,
                                 const float3x3 &F,
                                 const float3x3 &U,
                                 const float3 &sigma,
                                 const float3x3 &V,
                                 const float3x3 &C,
                                 const float Jp,
                                 const float softening)
{
  const float J = sigma.x * sigma.y * sigma.z;
  float3x3 tau = float3x3::zero();
  switch (m.model) {
    case Model::Fluid: {
      /* Pressure only, and no pull under tension: free surfaces would clump. */
      const float Jc = std::min(J, 1.0f);
      tau = float3x3::identity() * (m.lambda * softening * (Jc - 1.0f) * Jc);
      break;
    }
    case Model::Elastic:
    case Model::Snow: {
      /* Fixed corotated elasticity. */
      const float h = m.model == Model::Snow ? snow_hardening(m, Jp) : 1.0f;
      const float mu = m.mu * h * softening;
      const float lambda = m.lambda * h * softening;
      const float3x3 R = U * math::transpose(V);
      /* The stress of an extremely squashed or stretched point is that of a limited deformation:
       * it still pushes back toward its shape, but without the huge forces that would explode. */
      const float3 limited = math::clamp(sigma, float3(0.2f), float3(5.0f));
      const float3x3 Fs = limited == sigma ? F : U * diag(limited) * math::transpose(V);
      const float Js = limited.x * limited.y * limited.z;
      tau = (Fs - R) * math::transpose(Fs) * (2.0f * mu) +
            float3x3::identity() * (lambda * (Js - 1.0f) * Js);
      break;
    }
    case Model::Granular:
    case Model::Plastic: {
      /* St. Venant-Kirchhoff with Hencky strain. */
      const float3 eps = math::log(math::max(math::abs(sigma), float3(1.0e-4f)));
      const float trace = eps.x + eps.y + eps.z;
      const float3 t = eps * (2.0f * m.mu * softening) + float3(m.lambda * softening * trace);
      tau = U * diag(t) * math::transpose(U);
      break;
    }
  }
  if (m.viscosity > 0.0f) {
    tau += (C + math::transpose(C)) * (m.viscosity * std::abs(J));
  }
  return tau;
}

/**
 * Limits the deformation a material keeps after it is updated, which is where snow packs, sand
 * flows and metal bends. Returns the new F and its decomposition.
 */
static void plasticity(const PointMaterial &m,
                       float3x3 &F,
                       float3x3 &U,
                       float3 &sigma,
                       float3x3 &V,
                       float &Jp,
                       float &plastic_strain)
{
  if (m.model == Model::Fluid) {
    const float J = std::clamp(math::determinant(F), 0.2f, 1.5f);
    const float s = std::cbrt(J);
    F = diag(float3(s));
    U = float3x3::identity();
    V = float3x3::identity();
    sigma = float3(s);
    return;
  }
  svd(F, U, sigma, V, finite(V));
  switch (m.model) {
    case Model::Fluid:
      break;
    case Model::Elastic: {
      /* Only a guard against degenerate deformation. Between it and the stress limit the material
       * still remembers its shape, so rubber flattened by a hard impact springs back. */
      const float3 clamped = math::clamp(sigma, float3(0.02f), float3(50.0f));
      if (clamped != sigma) {
        sigma = clamped;
        F = U * diag(sigma) * math::transpose(V);
      }
      break;
    }
    case Model::Snow: {
      float3 clamped = math::clamp(math::abs(sigma),
                                         float3(1.0f - m.critical_compression),
                                         float3(1.0f + m.critical_stretch));
      const float old_J = std::abs(sigma.x * sigma.y * sigma.z);
      float new_J = clamped.x * clamped.y * clamped.z;
      /* Packed snow stops getting harder at the hardening limit; past it, compression stays
       * elastic instead of packing for free, which would flatten the snow to a sheet. */
      const float Jp_min = m.hardening > 0.0f ? std::max(0.3f, 1.0f - std::log(5.0f) / m.hardening) :
                                                0.3f;
      if (Jp * old_J / new_J < Jp_min) {
        const float allowed_J = Jp * old_J / Jp_min;
        clamped *= std::cbrt(allowed_J / new_J);
        new_J = allowed_J;
      }
      Jp = std::clamp(Jp * old_J / new_J, Jp_min, 20.0f);
      plastic_strain += math::length(math::abs(sigma) - clamped);
      sigma = clamped;
      F = U * diag(sigma) * math::transpose(V);
      break;
    }
    case Model::Granular: {
      /* Drucker-Prager return mapping in log strain space (Klar et al. 2016), with cohesion as
       * a shift of the cone's tip into tension. */
      const float3 eps = math::log(math::max(math::abs(sigma), float3(1.0e-4f)));
      const float3 shifted = eps - float3(m.cohesion);
      const float trace = shifted.x + shifted.y + shifted.z;
      float3 result = eps;
      if (trace >= 0.0f) {
        /* Pulled apart: the grains separate. */
        result = float3(m.cohesion);
        plastic_strain += math::length(eps - result);
      }
      else {
        const float3 deviatoric = shifted - float3(trace / 3.0f);
        const float dev_length = math::length(deviatoric);
        const float yield = dev_length + (3.0f * m.lambda + 2.0f * m.mu) / (2.0f * m.mu) * trace *
                                             m.alpha;
        if (yield > 0.0f && dev_length > 1.0e-9f) {
          result = shifted - deviatoric * (yield / dev_length) + float3(m.cohesion);
          plastic_strain += yield;
        }
      }
      if (result != eps) {
        sigma = math::exp(result);
        F = U * diag(sigma) * math::transpose(V);
      }
      break;
    }
    case Model::Plastic: {
      /* Von Mises: the deviatoric strain is limited to the yield strain. */
      const float3 eps = math::log(math::max(math::abs(sigma), float3(1.0e-4f)));
      const float trace = eps.x + eps.y + eps.z;
      const float3 deviatoric = eps - float3(trace / 3.0f);
      const float dev_length = math::length(deviatoric);
      const float excess = dev_length - m.yield_strain;
      if (excess > 0.0f) {
        const float3 result = eps - deviatoric * (excess / dev_length);
        plastic_strain += excess;
        sigma = math::exp(result);
        F = U * diag(sigma) * math::transpose(V);
      }
      break;
    }
  }
}

/** Velocity after contact with a surface of normal `n` (out of the solid), relative to the
 * surface. */
static float3 contact(const float3 &v, const float3 &n, const float friction, const bool sticky)
{
  if (sticky) {
    return float3(0.0f);
  }
  const float vn = math::dot(v, n);
  if (vn >= 0.0f) {
    return v;
  }
  const float3 vt = v - n * vn;
  const float vt_length = math::length(vt);
  if (vt_length <= -friction * vn) {
    return float3(0.0f);
  }
  return vt * (1.0f + friction * vn / vt_length);
}

struct Collider {
  const Mesh *mesh = nullptr;
  const bke::bvh::Tree *tree = nullptr;
  Span<float3> positions;
  Span<float3> previous;
  Span<int> corner_verts;
  Span<int3> tris;
  Bounds<float3> bounds;
  float frame_time = 1.0f;
  float max_speed = 0.0f;

  /** Signed distance (positive outside), normal and surface velocity at `p`, at `fraction` of
   * the frame, for points within `reach` of the surface. */
  bool query(const float3 &p,
             const float reach,
             const float fraction,
             float &r_phi,
             float3 &r_normal,
             float3 &r_velocity) const
  {
    if (math::reduce_max(math::max(bounds.min - p, p - bounds.max)) > reach) {
      return false;
    }
    const std::optional<bke::bvh::ClosestPointResult> nearest = tree->closest_point(p,
                                                                                    reach * 2.0f);
    if (!nearest) {
      return false;
    }
    const int3 &tri = tris[nearest->index];
    const float3 &a = positions[corner_verts[tri[0]]];
    const float3 &b = positions[corner_verts[tri[1]]];
    const float3 &c = positions[corner_verts[tri[2]]];
    float3 normal = math::cross(b - a, c - a);
    const float normal_length = math::length(normal);
    if (normal_length < 1.0e-12f) {
      return false;
    }
    normal /= normal_length;
    float3 velocity(0.0f);
    if (!previous.is_empty()) {
      const float3 &w = nearest->bary_coord;
      velocity = ((a - previous[corner_verts[tri[0]]]) * w.x +
                  (b - previous[corner_verts[tri[1]]]) * w.y +
                  (c - previous[corner_verts[tri[2]]]) * w.z) /
                 frame_time;
    }
    const float3 surface = nearest->position - velocity * ((1.0f - fraction) * frame_time);
    r_phi = math::dot(p - surface, normal);
    r_normal = normal;
    r_velocity = velocity;
    return true;
  }
};

/** Rigid bodies seen by the grid: fixed during the step, with velocities updated by the
 * material's push after every substep. */
struct BodyContact {
  rbd::BodySet *bodies = nullptr;
  float delta_time = 1.0f;
  Array<float4x4> transform;
  Array<float4x4> inverse;
  Array<float3> velocity;
  Array<float3> angular_velocity;

  void init(rbd::BodySet &set, const float dt)
  {
    bodies = &set;
    delta_time = dt;
    transform.reinitialize(set.size());
    inverse.reinitialize(set.size());
    velocity = set.velocity;
    angular_velocity = set.angular_velocity;
  }

  /**
   * When the RBD Solver already moved the bodies this frame, they move here too, with the
   * velocities the material's push gave them: as a difference to the RBD Solver's motion, which
   * BodySet::transform adds. Otherwise a body would sink into the material by its whole frame of
   * gravity before the material could push back, and snow or sand under it would pack down.
   */
  void advance(const float dt)
  {
    if (!bodies->rbd_stepped) {
      return;
    }
    for (const int b : IndexRange(bodies->size())) {
      if (bodies->inv_mass[b] == 0.0f) {
        continue;
      }
      bodies->displacement[b] += (velocity[b] - bodies->velocity[b]) * dt;
      bodies->rotation_change[b] += (angular_velocity[b] - bodies->angular_velocity[b]) * dt;
    }
  }

  /** The impulses that give the bodies exactly the velocities they ended the step with, on top of
   * what the stored displacement adds. */
  void finish()
  {
    if (!bodies->rbd_stepped) {
      return;
    }
    for (const int b : IndexRange(bodies->size())) {
      if (bodies->inv_mass[b] == 0.0f) {
        continue;
      }
      const float3 linear = velocity[b] - bodies->velocity[b] -
                            bodies->displacement[b] / delta_time;
      const float3 angular = angular_velocity[b] - bodies->angular_velocity[b] -
                             bodies->rotation_change[b] / delta_time;
      bodies->impulse[b] = linear / bodies->inv_mass[b];
      const float3x3 inertia = math::invert(bodies->inv_inertia_world[b]);
      bodies->angular_impulse[b] = finite_matrix(inertia) ? inertia * angular : float3(0.0f);
    }
  }

  static bool finite_matrix(const float3x3 &m)
  {
    for (int c = 0; c < 3; c++) {
      for (int r = 0; r < 3; r++) {
        if (!std::isfinite(m[c][r])) {
          return false;
        }
      }
    }
    return true;
  }

  void prepare(const float t)
  {
    for (const int b : IndexRange(bodies->size())) {
      transform[b] = bodies->transform(b, t, delta_time);
      inverse[b] = math::invert(transform[b]);
    }
  }

  /** The body surface nearest to `p` within `reach`: signed distance (positive outside), normal
   * and the body's velocity there. */
  bool query(const float3 &p,
             const float reach,
             int &r_body,
             float &r_phi,
             float3 &r_normal,
             float3 &r_velocity) const
  {
    bool found = false;
    for (const int b : IndexRange(bodies->size())) {
      const Mesh *mesh = bodies->meshes[b];
      if (mesh == nullptr || mesh->faces_num == 0) {
        continue;
      }
      const float3 center = transform[b].location();
      if (math::distance(p, center) > bodies->bounding_radius[b] + reach) {
        continue;
      }
      const float3 local = math::transform_point(inverse[b], p);
      const std::optional<bke::bvh::ClosestPointResult> nearest = mesh->bvh_tris().closest_point(
          local, reach * 2.0f);
      if (!nearest) {
        continue;
      }
      const Span<float3> positions = mesh->vert_positions();
      const Span<int> corner_verts = mesh->corner_verts();
      const int3 &tri = mesh->corner_tris()[nearest->index];
      float3 normal = math::cross(positions[corner_verts[tri[1]]] - positions[corner_verts[tri[0]]],
                                  positions[corner_verts[tri[2]]] - positions[corner_verts[tri[0]]]);
      const float normal_length = math::length(normal);
      if (normal_length < 1.0e-12f) {
        continue;
      }
      normal /= normal_length;
      const float phi = math::dot(local - nearest->position, normal);
      if (found && std::abs(phi) >= std::abs(r_phi)) {
        continue;
      }
      found = true;
      r_body = b;
      r_phi = phi;
      r_normal = math::normalize(math::transform_direction(transform[b], normal));
      r_velocity = velocity[b] + math::cross(angular_velocity[b], p - center);
    }
    return found;
  }
};

struct Particles {
  MutableSpan<float3> x;
  MutableSpan<float3> v;
  Array<float3x3> F;
  Array<float3x3> C;
  Array<float3x3> U;
  Array<float3x3> V;
  Array<float3> sigma;
  MutableSpan<float> Jp;
  MutableSpan<float> plastic_strain;
  Array<float> mass;
  Array<float> volume;
  Array<PointMaterial> material;
  Array<bool> keep;
};

/** One frame of simulation. Returns the number of substeps. */
static int simulate(Particles &p,
                    const Collider *collider,
                    BodyContact *body_contact,
                    const Settings &s,
                    bool &r_softened)
{
  const int num = p.x.size();
  const float dx = s.dx;
  const float inv_dx = 1.0f / dx;
  /* Grid nodes: the layers outside the domain act as walls. The grid is offset by half a cell so
   * the material comes to rest right on the domain faces. */
  const float3 origin = s.domain_min - float3(2.5f * dx);
  const int3 node_count = int3(math::floor((s.domain_max - s.domain_min) * inv_dx + 1.0e-3f)) +
                          int3(6);

  /* Substeps from the speed of sound in the stiffest material and the fastest point. */
  float max_wave = 0.0f;
  float max_speed = 0.0f;
  for (const int i : IndexRange(num)) {
    const PointMaterial &m = p.material[i];
    const float h = m.model == Model::Snow ? snow_hardening(m, p.Jp[i]) : 1.0f;
    const float density = p.mass[i] / std::max(p.volume[i], 1.0e-12f);
    max_wave = std::max(max_wave, std::sqrt((m.lambda + 2.0f * m.mu) * h / density));
    max_speed = std::max(max_speed, math::length(p.v[i]));
  }
  float body_speed = 0.0f;
  if (body_contact) {
    for (const int b : IndexRange(body_contact->bodies->size())) {
      body_speed = std::max(body_speed,
                            math::length(body_contact->velocity[b]) +
                                math::length(body_contact->angular_velocity[b]) *
                                    body_contact->bodies->bounding_radius[b]);
    }
  }
  const float speed_bound = max_speed + math::length(s.gravity) * s.delta_time +
                            (collider ? collider->max_speed : 0.0f) + body_speed;
  const float wanted = (max_wave + speed_bound) * s.delta_time / (s.cfl * dx);
  int substeps = std::clamp(int(std::ceil(wanted)), s.min_substeps, s.max_substeps);
  /* Over the limit, the stiffness is lowered for this frame instead of exploding. */
  float softening = 1.0f;
  if (wanted > substeps && max_wave > 0.0f) {
    const float budget = substeps * s.cfl * dx / s.delta_time;
    const float allowed_wave = std::max(budget - speed_bound, 0.25f * budget);
    softening = std::min(1.0f, (allowed_wave * allowed_wave) / (max_wave * max_wave));
    r_softened = true;
  }
  const float dt = s.delta_time / substeps;
  /* Never more than most of a cell per substep, whatever happens. */
  const float max_point_speed = 0.9f * dx / dt;

  const float inv_cell_volume = 1.0f / (dx * dx * dx);
  Array<float4> grid;
  /* Point volume per node, as a fraction of a cell: about 1 inside the material. */
  Array<float> grid_fill;
  /* The part of it that is fluid: liquids slide along colliders without friction. */
  Array<float> grid_fluid;
  Array<float3> grid_velocity;
  Array<float3x3> affine(num);
  Array<int3> base(num);
  Array<float3> fx(num);
  Vector<int> slab_start;
  Array<int> order(num);

  for (const int step : IndexRange(substeps)) {
    const float fraction = float(step + 1) / substeps;
    /* Region of the grid the points touch. */
    const Bounds<float3> bounds = *bounds::min_max(p.x.as_span());
    const int3 lo = math::clamp(int3(math::floor((bounds.min - origin) * inv_dx - 0.5f)),
                                int3(0),
                                node_count - 1);
    const int3 hi = math::clamp(int3(math::floor((bounds.max - origin) * inv_dx - 0.5f)) + 2,
                                int3(0),
                                node_count - 1);
    const int3 dims = hi - lo + 1;
    const int64_t cells = int64_t(dims.x) * dims.y * dims.z;
    if (grid.size() < cells) {
      grid.reinitialize(cells);
      grid_velocity.reinitialize(cells);
      grid_fill.reinitialize(cells);
      grid_fluid.reinitialize(cells);
    }
    const auto index = [&](const int3 &c) { return (int64_t(c.z) * dims.y + c.y) * dims.x + c.x; };
    const int64_t stride_y = dims.x;
    const int64_t stride_z = int64_t(dims.x) * dims.y;
    threading::parallel_for(IndexRange(cells), 1 << 16, [&](const IndexRange range) {
      grid.as_mutable_span().slice(range).fill(float4(0.0f));
      grid_fill.as_mutable_span().slice(range).fill(0.0f);
      grid_fluid.as_mutable_span().slice(range).fill(0.0f);
    });

    /* Stress and affine momentum per point. */
    threading::parallel_for(IndexRange(num), 512, [&](const IndexRange range) {
      for (const int i : range) {
        const float3 cell = (p.x[i] - origin) * inv_dx;
        const int3 b = math::clamp(int3(math::floor(cell - 0.5f)), lo, hi - 2);
        base[i] = b - lo;
        fx[i] = cell - float3(b);
        const float3x3 tau = kirchhoff_stress(
            p.material[i], p.F[i], p.U[i], p.sigma[i], p.V[i], p.C[i], p.Jp[i], softening);
        affine[i] = tau * (-dt * p.volume[i] * 4.0f * inv_dx * inv_dx) + p.C[i] * p.mass[i];
      }
    });

    /* Splat to the grid in columns of 2x2 cells across the two longest axes. A point touches
     * three nodes per axis, so columns two apart on either axis never touch the same nodes:
     * the four groups of columns with the same parities each run in parallel. */
    int axis_a = 0, axis_b = 1, axis_c = 2;
    if (dims[axis_c] > dims[axis_b]) {
      std::swap(axis_b, axis_c);
    }
    if (dims[axis_b] > dims[axis_a]) {
      std::swap(axis_a, axis_b);
    }
    if (dims[axis_c] > dims[axis_b]) {
      std::swap(axis_b, axis_c);
    }
    const int tiles_a = dims[axis_a] / 2 + 1;
    const int tiles_b = dims[axis_b] / 2 + 1;
    const int tile_count = tiles_a * tiles_b;
    const auto tile_of = [&](const int i) {
      return base[i][axis_a] / 2 + (base[i][axis_b] / 2) * tiles_a;
    };
    slab_start.clear();
    slab_start.resize(tile_count + 1, 0);
    for (const int i : IndexRange(num)) {
      slab_start[tile_of(i) + 1]++;
    }
    for (const int k : IndexRange(tile_count)) {
      slab_start[k + 1] += slab_start[k];
    }
    {
      Array<int> fill(slab_start.as_span().drop_back(1));
      for (const int i : IndexRange(num)) {
        order[fill[tile_of(i)]++] = i;
      }
    }
    for (const int color : IndexRange(4)) {
      const int pa = color & 1;
      const int pb = color >> 1;
      const int count_a = (tiles_a - pa + 1) / 2;
      const int count_b = (tiles_b - pb + 1) / 2;
      threading::parallel_for(IndexRange(count_a * count_b), 1, [&](const IndexRange range) {
        for (const int t : range) {
          const int ta = (t % count_a) * 2 + pa;
          const int tb = (t / count_a) * 2 + pb;
          const int tile = ta + tb * tiles_a;
          for (const int k : IndexRange(slab_start[tile], slab_start[tile + 1] - slab_start[tile]))
          {
            const int i = order[k];
            const float3 &f = fx[i];
            const float3 w[3] = {0.5f * (1.5f - f) * (1.5f - f),
                                 0.75f - (f - 1.0f) * (f - 1.0f),
                                 0.5f * (f - 0.5f) * (f - 0.5f)};
            const float3 momentum = p.v[i] * p.mass[i];
            const int64_t base_index = index(base[i]);
            for (int a = 0; a < 3; a++) {
              for (int b = 0; b < 3; b++) {
                for (int c = 0; c < 3; c++) {
                  const float weight = w[a].x * w[b].y * w[c].z;
                  const float3 dpos = (float3(float(a), float(b), float(c)) - f) * dx;
                  const float3 mv = (momentum + affine[i] * dpos) * weight;
                  const int64_t node_index = base_index + a + b * stride_y + c * stride_z;
                  grid[node_index] += float4(weight * p.mass[i], mv.x, mv.y, mv.z);
                  grid_fill[node_index] += weight * p.volume[i] * inv_cell_volume;
                  if (p.material[i].model == Model::Fluid) {
                    grid_fluid[node_index] += weight * p.volume[i] * inv_cell_volume;
                  }
                }
              }
            }
          }
        }
      });
    }

    /* Grid velocities, walls, colliders and rigid bodies. */
    const float damping = std::max(1.0f - s.damping * dt, 0.0f);
    const int bodies_num = body_contact ? body_contact->bodies->size() : 0;
    threading::EnumerableThreadSpecific<std::pair<Array<float3>, Array<float3>>> body_pushes(
        [&]() {
          return std::pair<Array<float3>, Array<float3>>(Array<float3>(bodies_num, float3(0.0f)),
                                                        Array<float3>(bodies_num, float3(0.0f)));
        });
    if (body_contact) {
      body_contact->prepare(fraction);
    }
    threading::parallel_for(IndexRange(dims.z), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (const int y : IndexRange(dims.y)) {
          for (const int x : IndexRange(dims.x)) {
            const int3 local(x, y, z);
            const int64_t n = index(local);
            const float4 &node = grid[n];
            if (node.x <= 0.0f) {
              grid_velocity[n] = float3(0.0f);
              continue;
            }
            float3 v = float3(node.y, node.z, node.w) / node.x;
            const float friction = s.collider_friction *
                                   (1.0f - std::min(grid_fluid[n] / std::max(grid_fill[n], 1.0e-6f),
                                                    1.0f));
            v = (v + s.gravity * dt) * damping;
            const int3 c = local + lo;
            if (s.closed) {
              for (int k = 0; k < 3; k++) {
                const float position = origin[k] + c[k] * dx;
                if (position < s.domain_min[k] && v[k] < 0.0f) {
                  float3 normal(0.0f);
                  normal[k] = 1.0f;
                  v = contact(v, normal, s.boundary_friction, false);
                }
                else if (position > s.domain_max[k] && v[k] > 0.0f) {
                  float3 normal(0.0f);
                  normal[k] = -1.0f;
                  v = contact(v, normal, s.boundary_friction, false);
                }
              }
            }
            if (collider) {
              float phi;
              float3 normal, surface_velocity;
              const float3 position = origin + float3(c) * dx;
              if (collider->query(position, 2.0f * dx, fraction, phi, normal, surface_velocity) &&
                  phi < 0.5f * dx && phi > -2.0f * dx)
              {
                v = surface_velocity + contact(v - surface_velocity,
                                               normal,
                                               friction,
                                               s.sticky);
              }
            }
            if (body_contact) {
              int body;
              float phi;
              float3 normal, body_velocity;
              const float3 position = origin + float3(c) * dx;
              /* Only nodes well inside the material: the thin outer layer of nodes that the
               * points' weights reach would hold a body up above the surface. */
              if (grid_fill[n] > 0.4f &&
                  body_contact->query(position, 2.0f * dx, body, phi, normal, body_velocity) &&
                  phi < 0.5f * dx && phi > -2.0f * dx)
              {
                const float3 before = v;
                v = body_velocity +
                    contact(v - body_velocity, normal, friction, s.sticky);
                /* The momentum the material lost goes to the body. */
                const float3 push = (before - v) * node.x;
                auto &[linear, angular] = body_pushes.local();
                linear[body] += push;
                angular[body] += math::cross(
                    position - body_contact->transform[body].location(), push);
              }
            }
            grid_velocity[n] = v;
          }
        }
      }
    });

    if (body_contact) {
      rbd::BodySet &bodies = *body_contact->bodies;
      for (const auto &[linear, angular] : body_pushes) {
        for (const int b : IndexRange(bodies_num)) {
          if (bodies.inv_mass[b] == 0.0f) {
            continue;
          }
          bodies.impulse[b] += linear[b];
          bodies.angular_impulse[b] += angular[b];
          body_contact->velocity[b] += linear[b] * bodies.inv_mass[b];
          body_contact->angular_velocity[b] += bodies.inv_inertia_world[b] * angular[b];
        }
      }
      body_contact->advance(dt);
    }

    /* Back to the points. */
    threading::parallel_for(IndexRange(num), 256, [&](const IndexRange range) {
      for (const int i : range) {
        const float3 &f = fx[i];
        const float3 w[3] = {0.5f * (1.5f - f) * (1.5f - f),
                             0.75f - (f - 1.0f) * (f - 1.0f),
                             0.5f * (f - 0.5f) * (f - 0.5f)};
        float3 v(0.0f);
        float3x3 C = float3x3::zero();
        const int64_t base_index = index(base[i]);
        for (int a = 0; a < 3; a++) {
          for (int b = 0; b < 3; b++) {
            for (int c = 0; c < 3; c++) {
              const float weight = w[a].x * w[b].y * w[c].z;
              const float3 dpos = (float3(float(a), float(b), float(c)) - f) * dx;
              const float3 &gv = grid_velocity[base_index + a + b * stride_y + c * stride_z];
              v += gv * weight;
              C += outer(gv * weight, dpos);
            }
          }
        }
        C *= 4.0f * inv_dx * inv_dx;
        float3x3 F = (float3x3::identity() + C * dt) * p.F[i];
        float Jp = p.Jp[i];
        float strain = p.plastic_strain[i];
        if (!finite(F) || !finite(C) || !finite(v)) {
          /* Recover a broken point instead of spreading NaN through the grid. */
          F = float3x3::identity();
          C = float3x3::zero();
          v = float3(0.0f);
          Jp = 1.0f;
        }
        const float speed = math::length(v);
        if (speed > max_point_speed) {
          v *= max_point_speed / speed;
        }
        float3 x = p.x[i] + v * dt;
        const float point_friction = p.material[i].model == Model::Fluid ? 0.0f :
                                                                           s.collider_friction;
        if (collider) {
          float phi;
          float3 normal, surface_velocity;
          if (collider->query(x, 2.0f * dx, fraction, phi, normal, surface_velocity) &&
              phi < 0.0f && phi > -2.0f * dx)
          {
            x -= normal * phi;
            v = surface_velocity +
                contact(v - surface_velocity, normal, point_friction, s.sticky);
          }
        }
        if (body_contact) {
          int body;
          float phi;
          float3 normal, body_velocity;
          if (body_contact->query(x, 2.0f * dx, body, phi, normal, body_velocity) && phi < 0.0f &&
              phi > -2.0f * dx)
          {
            x -= normal * phi;
            v = body_velocity + contact(v - body_velocity, normal, point_friction, s.sticky);
          }
        }
        if (s.closed) {
          /* Only the position: the velocity into the wall is what gives the walls friction. */
          x = math::clamp(x, s.domain_min, s.domain_max);
        }
        else if (math::reduce_min(math::min(x - s.domain_min, s.domain_max - x)) < 0.0f) {
          p.keep[i] = false;
          x = math::clamp(x, s.domain_min, s.domain_max);
        }
        if (!finite(x)) {
          x = p.x[i];
        }
        plasticity(p.material[i], F, p.U[i], p.sigma[i], p.V[i], Jp, strain);
        p.x[i] = x;
        p.v[i] = v;
        p.C[i] = C;
        p.F[i] = F;
        p.Jp[i] = Jp;
        p.plastic_strain[i] = strain;
      }
    });
  }
  return substeps;
}

/** Adds the source points that are not where material already is. */
static void emit(GeometrySet &geometry_set, const PointCloud &source, const float separation)
{
  const PointCloud *existing = geometry_set.get_pointcloud();
  const Span<float3> source_positions = source.positions();
  Array<bool> add(source_positions.size(), true);
  if (existing && existing->totpoint > 0) {
    const float reach = separation * 0.75f;
    const PointHash hash(existing->positions(), reach);
    threading::parallel_for(source_positions.index_range(), 1024, [&](const IndexRange range) {
      for (const int i : range) {
        hash.foreach_in_radius(source_positions[i], reach, [&](const int, const float) {
          add[i] = false;
        });
      }
    });
  }
  IndexMaskMemory memory;
  const IndexMask selection = IndexMask::from_bools(add, memory);
  if (selection.is_empty()) {
    return;
  }
  PointCloud *added = bke::pointcloud_new_no_attributes(PointCloudType::Points, selection.size());
  bke::gather_attributes(source.attributes(),
                         AttrDomain::Point,
                         AttrDomain::Point,
                         {},
                         selection,
                         added->attributes_for_write());
  if (existing == nullptr || existing->totpoint == 0) {
    geometry_set.replace_pointcloud(added);
    return;
  }
  GeometrySet old_points = geometry_set;
  old_points.keep_only({GeometryComponent::Type::PointCloud});
  const std::array<GeometrySet, 2> pieces = {old_points, GeometrySet::from_pointcloud(added)};
  GeometrySet joined = geometry::join_geometries(Span<GeometrySet>(pieces.data(), 2), {});
  geometry_set.replace_pointcloud(joined.get_component_for_write<bke::PointCloudComponent>().release());
}

static void remove_points(GeometrySet &geometry_set, const Span<bool> keep)
{
  const PointCloud &points = *geometry_set.get_pointcloud();
  IndexMaskMemory memory;
  const IndexMask selection = IndexMask::from_bools(keep, memory);
  PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points, selection.size());
  bke::gather_attributes(points.attributes(),
                         AttrDomain::Point,
                         AttrDomain::Point,
                         {},
                         selection,
                         result->attributes_for_write());
  geometry_set.replace_pointcloud(result);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Points"_ustr);
  GeometrySet bodies_set = params.extract_input<GeometrySet>("Rigid Bodies"_ustr);
  const GeometrySet source_set = params.extract_input<GeometrySet>("Source"_ustr);
  const bool emit_enabled = params.extract_input<bool>("Emit"_ustr);
  const GeometrySet collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Collision Geometry"_ustr));
  const GeometrySet previous_collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Previous Collision Geometry"_ustr));

  Settings s;
  s.delta_time = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  s.separation = std::max(params.extract_input<float>("Particle Separation"_ustr), 0.001f);
  s.dx = s.separation * 2.0f;
  const float3 a = params.extract_input<float3>("Domain Min"_ustr);
  const float3 b = params.extract_input<float3>("Domain Max"_ustr);
  s.domain_min = math::min(a, b);
  s.domain_max = math::max(math::max(a, b), s.domain_min + float3(2.0f * s.dx));
  s.closed = params.extract_input<bool>("Closed Boundaries"_ustr);
  s.boundary_friction = std::max(params.extract_input<float>("Boundary Friction"_ustr), 0.0f);
  s.gravity = params.extract_input<float3>("Gravity"_ustr);
  s.collider_friction = std::max(params.extract_input<float>("Collider Friction"_ustr), 0.0f);
  s.sticky = params.extract_input<bool>("Sticky"_ustr);
  s.cfl = std::clamp(params.extract_input<float>("CFL Condition"_ustr), 0.05f, 1.0f);
  s.max_substeps = std::clamp(params.extract_input<int>("Max Substeps"_ustr), 1, 5000);
  s.min_substeps = std::clamp(params.extract_input<int>("Min Substeps"_ustr), 1, s.max_substeps);
  s.damping = std::max(params.extract_input<float>("Velocity Damping"_ustr), 0.0f);

  const float3 cells = math::ceil((s.domain_max - s.domain_min) / s.dx) + float3(5.0f);
  if (double(cells.x) * cells.y * cells.z > 64.0e6) {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("The domain has too many cells, make it smaller or increase the "
                                  "particle separation"));
    params.set_output("Points"_ustr, std::move(geometry_set));
    params.set_output("Rigid Bodies"_ustr, std::move(bodies_set));
    return;
  }
  if (geometry_set.has_instances()) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Only the top level point cloud is simulated"));
  }

  if (emit_enabled && s.delta_time > 0.0f) {
    if (const PointCloud *source = source_set.get_pointcloud()) {
      if (source->totpoint > 0) {
        emit(geometry_set, *source, s.separation);
      }
    }
  }

  Collider collider_data;
  const Collider *collider = nullptr;
  if (const Mesh *mesh = collision_set.get_mesh()) {
    if (mesh->faces_num > 0) {
      collider_data.mesh = mesh;
      collider_data.tree = &mesh->bvh_tris();
      collider_data.positions = mesh->vert_positions();
      collider_data.corner_verts = mesh->corner_verts();
      collider_data.tris = mesh->corner_tris();
      collider_data.frame_time = std::max(s.delta_time, 1.0e-6f);
      Bounds<float3> bounds = *bounds::min_max(collider_data.positions);
      if (const Mesh *previous = previous_collision_set.get_mesh()) {
        if (previous->verts_num == mesh->verts_num && previous != mesh) {
          collider_data.previous = previous->vert_positions();
          bounds = bounds::merge(bounds, *bounds::min_max(collider_data.previous));
          for (const int i : collider_data.positions.index_range()) {
            collider_data.max_speed = std::max(
                collider_data.max_speed,
                math::distance(collider_data.positions[i], collider_data.previous[i]) /
                    collider_data.frame_time);
          }
        }
        else if (previous->verts_num != mesh->verts_num) {
          params.error_message_add(
              NodeWarningType::Warning,
              TIP_("Previous Collision Geometry needs the same number of points, it is ignored"));
        }
      }
      collider_data.bounds = bounds;
      collider = &collider_data;
    }
  }

  PointCloud *pointcloud = geometry_set.get_pointcloud_for_write();
  if (pointcloud == nullptr || pointcloud->totpoint == 0 || s.delta_time <= 0.0f) {
    params.set_output("Points"_ustr, std::move(geometry_set));
    params.set_output("Rigid Bodies"_ustr, std::move(bodies_set));
    return;
  }
  const int num = pointcloud->totpoint;
  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  const auto read_float = [&](const StringRef name, const float fallback) {
    Array<float> values(num, fallback);
    if (const VArray<float> attribute = *attributes.lookup<float>(name, AttrDomain::Point)) {
      attribute.materialize(values);
    }
    return values;
  };
  const auto read_float3 = [&](const StringRef name, const float3 fallback) {
    Array<float3> values(num, fallback);
    if (const VArray<float3> attribute = *attributes.lookup<float3>(name, AttrDomain::Point)) {
      attribute.materialize(values);
    }
    return values;
  };

  /* Material; points without MPM Source attributes act as jelly. */
  const mpm::Material fallback = mpm::preset_material(mpm::Preset::Jelly);
  Array<int> model(num, int(fallback.model));
  if (const VArray<int> attribute = *attributes.lookup<int>("mpm_model", AttrDomain::Point)) {
    attribute.materialize(model);
  }
  const Array<float> density = read_float("density", fallback.density);
  const Array<float> stiffness = read_float("mpm_stiffness", fallback.stiffness);
  const Array<float> incompressibility = read_float("mpm_incompressibility",
                                                    fallback.incompressibility);
  const Array<float> friction_angle = read_float("mpm_friction_angle", fallback.friction_angle);
  const Array<float> cohesion = read_float("mpm_cohesion", fallback.cohesion);
  const Array<float> hardening = read_float("mpm_hardening", fallback.hardening);
  const Array<float> compression = read_float("mpm_critical_compression",
                                              fallback.critical_compression);
  const Array<float> stretch = read_float("mpm_critical_stretch", fallback.critical_stretch);
  const Array<float> yield = read_float("mpm_yield_stress", fallback.yield_stress);
  const Array<float> viscosity = read_float("viscosity", fallback.viscosity);
  const float rest_volume = s.separation * s.separation * s.separation;
  const Array<float> volume = read_float("mpm_volume", rest_volume);
  const Array<float3> F0 = read_float3("mpm_F0", float3(1, 0, 0));
  const Array<float3> F1 = read_float3("mpm_F1", float3(0, 1, 0));
  const Array<float3> F2 = read_float3("mpm_F2", float3(0, 0, 1));
  const Array<float3> C0 = read_float3("mpm_C0", float3(0.0f));
  const Array<float3> C1 = read_float3("mpm_C1", float3(0.0f));
  const Array<float3> C2 = read_float3("mpm_C2", float3(0.0f));

  bke::SpanAttributeWriter<float3> velocity = attributes.lookup_or_add_for_write_span<float3>(
      "velocity", AttrDomain::Point);
  bke::SpanAttributeWriter<float> Jp = attributes.lookup_or_add_for_write_span<float>(
      "mpm_Jp", AttrDomain::Point, bke::AttributeInitVArray(VArray<float>::from_single(1.0f, num)));
  bke::SpanAttributeWriter<float> plastic_strain = attributes.lookup_or_add_for_write_span<float>(
      "mpm_plastic_strain", AttrDomain::Point);

  Particles p;
  p.x = pointcloud->positions_for_write();
  p.v = velocity.span;
  p.Jp = Jp.span;
  p.plastic_strain = plastic_strain.span;
  p.F.reinitialize(num);
  p.C.reinitialize(num);
  p.U.reinitialize(num);
  p.V.reinitialize(num);
  p.sigma.reinitialize(num);
  p.mass.reinitialize(num);
  p.volume.reinitialize(num);
  p.material.reinitialize(num);
  p.keep = Array<bool>(num, true);
  threading::parallel_for(IndexRange(num), 1024, [&](const IndexRange range) {
    for (const int i : range) {
      PointMaterial &m = p.material[i];
      m.model = Model(std::clamp(model[i], 0, 4));
      mpm::lame(stiffness[i], incompressibility[i], m.mu, m.lambda);
      if (m.model == Model::Fluid) {
        m.lambda = std::max(incompressibility[i], 0.0f);
        m.mu = 0.0f;
      }
      if (m.mu <= 0.0f && m.model != Model::Fluid) {
        m.mu = 1.0f;
      }
      const float sin_phi = std::sin(std::clamp(friction_angle[i], 0.0f, 80.0f) * float(M_PI) /
                                     180.0f);
      m.alpha = std::sqrt(2.0f / 3.0f) * 2.0f * sin_phi / (3.0f - sin_phi);
      m.cohesion = std::clamp(cohesion[i], 0.0f, 0.2f);
      m.hardening = std::clamp(hardening[i], 0.0f, 50.0f);
      m.critical_compression = std::clamp(compression[i], 0.0f, 0.9f);
      m.critical_stretch = std::clamp(stretch[i], 0.0f, 5.0f);
      m.yield_strain = std::max(yield[i], 0.0f) / (2.0f * std::max(m.mu, 1.0f));
      m.viscosity = std::max(viscosity[i], 0.0f);
      p.volume[i] = volume[i] > 0.0f ? volume[i] : rest_volume;
      p.mass[i] = std::max(density[i], 1.0f) * p.volume[i];
      float3x3 F;
      F[0] = F0[i];
      F[1] = F1[i];
      F[2] = F2[i];
      if (!finite(F) || std::abs(math::determinant(F)) < 1.0e-6f) {
        F = float3x3::identity();
      }
      p.F[i] = F;
      float3x3 C;
      C[0] = C0[i];
      C[1] = C1[i];
      C[2] = C2[i];
      p.C[i] = finite(C) ? C : float3x3::zero();
      if (!finite(p.v[i])) {
        p.v[i] = float3(0.0f);
      }
      if (!finite(p.x[i])) {
        p.x[i] = s.domain_min;
        p.keep[i] = false;
      }
      if (!std::isfinite(p.Jp[i]) || p.Jp[i] <= 0.0f) {
        p.Jp[i] = 1.0f;
      }
      svd(p.F[i], p.U[i], p.sigma[i], p.V[i]);
    }
  });

  std::optional<rbd::BodySet> bodies = rbd::load_bodies(bodies_set);
  BodyContact body_contact;
  if (bodies && bodies->size() > 0) {
    body_contact.init(*bodies, s.delta_time);
  }
  const Array<float> strain_before(p.plastic_strain.as_span());
  bool softened = false;
  simulate(p, collider, body_contact.bodies ? &body_contact : nullptr, s, softened);
  if (bodies && bodies->size() > 0) {
    body_contact.finish();
    rbd::store_bodies(*bodies, bodies_set, s.delta_time);
  }
  if (softened) {
    params.error_message_add(NodeWarningType::Warning,
                             TIP_("Max Substeps was reached, the material was made softer to stay "
                                  "stable. Raise Max Substeps or the particle separation"));
  }

  const auto write_float3 = [&](const StringRef name, const auto &get) {
    bke::SpanAttributeWriter<float3> writer = attributes.lookup_or_add_for_write_only_span<float3>(
        name, AttrDomain::Point);
    threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        writer.span[i] = get(i);
      }
    });
    writer.finish();
  };
  write_float3("mpm_F0", [&](const int i) { return p.F[i][0]; });
  write_float3("mpm_F1", [&](const int i) { return p.F[i][1]; });
  write_float3("mpm_F2", [&](const int i) { return p.F[i][2]; });
  write_float3("mpm_C0", [&](const int i) { return p.C[i][0]; });
  write_float3("mpm_C1", [&](const int i) { return p.C[i][1]; });
  write_float3("mpm_C2", [&](const int i) { return p.C[i][2]; });
  {
    /* How fast each point is cracking, packing or yielding now, for debris and shading. */
    bke::SpanAttributeWriter<float> rate = attributes.lookup_or_add_for_write_only_span<float>(
        "mpm_strain_rate", AttrDomain::Point);
    threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        rate.span[i] = (p.plastic_strain[i] - strain_before[i]) / s.delta_time;
      }
    });
    rate.finish();
  }
  velocity.finish();
  Jp.finish();
  plastic_strain.finish();
  pointcloud->tag_positions_changed();

  bool any_removed = false;
  for (const bool k : p.keep) {
    any_removed |= !k;
  }
  if (any_removed) {
    remove_points(geometry_set, p.keep);
  }
  params.set_output("Points"_ustr, std::move(geometry_set));
  params.set_output("Rigid Bodies"_ustr, std::move(bodies_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeMPMSolver"_ustr);
  ntype.ui_name = "MPM Solver";
  ntype.ui_description =
      "Simulate snow, sand, soil, mud, water, jelly, rubber, metal and concrete with the "
      "Material Point Method by one time step. Use it inside a simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_solver_cc
