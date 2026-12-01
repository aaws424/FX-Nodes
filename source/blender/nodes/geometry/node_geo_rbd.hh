/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Shared code for the rigid body (RBD) nodes.
 *
 * Rigid bodies are instances. Each instance is one piece, with its mesh centered at its center of
 * mass and its transform holding the position and rotation. Collisions use spheres sampled on the
 * surface of each piece.
 *
 * Instance attributes:
 * - `velocity` (float3) and `angular_velocity` (float3, radians per second, world space).
 * - `rbd_mass` (float).
 * - `rbd_inv_inertia` (float4x4): Inverse inertia tensor in the piece's own space.
 * - `rbd_active` (bool): Inactive pieces do not move but others collide with them.
 * - `rbd_radius` (float): Radius of the collision spheres, half the sample spacing.
 */

#include <cmath>

#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_hash.hh"
#include "BLI_map.hh"
#include "BLI_mutex.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_bvh.hh"
#include "BKE_mesh.hh"

#include "BLI_task.hh"

namespace blender::nodes::rbd {

inline constexpr StringRef velocity_name = "velocity";
inline constexpr StringRef angular_velocity_name = "angular_velocity";
/* Houdini names, so pieces can be controlled per piece: a zero `active` or `mass` keeps a piece
 * fixed until it is set again, `friction` and `bounce` scale the solver's values. */
inline constexpr StringRef mass_name = "mass";
inline constexpr StringRef friction_name = "friction";
inline constexpr StringRef bounce_name = "bounce";
inline constexpr StringRef inv_inertia_name = "rbd_inv_inertia";
inline constexpr StringRef active_name = "active";
inline constexpr StringRef radius_name = "rbd_radius";

/**
 * Points on the surface of the mesh, about `spacing` apart: the vertices, points along the edges
 * and a grid inside each triangle. Each point is moved inwards by `inset` along the surface
 * normal, so collision spheres of that radius end at the surface and pieces that touch at the
 * start do not overlap. The same mesh and settings always give the same points.
 */
inline Vector<float3> sample_surface(const Mesh &mesh, const float spacing, const float inset)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<float3> vert_normals = mesh.vert_normals();
  const Span<int> corner_verts = mesh.corner_verts();
  Vector<float3> samples;
  for (const int i : positions.index_range()) {
    samples.append(positions[i] - vert_normals[i] * inset);
  }
  for (const int2 &edge : mesh.edges()) {
    const float3 &a = positions[edge[0]];
    const float3 &b = positions[edge[1]];
    const float3 normal = math::normalize(vert_normals[edge[0]] + vert_normals[edge[1]]);
    /* Capped, so a tiny or zero spacing cannot ask for billions of samples. */
    const int steps = int(std::min(std::ceil(math::distance(a, b) / std::max(spacing, 1.0e-6f)),
                                   128.0f));
    for (int k = 1; k < steps; k++) {
      samples.append(math::interpolate(a, b, float(k) / float(steps)) - normal * inset);
    }
  }
  for (const int3 &tri : mesh.corner_tris()) {
    const float3 &a = positions[corner_verts[tri[0]]];
    const float3 &b = positions[corner_verts[tri[1]]];
    const float3 &c = positions[corner_verts[tri[2]]];
    const float3 normal = math::normalize(math::cross(b - a, c - a));
    const float longest = std::max(
        {math::distance(a, b), math::distance(b, c), math::distance(c, a)});
    const int steps = int(std::min(std::ceil(longest / std::max(spacing, 1.0e-6f)), 128.0f));
    /* Interior points only; vertices and edges are already sampled. */
    for (int i = 1; i < steps; i++) {
      for (int j = 1; i + j < steps; j++) {
        const float u = float(i) / float(steps);
        const float v = float(j) / float(steps);
        samples.append(a * (1.0f - u - v) + b * u + c * v - normal * inset);
      }
    }
  }
  if (inset > 0.0f && !mesh.corner_tris().is_empty()) {
    /* Moving along the normal does not keep a full inset everywhere: near edges and corners a
     * sample ends up closer to a neighboring face, and where a piece is thinner than twice the
     * inset it comes out on the other side. Those samples would overlap a touching piece at the
     * start. They are removed rather than moved, which keeps the samples symmetric. */
    const bke::bvh::Tree &tree = mesh.bvh_tris();
    /* A ray that passes exactly through an edge or corner counts it twice, so the inside test
     * uses three unrelated directions and lets the majority decide. */
    static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                         math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                         math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
    Array<bool> keep(samples.size());
    threading::parallel_for(samples.index_range(), 512, [&](const IndexRange range) {
      for (const int i : range) {
        const float3 &sample = samples[i];
        keep[i] = false;
        if (tree.closest_point(sample, inset * 0.9f)) {
          /* Too close to some face. */
          continue;
        }
        int inside_votes = 0;
        for (const float3 &direction : directions) {
          int crossings = 0;
          tree.ray_intersect_all(bke::bvh::Ray(sample, direction),
                                 [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
          inside_votes += crossings % 2;
        }
        keep[i] = inside_votes >= 2;
      }
    });
    Vector<float3> kept;
    for (const int i : samples.index_range()) {
      if (keep[i]) {
        kept.append(samples[i]);
      }
    }
    return kept;
  }
  return samples;
}

/**
 * Same as #sample_surface, but remembers the result. Rigid pieces keep the same mesh from frame
 * to frame, so their samples are only computed once. The cache is keyed by the mesh's position
 * data, which is shared between frames as long as the mesh does not change.
 */
inline Span<float3> cached_sample_surface(const Mesh &mesh, const float spacing, const float inset)
{
  struct Key {
    const void *positions;
    int verts_num;
    int corners_num;
    float spacing;
    float inset;
    float3 first_position;

    uint64_t hash() const
    {
      return get_default_hash(positions, verts_num, corners_num, spacing, inset);
    }
    bool operator==(const Key &other) const
    {
      return positions == other.positions && verts_num == other.verts_num &&
             corners_num == other.corners_num && spacing == other.spacing &&
             inset == other.inset && first_position == other.first_position;
    }
  };
  static Mutex mutex;
  static Map<Key, std::unique_ptr<Vector<float3>>> cache;
  const Span<float3> positions = mesh.vert_positions();
  const Key key{positions.data(),
                mesh.verts_num,
                mesh.corners_num,
                spacing,
                inset,
                positions.is_empty() ? float3(0.0f) : positions[0]};
  {
    std::scoped_lock lock(mutex);
    if (const std::unique_ptr<Vector<float3>> *found = cache.lookup_ptr(key)) {
      return **found;
    }
  }
  std::unique_ptr<Vector<float3>> samples = std::make_unique<Vector<float3>>(
      sample_surface(mesh, spacing, inset));
  std::scoped_lock lock(mutex);
  /* Keep memory bounded; a full cache starts over. */
  if (cache.size() > 20000) {
    cache.clear();
  }
  return *cache.lookup_or_add(key, std::move(samples));
}

/** Volume enclosed by the mesh, zero or negative for open or inside out meshes. */
inline float mesh_volume(const Mesh &mesh)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  float volume = 0.0f;
  for (const int3 &tri : mesh.corner_tris()) {
    volume += math::dot(positions[corner_verts[tri[0]]],
                        math::cross(positions[corner_verts[tri[1]]],
                                    positions[corner_verts[tri[2]]])) /
              6.0f;
  }
  return volume;
}

}  // namespace blender::nodes::rbd
