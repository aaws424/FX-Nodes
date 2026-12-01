/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Shared code for the FLIP nodes.
 */

#include "BLI_bounds.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_bvh.hh"
#include "BKE_mesh.hh"

namespace blender::nodes::flip {

/**
 * Points inside a closed mesh, on a grid with the separation as spacing, each moved randomly by
 * up to `jitter` times the separation. Returns nothing when there would be more than
 * `max_points`.
 */
inline std::optional<Vector<float3>> fill_mesh(const Mesh &mesh,
                                               const float separation,
                                               const float jitter,
                                               const int seed,
                                               const int64_t max_points = 50'000'000)
{
  if (mesh.faces_num == 0) {
    return Vector<float3>();
  }
  const Bounds<float3> bounds = *bounds::min_max(mesh.vert_positions());
  const int3 counts = math::max(int3(math::ceil((bounds.max - bounds.min) / separation)),
                                int3(1));
  if (int64_t(counts.x) * counts.y * counts.z > max_points) {
    return std::nullopt;
  }
  /* Inside when rays in most of three directions cross the surface an odd number of times; a
   * single ray can count an edge twice. */
  const bke::bvh::Tree &tree = mesh.bvh_tris();
  static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                       math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                       math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
  const auto inside = [&](const float3 &p) {
    int votes = 0;
    for (const float3 &direction : directions) {
      int crossings = 0;
      tree.ray_intersect_all(bke::bvh::Ray(p, direction),
                             [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
      votes += crossings % 2;
    }
    return votes >= 2;
  };
  threading::EnumerableThreadSpecific<Vector<float3>> thread_points;
  threading::parallel_for(IndexRange(counts.z), 1, [&](const IndexRange range) {
    Vector<float3> &points = thread_points.local();
    for (const int z : range) {
      for (const int y : IndexRange(counts.y)) {
        for (const int x : IndexRange(counts.x)) {
          const float3 cell{float(x), float(y), float(z)};
          const float3 random = noise::hash_float_to_float3(cell + float3(float(seed) * 7.31f)) -
                                float3(0.5f);
          const float3 p = bounds.min + (cell + float3(0.5f) + random * jitter) * separation;
          if (inside(p)) {
            points.append(p);
          }
        }
      }
    }
  });
  Vector<float3> result;
  for (Vector<float3> &points : thread_points) {
    result.extend(points);
  }
  return result;
}

}  // namespace blender::nodes::flip
