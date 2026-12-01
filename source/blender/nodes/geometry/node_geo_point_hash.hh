/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * A spatial hash over points for fixed radius neighbor queries. Space is divided into cubic cells
 * that are at least as large as the query radius, so a query only has to look at the cell of the
 * query position and the 26 cells around it.
 */

#include <algorithm>
#include <cmath>

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_utildefines.hh"

namespace blender::nodes {

class PointHash {
 private:
  float inverse_cell_size_;
  uint32_t table_mask_;
  Array<int> offset_data_;
  Array<int> index_data_;
  OffsetIndices<int> buckets_;
  /* Point data in bucket order, so a bucket is contiguous in memory. */
  Array<float3> sorted_positions_;
  Array<int3> sorted_cells_;
  Array<int> sorted_indices_;

  static uint32_t hash_cell(const int3 &cell)
  {
    /* Blocks of 4x4x4 cells use consecutive buckets, which keeps neighboring cells close in
     * memory. */
    uint32_t hash = uint32_t(cell.x >> 2) * 0x8da6b343u;
    hash ^= uint32_t(cell.y >> 2) * 0xd8163841u;
    hash ^= uint32_t(cell.z >> 2) * 0xcb1ab31fu;
    hash ^= hash >> 16;
    hash *= 0x7feb352du;
    hash ^= hash >> 15;
    return (hash << 6) | uint32_t(cell.x & 3) | (uint32_t(cell.y & 3) << 2) |
           (uint32_t(cell.z & 3) << 4);
  }

  static int coordinate(const float value, const float inverse_cell_size)
  {
    /* Clamp so that adding neighbor offsets cannot overflow. The negated test also catches NaN. */
    const float limit = 1.0e9f;
    const float scaled = std::floor(value * inverse_cell_size);
    if (!(scaled > -limit)) {
      return int(-limit);
    }
    return int(std::min(scaled, limit));
  }

 public:
  /** \param cell_size: Must be at least the largest radius used in queries. */
  PointHash(const Span<float3> positions, const float cell_size)
  {
    const int points_num = positions.size();
    inverse_cell_size_ = 1.0f / std::max(cell_size, 1.0e-6f);
    const int table_size = int(power_of_2_max(int64_t(std::max(points_num, 32)) * 2));
    table_mask_ = uint32_t(table_size - 1);

    Array<int3> cells(points_num);
    Array<int> bucket_of_point(points_num);
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        cells[i] = this->cell_of(positions[i]);
        bucket_of_point[i] = int(hash_cell(cells[i]) & table_mask_);
      }
    });
    const GroupedSpan<int> grouped = offset_indices::build_groups_from_indices(
        bucket_of_point, table_size, offset_data_, index_data_);
    buckets_ = grouped.offsets;

    sorted_positions_.reinitialize(points_num);
    sorted_cells_.reinitialize(points_num);
    sorted_indices_.reinitialize(points_num);
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        const int index = grouped.data[i];
        sorted_positions_[i] = positions[index];
        sorted_cells_[i] = cells[index];
        sorted_indices_[i] = index;
      }
    });
  }

  int3 cell_of(const float3 &position) const
  {
    return int3(coordinate(position.x, inverse_cell_size_),
                coordinate(position.y, inverse_cell_size_),
                coordinate(position.z, inverse_cell_size_));
  }

  /** Point indices in bucket order. Processing points in this order is more cache friendly. */
  Span<int> indices_in_hash_order() const
  {
    return sorted_indices_;
  }

  /**
   * Call `fn(index, distance_squared)` for every point closer than `radius` to `position`, which
   * must not be larger than the cell size.
   */
  template<typename Fn>
  void foreach_in_radius(const float3 &position, const float radius, const Fn &fn) const
  {
    const float radius_sq = radius * radius;
    const int3 center = this->cell_of(position);
    for (int z = -1; z <= 1; z++) {
      for (int y = -1; y <= 1; y++) {
        for (int x = -1; x <= 1; x++) {
          const int3 cell = center + int3(x, y, z);
          for (const int i : buckets_[hash_cell(cell) & table_mask_]) {
            /* Different cells can share a bucket. */
            if (sorted_cells_[i] != cell) {
              continue;
            }
            const float distance_sq = math::distance_squared(position, sorted_positions_[i]);
            if (distance_sq < radius_sq) {
              fn(sorted_indices_[i], distance_sq);
            }
          }
        }
      }
    }
  }
};

}  // namespace blender::nodes
