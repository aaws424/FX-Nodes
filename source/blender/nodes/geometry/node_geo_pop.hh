/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Per point controls shared by the POP force nodes, with Houdini's attribute names:
 * - `mass` (float): Forces accelerate heavier points less. Zero or less, the point is not moved.
 * - `stopped` (int): Points other than zero are not affected.
 * - `airresist` (float): Scales the air resistance of POP Wind.
 * - `drag` (float): Scales the drag of POP Drag.
 */

#include "BLI_array.hh"

#include "BKE_attribute.hh"

namespace blender::nodes::pop {

/**
 * How much a force changes each point's velocity: one over the mass, times an optional scale
 * attribute, and zero for stopped points. With `ignore_mass`, every point responds as if it
 * weighed one kilogram, which is what light points like cloth vertices of a few grams need.
 */
inline Array<float> point_response(const bke::AttributeAccessor attributes,
                                   const int size,
                                   const StringRef scale_name = {},
                                   const bool ignore_mass = false)
{
  const VArraySpan<float> mass = *attributes.lookup_or_default<float>(
      "mass", bke::AttrDomain::Point, 1.0f);
  const VArraySpan<int> stopped = *attributes.lookup_or_default<int>(
      "stopped", bke::AttrDomain::Point, 0);
  const VArraySpan<float> scale = scale_name.is_empty() ?
                                      VArraySpan<float>(VArray<float>::from_single(1.0f, size)) :
                                      *attributes.lookup_or_default<float>(
                                          scale_name, bke::AttrDomain::Point, 1.0f);
  Array<float> response(size);
  for (const int i : IndexRange(size)) {
    if (stopped[i] != 0 || !(mass[i] > 0.0f)) {
      response[i] = 0.0f;
    }
    else {
      response[i] = ignore_mass ? scale[i] : scale[i] / mass[i];
    }
  }
  return response;
}

}  // namespace blender::nodes::pop
