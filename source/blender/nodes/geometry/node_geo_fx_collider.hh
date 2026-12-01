/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup nodes
 *
 * Collision geometry for the FX solvers.
 */

#include "BKE_geometry_set.hh"

#include "GEO_realize_instances.hh"

namespace blender::nodes::fx {

/**
 * The solvers collide with a mesh. Instances, from a Collection Info node for example, are made
 * real first, so they collide too instead of being ignored.
 */
inline bke::GeometrySet collision_geometry(bke::GeometrySet set)
{
  if (!set.has_instances()) {
    return set;
  }
  set.keep_only({bke::GeometryComponent::Type::Mesh, bke::GeometryComponent::Type::Instance});
  geometry::RealizeInstancesOptions options;
  options.realize_instance_attributes = false;
  return geometry::realize_instances(std::move(set), options).geometry;
}

}  // namespace blender::nodes::fx
