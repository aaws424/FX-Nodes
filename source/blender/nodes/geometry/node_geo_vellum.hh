/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Shared code for the Vellum nodes.
 *
 * Constraints are stored on a mesh as edges with attributes. Edges that are not constraints have a
 * type of zero. Bend and strut constraints are added as extra loose edges.
 *
 * Attribute names follow Houdini's Vellum where there is one, so the simulation can be controlled
 * per point and per constraint by changing them, also inside the simulation zone.
 *
 * Edge (constraint) attributes:
 * - `vellum_type` (int): #ConstraintType.
 * - `restlength` (float): Rest length. Plasticity changes it.
 * - `stiffness` (float): Stiffness, the inverse of the XPBD compliance. Zero disables it.
 * - `compressionstiffness` (float): Stiffness when shorter than the rest length.
 * - `dampingratio` (float): Removes motion along the constraint, 0 to 1.
 * - `breaktype` (int): #BreakType.
 * - `breakthreshold` (float): Break threshold, its meaning depends on the break type. Zero or less
 *   never breaks.
 * - `broken` (bool): Broken constraints are ignored. Written by the solver, and can be set.
 * - `stress` (float): Force the constraint carries, in newtons. Written by the solver.
 * - `plasticthreshold`, `plasticrate`, `plastichardening` (float): Plasticity: stretched or
 *   compressed beyond the threshold (a fraction of the rest length), the rest length flows towards
 *   the current length at the rate (per second) and the stiffness grows by the hardening.
 *
 * Point attributes:
 * - `mass` (float): Mass in kilograms. Zero keeps the point still, like a pin, until it gets a
 *   mass again.
 * - `stopped` (int): Points other than zero are not moved by the solver.
 * - `vellum_pin` (bool): Pinned points are not moved by the solver, but follow the pin target.
 * - `pscale` (float): Collision radius.
 * - `friction` (float): Scales the solver's friction for the point.
 * - `velocity` (float3): Velocity, read and written by the solver.
 * - `vellum_piece` (int): Connected piece, used by pressure, shape match and glue.
 * - `vellum_pressure` (float): Pressure stiffness of the piece. Zero disables it.
 * - `vellum_pressure_scale` (float): Target volume as a factor of the rest volume.
 * - `vellum_rest_volume` (float): Rest volume of the piece.
 * - `vellum_shape` (float): Shape match stiffness, 0 to 1. Zero disables it.
 * - `vellum_rest_position` (float3): Rest position for shape matching.
 */

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_set.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_customdata.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_runtime.hh"

#include <optional>

namespace blender::nodes::vellum {

enum class ConstraintType : int8_t {
  None = 0,
  Stretch = 1,
  Bend = 2,
  Strut = 3,
  Glue = 4,
};

inline constexpr StringRef type_name = "vellum_type";
inline constexpr StringRef rest_name = "restlength";
inline constexpr StringRef stiffness_name = "stiffness";
inline constexpr StringRef compression_name = "compressionstiffness";
inline constexpr StringRef damping_name = "dampingratio";
inline constexpr StringRef break_type_name = "breaktype";
inline constexpr StringRef break_name = "breakthreshold";
inline constexpr StringRef broken_name = "broken";
inline constexpr StringRef stress_name = "stress";
inline constexpr StringRef plastic_threshold_name = "plasticthreshold";
inline constexpr StringRef plastic_rate_name = "plasticrate";
inline constexpr StringRef plastic_hardening_name = "plastichardening";
inline constexpr StringRef pin_name = "vellum_pin";
inline constexpr StringRef stopped_name = "stopped";
inline constexpr StringRef friction_name = "friction";
inline constexpr StringRef radius_name = "pscale";
inline constexpr StringRef mass_name = "mass";
/** Grain cohesion, 0 to 1: touching grains pull back together within the attraction range. */
inline constexpr StringRef attraction_name = "attraction";
/**
 * How much a point overlapped its neighbors at the start, 0 to 1, as in Houdini. Self collisions
 * use a radius smaller by this much, so overlapping grains do not explode apart; it only ever
 * goes down, as the points separate.
 */
inline constexpr StringRef overlap_name = "overlap_self";
/** How far apart, as a fraction of the two radii, attraction still pulls. */
inline constexpr StringRef attraction_range_name = "attractionrange";
inline constexpr StringRef velocity_name = "velocity";
inline constexpr StringRef piece_name = "vellum_piece";
inline constexpr StringRef pressure_name = "vellum_pressure";
inline constexpr StringRef pressure_scale_name = "vellum_pressure_scale";
inline constexpr StringRef rest_volume_name = "vellum_rest_volume";
inline constexpr StringRef shape_name = "vellum_shape";
inline constexpr StringRef rest_position_name = "vellum_rest_position";
/** Tetrahedral soft bodies: four corner faces that are tetrahedra with a volume constraint. */
inline constexpr StringRef tet_name = "vellum_tet";
inline constexpr StringRef tet_rest_volume_name = "vellum_tet_rest_volume";
inline constexpr StringRef tet_shear_name = "vellum_tet_shear";
inline constexpr StringRef tet_bulk_name = "vellum_tet_bulk";
/** Columns of the inverse of the rest edge matrix of each tetrahedron. */
inline constexpr StringRef tet_inv_rest_names[3] = {
    "vellum_tet_inv_rest_0", "vellum_tet_inv_rest_1", "vellum_tet_inv_rest_2"};
/** Shape matching group: points with the same group of zero or more are one rigid shape, else
 * the connected piece is. */
inline constexpr StringRef shape_group_name = "vellum_shape_group";

/** Which shape each point belongs to: its group, or else its connected piece. */
inline Array<int> shape_keys(const Mesh &mesh, const Span<int> pieces, const int pieces_num)
{
  const VArraySpan<int> groups = *mesh.attributes().lookup_or_default<int>(
      shape_group_name, bke::AttrDomain::Point, -1);
  Array<int> keys(mesh.verts_num);
  for (const int i : keys.index_range()) {
    keys[i] = groups[i] >= 0 ? pieces_num + groups[i] : pieces[i];
  }
  return keys;
}

/** Edge attributes of constraints, removed by Vellum Unpack. */
inline constexpr StringRef constraint_attribute_names[] = {"restlength",
                                                          "stiffness",
                                                          "compressionstiffness",
                                                          "dampingratio",
                                                          "breaktype",
                                                          "breakthreshold",
                                                          "broken",
                                                          "stress",
                                                          "plasticthreshold",
                                                          "plasticrate",
                                                          "plastichardening"};

/** When a constraint breaks, as in Houdini's Vellum. */
enum BreakType : int {
  BREAK_NONE = 0,
  /** Longer than the threshold times the rest length. */
  BREAK_STRETCH_RATIO = 1,
  /** Stretched or compressed by more than the threshold distance. */
  BREAK_STRETCH_DISTANCE = 2,
  /** Carrying a force larger than the threshold, in newtons. */
  BREAK_STRETCH_STRESS = 3,
};

/** Constraint settings besides stiffness and breaking threshold, the same for all edges. */
struct ConstraintOptions {
  BreakType break_type = BREAK_STRETCH_RATIO;
  /** Factor of the stiffness used when compressed. */
  float compression_scale = 1.0f;
  float damping_ratio = 0.0f;
  float plastic_threshold = 0.0f;
  float plastic_rate = 0.0f;
  float plastic_hardening = 0.0f;
};

/**
 * Create the mass attribute with one kilogram per point when it does not exist yet, so points the
 * constraint nodes do not select keep moving. Points joined in later without a mass get zero and
 * stay still, as in Houdini.
 */
inline void ensure_mass(Mesh &mesh)
{
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  if (attributes.contains(mass_name)) {
    return;
  }
  bke::SpanAttributeWriter<float> mass = attributes.lookup_or_add_for_write_only_span<float>(
      mass_name, bke::AttrDomain::Point);
  mass.span.fill(1.0f);
  mass.finish();
}

/** Break threshold of an edge from its points: the weaker one, where zero or less never breaks. */
inline float edge_break_threshold(const float a, const float b)
{
  if (a <= 0.0f || b <= 0.0f) {
    /* Both points must be breakable, so breakable glue next to unbreakable glue holds. */
    return 0.0f;
  }
  return std::min(a, b);
}

/**
 * Connected pieces of a mesh, from its edges. Bend, strut and glue constraints do not connect
 * pieces, so joined or glued objects stay separate pieces. Returns the number of pieces.
 */
inline int find_pieces(const Mesh &mesh, MutableSpan<int> r_piece)
{
  const VArraySpan<int> types = *mesh.attributes().lookup_or_default<int>(
      type_name, bke::AttrDomain::Edge, 0);
  Array<int> parent(mesh.verts_num);
  for (const int i : parent.index_range()) {
    parent[i] = i;
  }
  const auto find = [&](int i) {
    while (parent[i] != i) {
      parent[i] = parent[parent[i]];
      i = parent[i];
    }
    return i;
  };
  const Span<int2> edges = mesh.edges();
  for (const int i : edges.index_range()) {
    if (types[i] > int(ConstraintType::Stretch)) {
      continue;
    }
    const int a = find(edges[i][0]);
    const int b = find(edges[i][1]);
    if (a != b) {
      parent[std::max(a, b)] = std::min(a, b);
    }
  }
  Array<int> piece_of_root(mesh.verts_num, -1);
  int pieces_num = 0;
  for (const int i : parent.index_range()) {
    const int root = find(i);
    if (piece_of_root[root] == -1) {
      piece_of_root[root] = pieces_num++;
    }
    r_piece[i] = piece_of_root[root];
  }
  return pieces_num;
}

/**
 * Find and store the pieces of the mesh. They are found again every time, because joining meshes
 * would otherwise give different pieces the same number.
 */
inline Array<int> ensure_pieces(Mesh &mesh)
{
  Array<int> pieces(mesh.verts_num);
  find_pieces(mesh, pieces);
  bke::SpanAttributeWriter<int> writer =
      mesh.attributes_for_write().lookup_or_add_for_write_only_span<int>(piece_name,
                                                                         bke::AttrDomain::Point);
  writer.span.copy_from(pieces);
  writer.finish();
  return pieces;
}

/** Settings of one Vellum Solver step. */
struct SolverSettings {
  float delta_time = 1.0f / 24.0f;
  int substeps = 5;
  int iterations = 10;
  float3 gravity = float3(0.0f, 0.0f, -9.81f);
  float damping = 0.0f;
  float friction = 0.5f;
  bool self_collisions = true;
  int collision_passes = 3;
  bool ground = false;
  float ground_height = 0.0f;
};

/** Advance the mesh by one time step. Implemented in the Vellum Solver node. */
void solve_step(Mesh &mesh,
                const Mesh *collider,
                std::optional<Span<float3>> pin_target,
                const SolverSettings &settings,
                Span<float3> previous_collider_positions = {});

/** Signed volume enclosed by the triangles of each piece. */
inline Array<float> piece_volumes(const Span<float3> positions,
                                  const Span<int> corner_verts,
                                  const Span<int3> corner_tris,
                                  const Span<int> pieces,
                                  const int pieces_num)
{
  Array<float> volumes(pieces_num, 0.0f);
  for (const int3 &tri : corner_tris) {
    const int a = corner_verts[tri[0]];
    const int b = corner_verts[tri[1]];
    const int c = corner_verts[tri[2]];
    volumes[pieces[a]] += math::dot(positions[a], math::cross(positions[b], positions[c])) / 6.0f;
  }
  return volumes;
}

inline int2 ordered(const int2 &edge)
{
  return int2(std::min(edge[0], edge[1]), std::max(edge[0], edge[1]));
}

/** Remove duplicates, self loops and pairs that are already edges of the mesh. */
inline Vector<int2> filter_new_pairs(const Mesh &mesh, Span<int2> pairs)
{
  Set<int2> seen;
  for (const int2 &edge : mesh.edges()) {
    seen.add(ordered(edge));
  }
  Vector<int2> result;
  for (const int2 &pair : pairs) {
    if (pair[0] != pair[1] && seen.add(ordered(pair))) {
      result.append(ordered(pair));
    }
  }
  return result;
}

/** Append loose edges to the mesh. Returns the range of the new edges. */
inline IndexRange append_edges(Mesh &mesh, const Span<int2> new_edges)
{
  const int old_edges_num = mesh.edges_num;
  const IndexRange new_range(old_edges_num, new_edges.size());
  if (new_edges.is_empty()) {
    return new_range;
  }
  if (old_edges_num == 0) {
    mesh.attributes_for_write().add(
        ".edge_verts", bke::AttrDomain::Edge, bke::AttrType::Int32_2D, bke::AttributeInitConstruct());
  }
  mesh.edges_num += new_edges.size();
  CustomData_realloc(&mesh.edge_data, old_edges_num, mesh.edges_num);
  mesh.attribute_storage.wrap().resize(bke::AttrDomain::Edge, mesh.edges_num);
  bke::fill_attribute_range_default(mesh.attributes_for_write(),
                                    bke::AttrDomain::Edge,
                                    bke::AttributeFilter::default_filter(),
                                    new_range);
  mesh.edges_for_write().slice(new_range).copy_from(new_edges);
  BKE_mesh_runtime_clear_cache(&mesh);
  return new_range;
}

/**
 * Make the given edges constraints of one type. The rest length is the current length.
 * `point_stiffness` and `point_break` are per point: an edge uses the average stiffness of its
 * points and the weaker break threshold, see #edge_break_threshold.
 */
inline void set_constraints(Mesh &mesh,
                            const Span<int> edge_indices,
                            const ConstraintType type,
                            const Span<float> point_stiffness,
                            const Span<float> point_break,
                            const ConstraintOptions &options = {})
{
  ensure_mass(mesh);
  const Span<float3> positions = mesh.vert_positions();
  const Span<int2> edges = mesh.edges();
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const auto float_writer = [&](const StringRef name) {
    return attributes.lookup_or_add_for_write_span<float>(name, bke::AttrDomain::Edge);
  };
  bke::SpanAttributeWriter<int> types = attributes.lookup_or_add_for_write_span<int>(
      type_name, bke::AttrDomain::Edge);
  bke::SpanAttributeWriter<int> break_types = attributes.lookup_or_add_for_write_span<int>(
      break_type_name, bke::AttrDomain::Edge);
  bke::SpanAttributeWriter<float> rest = float_writer(rest_name);
  bke::SpanAttributeWriter<float> stiffnesses = float_writer(stiffness_name);
  bke::SpanAttributeWriter<float> compression = float_writer(compression_name);
  bke::SpanAttributeWriter<float> damping = float_writer(damping_name);
  bke::SpanAttributeWriter<float> breaks = float_writer(break_name);
  bke::SpanAttributeWriter<float> plastic_threshold = float_writer(plastic_threshold_name);
  bke::SpanAttributeWriter<float> plastic_rate = float_writer(plastic_rate_name);
  bke::SpanAttributeWriter<float> plastic_hardening = float_writer(plastic_hardening_name);
  bke::SpanAttributeWriter<bool> broken = attributes.lookup_or_add_for_write_span<bool>(
      broken_name, bke::AttrDomain::Edge);
  threading::parallel_for(edge_indices.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : edge_indices.slice(range)) {
      const int2 edge = edges[i];
      types.span[i] = int(type);
      rest.span[i] = math::distance(positions[edge[0]], positions[edge[1]]);
      const float stiffness = std::max(
          0.5f * (point_stiffness[edge[0]] + point_stiffness[edge[1]]), 0.0f);
      stiffnesses.span[i] = stiffness;
      compression.span[i] = stiffness * options.compression_scale;
      damping.span[i] = options.damping_ratio;
      breaks.span[i] = options.break_type == BREAK_NONE ?
                           0.0f :
                           edge_break_threshold(point_break[edge[0]], point_break[edge[1]]);
      break_types.span[i] = int(options.break_type);
      plastic_threshold.span[i] = options.plastic_threshold;
      plastic_rate.span[i] = options.plastic_rate;
      plastic_hardening.span[i] = options.plastic_hardening;
      broken.span[i] = false;
    }
  });
  for (bke::SpanAttributeWriter<float> *writer : {&rest,
                                                   &stiffnesses,
                                                   &compression,
                                                   &damping,
                                                   &breaks,
                                                   &plastic_threshold,
                                                   &plastic_rate,
                                                   &plastic_hardening})
  {
    writer->finish();
  }
  types.finish();
  break_types.finish();
  broken.finish();
}

/** The same stiffness for every point. */
inline void set_constraints(Mesh &mesh,
                            const Span<int> edge_indices,
                            const ConstraintType type,
                            const float stiffness,
                            const Span<float> point_break,
                            const ConstraintOptions &options = {})
{
  set_constraints(mesh,
                  edge_indices,
                  type,
                  Array<float>(mesh.verts_num, stiffness).as_span(),
                  point_break,
                  options);
}

/** Store the collision radius of the selected points. */
inline void set_radius(Mesh &mesh, const IndexMask &selection, const Span<float> radii)
{
  ensure_mass(mesh);
  bke::SpanAttributeWriter<float> radius =
      mesh.attributes_for_write().lookup_or_add_for_write_span<float>(radius_name,
                                                                      bke::AttrDomain::Point);
  selection.foreach_index([&](const int i) { radius.span[i] = radii[i]; });
  radius.finish();
}

/**
 * Color constraints so that constraints of the same color share no point. Each color can be
 * solved in parallel. Constraints that do not fit in 64 colors get color 64 and must be solved
 * one at a time.
 */
inline GroupedSpan<int> color_constraints(const Span<int2> constraints,
                                          const int points_num,
                                          Array<int> &r_offsets,
                                          Array<int> &r_indices)
{
  Array<int> colors(constraints.size());
  Array<uint64_t> used(points_num, 0);
  int colors_num = 0;
  for (const int i : constraints.index_range()) {
    const int2 c = constraints[i];
    const uint64_t taken = used[c[0]] | used[c[1]];
    int color = 64;
    if (taken != ~uint64_t(0)) {
      color = 0;
      while (taken & (uint64_t(1) << color)) {
        color++;
      }
      used[c[0]] |= uint64_t(1) << color;
      used[c[1]] |= uint64_t(1) << color;
    }
    colors[i] = color;
    colors_num = std::max(colors_num, color + 1);
  }
  return offset_indices::build_groups_from_indices(colors, colors_num, r_offsets, r_indices);
}

/**
 * Blend the rest state towards a target shape: rest lengths of constraints, rest positions for
 * shape matching and rest volumes for pressure. `target` has a position for every point, for
 * example the current positions. Constraints change when both of their points are selected.
 */
inline void blend_rest_state(Mesh &mesh,
                             const Span<float3> target,
                             const Span<bool> selected,
                             const float blend)
{
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const Span<int2> edges = mesh.edges();
  const VArraySpan<int> types = *attributes.lookup_or_default<int>(
      type_name, bke::AttrDomain::Edge, 0);
  if (bke::SpanAttributeWriter<float> rest = attributes.lookup_for_write_span<float>(rest_name)) {
    threading::parallel_for(edges.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        const int2 e = edges[i];
        if (types[i] != 0 && selected[e[0]] && selected[e[1]]) {
          const float length = math::distance(target[e[0]], target[e[1]]);
          rest.span[i] = math::interpolate(rest.span[i], length, blend);
        }
      }
    });
    rest.finish();
  }
  if (bke::SpanAttributeWriter<float3> rest_position = attributes.lookup_for_write_span<float3>(
          rest_position_name))
  {
    for (const int i : target.index_range()) {
      if (selected[i]) {
        rest_position.span[i] = math::interpolate(rest_position.span[i], target[i], blend);
      }
    }
    rest_position.finish();
  }
  if (bke::SpanAttributeWriter<float> rest_volume = attributes.lookup_for_write_span<float>(
          rest_volume_name))
  {
    Array<int> pieces(mesh.verts_num);
    const int pieces_num = find_pieces(mesh, pieces);
    const Array<float> volumes = piece_volumes(
        target, mesh.corner_verts(), mesh.corner_tris(), pieces, pieces_num);
    for (const int i : target.index_range()) {
      if (selected[i]) {
        rest_volume.span[i] = math::interpolate(rest_volume.span[i], volumes[pieces[i]], blend);
      }
    }
    rest_volume.finish();
  }
}

}  // namespace blender::nodes::vellum
