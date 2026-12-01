/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * FLIP Solver: advances liquid particles by one time step. Use it inside a simulation zone with
 * the zone's Delta Time, on particles from FLIP Source.
 *
 * Fluid Implicit Particle method (Zhu and Bridson 2005, after Brackbill's FLIP):
 * 1. Particle velocities, densities and viscosities are splatted to a staggered (MAC) grid
 *    inside the domain box.
 * 2. Gravity is added, then viscosity diffuses the velocity (implicitly, by red-black
 *    Gauss-Seidel), using each particle's viscosity, so thick and thin liquid can mix. A very
 *    high viscosity acts like a solid, which is how parts of an object melt.
 * 3. A pressure solve (preconditioned conjugate gradient) makes the velocity divergence free, or
 *    as divergent as the particles' divergence asks for, weighted by their density.
 * 4. Particles get the change of the grid velocity (FLIP), blended with the grid velocity itself
 *    (PIC) for stability, and move through the grid velocity. Isolated droplets fly freely.
 * 5. Surface tension pulls neighboring particles together, and particles closer than the
 *    separation are pushed apart, which keeps the liquid from losing volume.
 * The number of substeps follows the speed of the fluid. Viscosity, density and divergence are
 * fields evaluated on the particles every frame, so they can be painted, masked or animated.
 *
 * A Source mesh emits fluid continuously: every frame its inside is filled with particles, except
 * where there already are particles.
 *
 * Very viscous liquid cannot change shape: connected regions of it are moved by their best
 * fitting rigid motion, fully so at extreme viscosity, so it stands still or falls as a solid.
 *
 * Options: APIC velocity transfer keeps swirls (each particle stores how velocity changes around
 * it); reseeding keeps the particle count per cell even inside the liquid; sticky collisions
 * make liquid cling to colliders; an animated collider with its previous frame pushes and
 * carries the liquid.
 *
 * Written attributes: `velocity`, `age`, `vorticity` and `acceleration`, the last two for
 * whitewater and shading, and `apic_cx`, `apic_cy`, `apic_cz` with APIC.
 */

#include "BLI_array.hh"
#include "BLI_array_utils.hh"
#include "BLI_bounds.hh"
#include "BLI_index_mask.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_flip.hh"
#include "node_geo_point_hash.hh"
#include "node_geo_rbd_coupling.hh"
#include "node_geo_fx_collider.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_flip_solver_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Fluid particles, for example from FLIP Source");
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  b.add_input<decl::Geometry>("Rigid Bodies"_ustr)
      .supported_type(GeometryComponent::Type::Instance)
      .description("Rigid bodies from the RBD Solver. They push the liquid, and the liquid pushes "
                   "them back: light bodies float, heavy ones sink, and the flow carries them");
  b.add_output<decl::Geometry>("Rigid Bodies"_ustr)
      .propagate_all_geometry()
      .align_with_previous()
      .description("The rigid bodies with the liquid's push added to their velocities. Connect "
                   "them to the RBD Solver for the next frame");
  {
    auto &p = b.add_panel("Container"_ustr);
    p.add_input<decl::Float>("Particle Separation"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Distance between particles, the same as in FLIP Source. The grid cells are "
                     "twice this size");
    p.add_input<decl::Vector>("Domain Min"_ustr)
        .default_value(float3(-1.0f, -1.0f, 0.0f))
        .subtype(PROP_TRANSLATION)
        .description("Lower corner of the box the fluid lives in");
    p.add_input<decl::Vector>("Domain Max"_ustr)
        .default_value(float3(1.0f, 1.0f, 2.0f))
        .subtype(PROP_TRANSLATION)
        .description("Upper corner of the box the fluid lives in");
    p.add_input<decl::Bool>("Closed Boundaries"_ustr)
        .default_value(true)
        .description("The domain sides and top are walls. When off they are open: fluid flows out "
                     "and is removed. The floor is always closed");
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
  }
  {
    auto &p = b.add_panel("Sources"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Source"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Closed mesh that keeps emitting fluid every frame, filling its inside where "
                     "there is no fluid yet. Use Object Info in relative space");
    p.add_input<decl::Vector>("Source Velocity"_ustr)
        .subtype(PROP_VELOCITY)
        .description("Velocity of the emitted fluid");
    p.add_input<decl::Bool>("Emit"_ustr)
        .default_value(true)
        .description("Turn emission on or off, for example to stop it after some frames");
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Closed mesh the fluid flows around. Use Object Info in relative space");
    p.add_input<decl::Geometry>("Previous Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("The collision geometry of the previous frame, to make an animated collider "
                     "push and carry the liquid. Pass the collider through the simulation zone and "
                     "connect its value from the Simulation Input");
    p.add_input<decl::Float>("Stickiness"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .description("How much liquid near a collider takes on the collider's velocity, so it "
                     "clings to it. A field, so it can be masked. A `stick` point attribute is used instead where it exists");
    p.add_input<decl::Float>("Stick Distance"_ustr)
        .default_value(0.05f)
        .min(0.0f)
        .subtype(PROP_DISTANCE)
        .description("Liquid closer than this to a collider sticks to it");
    p.add_input<decl::Bool>("Slip on Collision"_ustr)
        .default_value(false)
        .description("Viscous fluid slides along walls and colliders instead of sticking to them");
  }
  {
    auto &p = b.add_panel("Viscosity"_ustr).default_closed(true);
    p.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description("Thickness of each particle's liquid, in square meters per second, times the "
                     "Viscosity Scale. 0 is water, about 0.01 is honey, 10 or more acts like a "
                     "solid. Lower it with a field, for example from a heat source, to melt. A `viscosity` point attribute is used instead where it exists");
    p.add_input<decl::Float>("Viscosity Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .description("Multiplies the viscosity of all particles");
    p.add_input<decl::Int>("Viscosity Iterations"_ustr)
        .default_value(30)
        .min(1)
        .max(1000)
        .description("Iterations of the viscosity solve. Very viscous fluid needs more");
  }
  {
    auto &p = b.add_panel("Density"_ustr).default_closed(true);
    p.add_input<decl::Float>("Density"_ustr)
        .default_value(1.0f)
        .min(0.001f)
        .evaluated_geometry_field()
        .description("Relative density of each particle. Heavier liquid sinks below lighter "
                     "liquid. A `density` point attribute, in kg/m^3, is used instead where it exists");
    p.add_input<decl::Float>("Divergence"_ustr)
        .default_value(0.0f)
        .evaluated_geometry_field()
        .description("Makes the liquid expand (positive) or contract (negative), per second. A `divergence` point attribute is used instead where it exists");
  }
  {
    auto &p = b.add_panel("Surface Tension"_ustr).default_closed(true);
    p.add_input<decl::Float>("Surface Tension"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Pulls the liquid together into round drops and smooth blobs");
  }
  {
    auto &p = b.add_panel("Velocity Transfer"_ustr).default_closed(true);
    p.add_input<decl::Bool>("APIC"_ustr)
        .default_value(false)
        .description("Velocity transfer that keeps swirls and rotation (swirly), instead of the "
                     "FLIP Ratio blend (splashy)");
    p.add_input<decl::Float>("FLIP Ratio"_ustr)
        .default_value(0.95f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Higher values keep more splashy detail, lower values are smoother and more "
                     "damped");
  }
  {
    auto &p = b.add_panel("Particle Separation"_ustr).default_closed(true);
    p.add_input<decl::Bool>("Particle Separation Enabled"_ustr)
        .default_value(true)
        .description("Push apart particles that come too close, to keep the volume");
    p.add_input<decl::Float>("Separation Rate"_ustr)
        .default_value(0.25f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How much of an overlap is removed per iteration");
    p.add_input<decl::Int>("Separation Iterations"_ustr).default_value(1).min(1).max(20);
  }
  {
    auto &p = b.add_panel("Reseeding"_ustr).default_closed(true);
    p.add_input<decl::Bool>("Reseed"_ustr)
        .default_value(true)
        .description("Add particles where the liquid became sparse and remove them where it is "
                     "crowded, inside the liquid");
    p.add_input<decl::Int>("Particles Per Cell"_ustr)
        .default_value(8)
        .min(1)
        .max(64)
        .description("Target number of particles in each grid cell inside the liquid");
    p.add_input<decl::Float>("Birth Threshold"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Cells with fewer particles than this fraction of the target get new ones");
    p.add_input<decl::Float>("Death Threshold"_ustr)
        .default_value(2.0f)
        .min(1.0f)
        .description("Cells with more particles than this times the target lose some");
  }
  {
    auto &p = b.add_panel("Droplets"_ustr).default_closed(true);
    p.add_input<decl::Bool>("Detect Droplets"_ustr)
        .default_value(true)
        .description("Isolated particles fly freely with gravity instead of following the grid, "
                     "which keeps spray and drops from being smeared");
    p.add_input<decl::Int>("Droplet Neighbors"_ustr)
        .default_value(3)
        .min(0)
        .description("Particles with fewer neighbors than this are droplets");
  }
  {
    auto &p = b.add_panel("Solver"_ustr).default_closed(true);
    p.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(8)
        .min(1)
        .max(100)
        .description("Fast fluid takes more substeps, up to this number");
    p.add_input<decl::Float>("CFL Condition"_ustr)
        .default_value(1.0f)
        .min(0.1f)
        .max(10.0f)
        .description("How many grid cells the fastest particle may move per substep. Lower is "
                     "more accurate and slower");
    p.add_input<decl::Int>("Pressure Iterations"_ustr)
        .default_value(200)
        .min(1)
        .max(10000)
        .description("Iterations of the pressure solve. More keep the volume better");
    p.add_input<decl::Float>("Volume Correction"_ustr)
        .default_value(0.2f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Spread out particles that crowd together, so the liquid keeps its volume. "
                     "The pressure solve alone keeps each cell's flow balanced but lets particles "
                     "pack tighter over time, slowly losing volume");
  }
}

enum CellType : uint8_t {
  Air = 0,
  Fluid = 1,
  Solid = 2,
};

/** A staggered grid: pressure in cell centers, each velocity component on its cell faces. */
struct Grid {
  int3 n;
  float dx;
  float3 origin;

  int cells_num() const
  {
    return n.x * n.y * n.z;
  }
  int cell(const int x, const int y, const int z) const
  {
    return (z * n.y + y) * n.x + x;
  }
  bool in_grid(const int3 &c) const
  {
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < n.x && c.y < n.y && c.z < n.z;
  }
  /** Face grid dimensions of a velocity component. */
  int3 face_dims(const int axis) const
  {
    int3 d = n;
    d[axis] += 1;
    return d;
  }
  static int face(const int3 &d, const int x, const int y, const int z)
  {
    return (z * d.y + y) * d.x + x;
  }
};

using FaceField = std::array<Array<float>, 3>;

struct Settings {
  float delta_time;
  float separation;
  float3 domain_min;
  float3 domain_max;
  bool closed;
  float3 gravity;
  float viscosity_scale;
  bool slip;
  int viscosity_iterations;
  float surface_tension;
  float flip_ratio;
  int max_substeps;
  float cfl;
  int pressure_iterations;
  float volume_correction;
  bool separation_enabled;
  float separation_rate;
  int separation_iterations;
  bool detect_droplets;
  int droplet_neighbors;
  bool apic;
  float stick_distance;
};

/** What is outside the grid: walls, except open sides when the boundaries are not closed. */
static bool outside_is_solid(const Grid &grid, const int3 &c, const bool closed)
{
  if (closed) {
    return true;
  }
  /* The floor is always closed. */
  return c.z < 0 && c.x >= 0 && c.y >= 0 && c.x < grid.n.x && c.y < grid.n.y;
}

/** Trilinear sample of one velocity component at a world position. */
static float sample_component(const Grid &grid,
                              const Span<float> field,
                              const int axis,
                              const float3 &position)
{
  const int3 d = grid.face_dims(axis);
  float3 offset(0.5f);
  offset[axis] = 0.0f;
  const float3 g = (position - grid.origin) / grid.dx - offset;
  const int3 base = int3(math::floor(g));
  const float3 f = g - float3(base);
  float result = 0.0f;
  for (int k = 0; k < 2; k++) {
    for (int j = 0; j < 2; j++) {
      for (int i = 0; i < 2; i++) {
        const int x = std::clamp(base.x + i, 0, d.x - 1);
        const int y = std::clamp(base.y + j, 0, d.y - 1);
        const int z = std::clamp(base.z + k, 0, d.z - 1);
        const float w = (i ? f.x : 1.0f - f.x) * (j ? f.y : 1.0f - f.y) * (k ? f.z : 1.0f - f.z);
        result += w * field[Grid::face(d, x, y, z)];
      }
    }
  }
  return result;
}

static float3 sample_velocity(const Grid &grid, const FaceField &velocity, const float3 &position)
{
  return float3(sample_component(grid, velocity[0], 0, position),
                sample_component(grid, velocity[1], 1, position),
                sample_component(grid, velocity[2], 2, position));
}

/**
 * Gradient of one velocity component at a position: the sum of the face values times the gradient
 * of their trilinear weights. Used by APIC to keep how velocity changes around a particle.
 */
static float3 sample_component_gradient(const Grid &grid,
                                        const Span<float> field,
                                        const int axis,
                                        const float3 &position)
{
  const int3 d = grid.face_dims(axis);
  float3 offset(0.5f);
  offset[axis] = 0.0f;
  const float3 g = (position - grid.origin) / grid.dx - offset;
  const int3 base = int3(math::floor(g));
  const float3 f = g - float3(base);
  float3 gradient(0.0f);
  for (int k = 0; k < 2; k++) {
    for (int j = 0; j < 2; j++) {
      for (int i = 0; i < 2; i++) {
        const int x = std::clamp(base.x + i, 0, d.x - 1);
        const int y = std::clamp(base.y + j, 0, d.y - 1);
        const int z = std::clamp(base.z + k, 0, d.z - 1);
        const float wx = i ? f.x : 1.0f - f.x;
        const float wy = j ? f.y : 1.0f - f.y;
        const float wz = k ? f.z : 1.0f - f.z;
        const float3 dw((i ? 1.0f : -1.0f) * wy * wz,
                        (j ? 1.0f : -1.0f) * wx * wz,
                        (k ? 1.0f : -1.0f) * wx * wy);
        gradient += dw * field[Grid::face(d, x, y, z)];
      }
    }
  }
  return gradient / grid.dx;
}

/** Curl of the grid velocity at a position, by central differences. */
static float3 sample_vorticity(const Grid &grid, const FaceField &velocity, const float3 &p)
{
  const float h = grid.dx * 0.5f;
  const auto d = [&](const int component, const int axis) {
    float3 offset(0.0f);
    offset[axis] = h;
    return (sample_component(grid, velocity[component], component, p + offset) -
            sample_component(grid, velocity[component], component, p - offset)) /
           (2.0f * h);
  };
  return float3(d(2, 1) - d(1, 2), d(0, 2) - d(2, 0), d(1, 0) - d(0, 1));
}

static float dot(const Span<float> a, const Span<float> b)
{
  return threading::parallel_reduce(
      a.index_range(),
      8192,
      0.0f,
      [&](const IndexRange range, float sum) {
        for (const int i : range) {
          sum += a[i] * b[i];
        }
        return sum;
      },
      std::plus<float>());
}

static const int3 neighbor_offsets[6] = {
    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

/** The face between a cell and its neighbor in direction `k` of #neighbor_offsets. */
static int face_between(const Grid &grid, const int3 &cell, const int k, int &r_axis)
{
  r_axis = k / 2;
  int3 face = cell;
  if (k % 2 == 1) {
    face[r_axis] += 1;
  }
  return Grid::face(grid.face_dims(r_axis), face.x, face.y, face.z);
}

/**
 * Make the velocity divergence free on fluid cells, or as divergent as asked for. With p scaled by
 * dt / dx, the update is u -= (p(right) - p(left)) / density(face), and the equation per fluid
 * cell is the sum over non-solid neighbors (p_cell - p_neighbor) / density(face) =
 * -divergence * dx + target divergence * dx, with p = 0 in air.
 */
static void project(const Grid &grid,
                    const Span<uint8_t> types,
                    const FaceField &inv_density,
                    const Span<float> target_divergence,
                    FaceField &velocity,
                    const Settings &settings,
                    MutableSpan<float> r_pressure = {},
                    const Span<float> warm_start = {})
{
  Vector<int> fluid_cells;
  Array<int> index_of_cell(grid.cells_num(), -1);
  for (const int cell : IndexRange(grid.cells_num())) {
    if (types[cell] == Fluid) {
      index_of_cell[cell] = fluid_cells.size();
      fluid_cells.append(cell);
    }
  }
  const int unknowns = fluid_cells.size();
  if (unknowns == 0) {
    return;
  }
  const auto cell_coord = [&](const int cell) {
    return int3(cell % grid.n.x, (cell / grid.n.x) % grid.n.y, cell / (grid.n.x * grid.n.y));
  };
  /* Neighbor kind: solid, air (p = 0) or a fluid unknown. */
  const auto neighbor = [&](const int3 &c, int &r_unknown) -> uint8_t {
    if (!grid.in_grid(c)) {
      r_unknown = -1;
      return outside_is_solid(grid, c, settings.closed) ? Solid : Air;
    }
    const int cell = grid.cell(c.x, c.y, c.z);
    r_unknown = index_of_cell[cell];
    return types[cell];
  };

  Array<float> rhs(unknowns);
  Array<float> diagonal(unknowns);
  threading::parallel_for(IndexRange(unknowns), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const int3 c = cell_coord(fluid_cells[i]);
      float outflow = 0.0f;
      for (const int axis : IndexRange(3)) {
        const int3 d = grid.face_dims(axis);
        int3 hi = c;
        hi[axis] += 1;
        outflow += velocity[axis][Grid::face(d, hi.x, hi.y, hi.z)] -
                   velocity[axis][Grid::face(d, c.x, c.y, c.z)];
      }
      rhs[i] = -outflow + target_divergence[fluid_cells[i]] * grid.dx;
      float diag = 0.0f;
      for (const int k : IndexRange(6)) {
        int unknown;
        if (neighbor(c + neighbor_offsets[k], unknown) != Solid) {
          int axis;
          diag += inv_density[axis = k / 2][face_between(grid, c, k, axis)];
        }
      }
      diagonal[i] = diag;
    }
  });

  /* Neighbor unknowns and face weights, looked up once: -1 for air and solid, weight 0 for
   * solid. */
  Array<int> neighbor_unknown(unknowns * 6);
  Array<float> neighbor_weight(unknowns * 6);
  Array<bool> red(unknowns);
  threading::parallel_for(IndexRange(unknowns), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const int3 c = cell_coord(fluid_cells[i]);
      red[i] = ((c.x + c.y + c.z) & 1) == 0;
      for (const int k : IndexRange(6)) {
        int unknown;
        const uint8_t kind = neighbor(c + neighbor_offsets[k], unknown);
        int axis;
        neighbor_weight[i * 6 + k] = kind == Solid ?
                                         0.0f :
                                         inv_density[axis = k / 2]
                                                    [face_between(grid, c, k, axis)];
        neighbor_unknown[i * 6 + k] = kind == Fluid ? unknown : -1;
      }
    }
  });

  const auto apply = [&](const Span<float> p, MutableSpan<float> result) {
    threading::parallel_for(IndexRange(unknowns), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        float sum = diagonal[i] * p[i];
        for (const int k : IndexRange(6)) {
          const int j = neighbor_unknown[i * 6 + k];
          if (j >= 0) {
            sum -= neighbor_weight[i * 6 + k] * p[j];
          }
        }
        result[i] = sum;
      }
    });
  };

  /* Start from the pressure of the previous substep, which is usually close. */
  Array<float> p(unknowns, 0.0f);
  bool warm = false;
  if (!warm_start.is_empty()) {
    for (const int i : IndexRange(unknowns)) {
      p[i] = warm_start[fluid_cells[i]];
      warm |= p[i] != 0.0f;
    }
  }
  Array<float> r(rhs);
  Array<float> z(unknowns);
  Array<float> s(unknowns);
  Array<float> As(unknowns);
  if (warm) {
    apply(p, As);
    threading::parallel_for(IndexRange(unknowns), 8192, [&](const IndexRange range) {
      for (const int i : range) {
        r[i] = rhs[i] - As[i];
      }
    });
  }
  /* Preconditioner: symmetric Gauss-Seidel in red-black order (red, black, red), which converges
   * in far fewer iterations than the diagonal alone and stays parallel. */
  const auto sweep = [&](const bool color) {
    threading::parallel_for(IndexRange(unknowns), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (red[i] != color || diagonal[i] <= 0.0f) {
          continue;
        }
        float sum = r[i];
        for (const int k : IndexRange(6)) {
          const int j = neighbor_unknown[i * 6 + k];
          if (j >= 0) {
            sum += neighbor_weight[i * 6 + k] * z[j];
          }
        }
        z[i] = sum / diagonal[i];
      }
    });
  };
  const auto precondition = [&]() {
    z.fill(0.0f);
    sweep(true);
    sweep(false);
    sweep(true);
  };
  precondition();
  s.as_mutable_span().copy_from(z);
  float rz = dot(r, z);
  const float tolerance = 1.0e-5f * std::max(1.0f, std::sqrt(dot(rhs, rhs)));
  for ([[maybe_unused]] const int iteration : IndexRange(settings.pressure_iterations)) {
    if (std::sqrt(dot(r, r)) < tolerance) {
      break;
    }
    apply(s, As);
    const float sAs = dot(s, As);
    if (sAs == 0.0f) {
      break;
    }
    const float alpha = rz / sAs;
    threading::parallel_for(IndexRange(unknowns), 8192, [&](const IndexRange range) {
      for (const int i : range) {
        p[i] += alpha * s[i];
        r[i] -= alpha * As[i];
      }
    });
    precondition();
    const float rz_new = dot(r, z);
    const float beta = rz_new / rz;
    rz = rz_new;
    threading::parallel_for(IndexRange(unknowns), 8192, [&](const IndexRange range) {
      for (const int i : range) {
        s[i] = z[i] + beta * s[i];
      }
    });
  }

  if (!r_pressure.is_empty()) {
    r_pressure.fill(0.0f);
    for (const int i : IndexRange(unknowns)) {
      r_pressure[fluid_cells[i]] = p[i];
    }
  }
  /* Subtract the pressure gradient from faces next to fluid. */
  const auto pressure = [&](const int3 &c) {
    if (!grid.in_grid(c)) {
      return 0.0f;
    }
    const int cell = grid.cell(c.x, c.y, c.z);
    return types[cell] == Fluid ? p[index_of_cell[cell]] : 0.0f;
  };
  const auto kind = [&](const int3 &c) -> uint8_t {
    if (!grid.in_grid(c)) {
      return outside_is_solid(grid, c, settings.closed) ? Solid : Air;
    }
    return types[grid.cell(c.x, c.y, c.z)];
  };
  for (const int axis : IndexRange(3)) {
    const int3 d = grid.face_dims(axis);
    threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (const int y : IndexRange(d.y)) {
          for (const int x : IndexRange(d.x)) {
            const int3 hi(x, y, z);
            int3 lo = hi;
            lo[axis] -= 1;
            const uint8_t a = kind(lo);
            const uint8_t b = kind(hi);
            if (a == Solid || b == Solid || (a != Fluid && b != Fluid)) {
              continue;
            }
            const int face = Grid::face(d, x, y, z);
            velocity[axis][face] -= (pressure(hi) - pressure(lo)) * inv_density[axis][face];
          }
        }
      }
    });
  }
}

/** Velocity into walls and solid cells is removed. */
static void enforce_boundaries(const Grid &grid,
                               const Span<uint8_t> types,
                               FaceField &velocity,
                               const bool closed,
                               const FaceField *solid_velocity = nullptr)
{
  for (const int axis : IndexRange(3)) {
    const int3 d = grid.face_dims(axis);
    threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (const int y : IndexRange(d.y)) {
          for (const int x : IndexRange(d.x)) {
            const int3 hi(x, y, z);
            int3 lo = hi;
            lo[axis] -= 1;
            bool wall = false;
            bool collider = false;
            if (!grid.in_grid(lo)) {
              wall = outside_is_solid(grid, lo, closed);
            }
            else if (!grid.in_grid(hi)) {
              wall = outside_is_solid(grid, hi, closed);
            }
            else {
              collider = types[grid.cell(lo.x, lo.y, lo.z)] == Solid ||
                         types[grid.cell(hi.x, hi.y, hi.z)] == Solid;
            }
            const int face = Grid::face(d, x, y, z);
            if (wall) {
              velocity[axis][face] = 0.0f;
            }
            else if (collider) {
              /* A moving collider moves the liquid next to it. */
              velocity[axis][face] = solid_velocity ? (*solid_velocity)[axis][face] : 0.0f;
            }
          }
        }
      }
    });
  }
}

/**
 * Faces next to fluid have velocities; give the others the average of their known neighbors, a
 * few layers out, so particles near the surface interpolate sensible values.
 */
static void extrapolate(const Grid &grid, const Span<uint8_t> types, FaceField &velocity)
{
  for (const int axis : IndexRange(3)) {
    const int3 d = grid.face_dims(axis);
    Array<bool> known(velocity[axis].size(), false);
    for (const int z : IndexRange(d.z)) {
      for (const int y : IndexRange(d.y)) {
        for (const int x : IndexRange(d.x)) {
          int3 lo(x, y, z);
          lo[axis] -= 1;
          const int3 hi(x, y, z);
          const bool lo_fluid = grid.in_grid(lo) && types[grid.cell(lo.x, lo.y, lo.z)] == Fluid;
          const bool hi_fluid = grid.in_grid(hi) && types[grid.cell(hi.x, hi.y, hi.z)] == Fluid;
          known[Grid::face(d, x, y, z)] = lo_fluid || hi_fluid;
        }
      }
    }
    for ([[maybe_unused]] const int layer : IndexRange(3)) {
      Array<float> next(velocity[axis]);
      Array<bool> next_known(known);
      threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
        for (const int z : range) {
          for (const int y : IndexRange(d.y)) {
            for (const int x : IndexRange(d.x)) {
              const int face = Grid::face(d, x, y, z);
              if (known[face]) {
                continue;
              }
              float sum = 0.0f;
              int count = 0;
              for (const int3 &o : neighbor_offsets) {
                const int3 c(x + o.x, y + o.y, z + o.z);
                if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= d.x || c.y >= d.y || c.z >= d.z) {
                  continue;
                }
                const int other = Grid::face(d, c.x, c.y, c.z);
                if (known[other]) {
                  sum += velocity[axis][other];
                  count++;
                }
              }
              if (count > 0) {
                next[face] = sum / float(count);
                next_known[face] = true;
              }
            }
          }
        }
      });
      velocity[axis] = std::move(next);
      known = std::move(next_known);
    }
  }
}

/**
 * Implicit viscosity: solve (1 - dt * nu * laplacian) u_new = u per velocity component, with
 * red-black Gauss-Seidel, on the faces next to fluid. Neighbors:
 * - Fluid faces couple with their viscosity.
 * - Air faces are left out: the free surface has no drag.
 * - Wall and solid faces have zero velocity and hold the fluid (no slip), or are left out when
 *   the fluid slips along collisions.
 */
static void apply_viscosity(const Grid &grid,
                            const Span<uint8_t> types,
                            const Span<float> cell_viscosity,
                            const float dt,
                            FaceField &velocity,
                            const Settings &settings)
{
  const float scale = dt / (grid.dx * grid.dx);
  enum FaceKind : uint8_t { AirFace = 0, FluidFace = 1, WallFace = 2 };
  for (const int axis : IndexRange(3)) {
    const int3 d = grid.face_dims(axis);
    const int faces_num = d.x * d.y * d.z;
    Array<uint8_t> kind(faces_num);
    Array<float> nu(faces_num, 0.0f);
    threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (const int y : IndexRange(d.y)) {
          for (const int x : IndexRange(d.x)) {
            int3 lo(x, y, z);
            lo[axis] -= 1;
            const int3 hi(x, y, z);
            const bool lo_in = grid.in_grid(lo);
            const bool hi_in = grid.in_grid(hi);
            const uint8_t lo_type = lo_in ? types[grid.cell(lo.x, lo.y, lo.z)] :
                                            (outside_is_solid(grid, lo, settings.closed) ? Solid :
                                                                                         Air);
            const uint8_t hi_type = hi_in ? types[grid.cell(hi.x, hi.y, hi.z)] :
                                            (outside_is_solid(grid, hi, settings.closed) ? Solid :
                                                                                         Air);
            const int face = Grid::face(d, x, y, z);
            if (lo_type == Solid || hi_type == Solid) {
              kind[face] = WallFace;
            }
            else if (lo_type == Fluid || hi_type == Fluid) {
              kind[face] = FluidFace;
              nu[face] = std::max(lo_type == Fluid ? cell_viscosity[grid.cell(lo.x, lo.y, lo.z)] :
                                                     0.0f,
                                  hi_type == Fluid ? cell_viscosity[grid.cell(hi.x, hi.y, hi.z)] :
                                                     0.0f);
            }
            else {
              kind[face] = AirFace;
            }
          }
        }
      }
    });
    const Array<float> source(velocity[axis]);
    MutableSpan<float> u = velocity[axis];
    for ([[maybe_unused]] const int iteration : IndexRange(settings.viscosity_iterations)) {
      for (const int color : IndexRange(2)) {
        threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
          for (const int z : range) {
            for (const int y : IndexRange(d.y)) {
              for (int x = (y + z + color) % 2; x < d.x; x += 2) {
                const int face = Grid::face(d, x, y, z);
                if (kind[face] != FluidFace || nu[face] <= 0.0f) {
                  continue;
                }
                /* The viscosity between two faces is the harmonic mean of theirs, so where thick
                 * liquid meets thin liquid the coupling is weak, like in a real interface. With
                 * the face's own viscosity, thick liquid copied the noisy motion of thin liquid
                 * next to it and jittered. */
                float sum = 0.0f;
                float weight = 0.0f;
                for (const int3 &o : neighbor_offsets) {
                  const int3 c(x + o.x, y + o.y, z + o.z);
                  const bool inside = c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < d.x &&
                                      c.y < d.y && c.z < d.z;
                  const int other = inside ? Grid::face(d, c.x, c.y, c.z) : -1;
                  const uint8_t neighbor_kind = inside ? kind[other] : uint8_t(WallFace);
                  if (neighbor_kind == FluidFace) {
                    const float a = nu[face];
                    const float b = nu[other];
                    const float between = (a + b) > 0.0f ? 2.0f * a * b / (a + b) : 0.0f;
                    sum += between * u[other];
                    weight += between;
                  }
                  else if (neighbor_kind == WallFace && !settings.slip) {
                    /* Zero velocity on the wall. */
                    weight += nu[face];
                  }
                }
                u[face] = (source[face] + scale * sum) / (1.0f + scale * weight);
              }
            }
          }
        });
      }
    }
  }
}

/**
 * Infinite viscosity means no change of shape, only rigid motion. Viscous particles that touch
 * form regions; each region's velocities are fitted with one movement plus one rotation, and
 * every particle moves toward that fit by `rigidity`, which grows with its viscosity. This removes
 * the slow creep a viscosity solve alone leaves at extreme viscosities.
 */
static void rigidify(MutableSpan<float3> positions,
                     MutableSpan<float3> velocities,
                     const Span<float3> start_positions,
                     const Span<float> rigidity,
                     const float separation,
                     const float dt,
                     const float3 &lower,
                     const float3 &upper,
                     const bool closed)
{
  Vector<int> viscous;
  for (const int i : rigidity.index_range()) {
    if (rigidity[i] > 0.01f) {
      viscous.append(i);
    }
  }
  if (viscous.size() < 4) {
    return;
  }
  /* Regions of touching viscous particles. */
  Array<float3> viscous_positions(viscous.size());
  for (const int k : viscous.index_range()) {
    viscous_positions[k] = positions[viscous[k]];
  }
  const float reach = separation * 1.5f;
  const PointHash hash(viscous_positions, reach);
  Array<int> parent(viscous.size());
  for (const int k : parent.index_range()) {
    parent[k] = k;
  }
  const auto find = [&](int k) {
    while (parent[k] != k) {
      parent[k] = parent[parent[k]];
      k = parent[k];
    }
    return k;
  };
  for (const int k : viscous.index_range()) {
    hash.foreach_in_radius(viscous_positions[k], reach, [&](const int j, const float /*d*/) {
      const int a = find(k);
      const int b = find(j);
      if (a != b) {
        parent[std::max(a, b)] = std::min(a, b);
      }
    });
  }
  Map<int, Vector<int>> regions;
  for (const int k : viscous.index_range()) {
    regions.lookup_or_add_default(find(k)).append(viscous[k]);
  }
  /* Fit each region with a movement and a rotation. */
  Vector<Vector<int>> region_list;
  for (Vector<int> &members : regions.values()) {
    if (members.size() >= 4) {
      region_list.append(std::move(members));
    }
  }
  threading::parallel_for(region_list.index_range(), 1, [&](const IndexRange range) {
    for (const int region : range) {
      const Span<int> members = region_list[region];
      float3 center(0.0f);
      float3 mean_velocity(0.0f);
      for (const int i : members) {
        center += positions[i];
        mean_velocity += velocities[i];
      }
      center /= float(members.size());
      mean_velocity /= float(members.size());
      float3 angular_momentum(0.0f);
      float3x3 inertia = float3x3::zero();
      for (const int i : members) {
        const float3 r = positions[i] - center;
        angular_momentum += math::cross(r, velocities[i] - mean_velocity);
        const float r_sq = math::length_squared(r);
        for (const int col : IndexRange(3)) {
          for (const int row : IndexRange(3)) {
            inertia[col][row] += (col == row ? r_sq : 0.0f) - r[col] * r[row];
          }
        }
      }
      for (const int axis : IndexRange(3)) {
        inertia[axis][axis] += separation * separation * 0.1f * float(members.size());
      }
      const float3 omega = math::invert(inertia) * angular_momentum;
      for (const int i : members) {
        const float3 rigid = mean_velocity + math::cross(omega, positions[i] - center);
        velocities[i] = math::interpolate(velocities[i], rigid, rigidity[i]);
        positions[i] = math::interpolate(
            positions[i], start_positions[i] + velocities[i] * dt, rigidity[i]);
      }
      /* A rigid region is stopped by the floor and walls as a whole: move it out together and
       * remove its velocity into them, instead of squashing the particles that touch them. */
      float3 shift(0.0f);
      for (const int axis : IndexRange(3)) {
        const bool wall = closed || axis == 2;
        float below = 0.0f;
        float above = 0.0f;
        for (const int i : members) {
          below = std::max(below, lower[axis] - positions[i][axis]);
          if (closed) {
            above = std::max(above, positions[i][axis] - upper[axis]);
          }
        }
        if (wall && below > 0.0f) {
          shift[axis] = below;
        }
        else if (closed && above > 0.0f) {
          shift[axis] = -above;
        }
      }
      if (math::length_squared(shift) > 0.0f) {
        for (const int i : members) {
          positions[i] += shift * rigidity[i];
          for (const int axis : IndexRange(3)) {
            if (shift[axis] > 0.0f) {
              velocities[i][axis] = std::max(velocities[i][axis], 0.0f);
            }
            else if (shift[axis] < 0.0f) {
              velocities[i][axis] = std::min(velocities[i][axis], 0.0f);
            }
          }
        }
      }
    }
  });
}

/** The body each grid cell's center is inside of, or -1. */
static Array<int> mark_bodies(const Grid &grid,
                              const rbd::BodySet &bodies,
                              const float t,
                              const float delta_time)
{
  Array<int> body_of_cell(grid.cells_num(), -1);
  static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                       math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                       math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
  for (const int b : IndexRange(bodies.size())) {
    const Mesh *mesh = bodies.meshes[b];
    if (mesh == nullptr) {
      continue;
    }
    const float4x4 transform = bodies.transform(b, t, delta_time);
    const float4x4 inverse = math::invert(transform);
    const float r = bodies.bounding_radius[b];
    const int3 lo = math::max(
        int3(math::floor((transform.location() - r - grid.origin) / grid.dx)), int3(0));
    const int3 hi = math::min(
        int3(math::floor((transform.location() + r - grid.origin) / grid.dx)), grid.n - 1);
    if (math::reduce_min(hi - lo) < 0) {
      continue;
    }
    const bke::bvh::Tree &tree = mesh->bvh_tris();
    threading::parallel_for(IndexRange(lo.z, hi.z - lo.z + 1), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (int y = lo.y; y <= hi.y; y++) {
          for (int x = lo.x; x <= hi.x; x++) {
            const float3 center = grid.origin + (float3(x, y, z) + 0.5f) * grid.dx;
            const float3 local = math::transform_point(inverse, center);
            if (math::length_squared(local) > r * r) {
              continue;
            }
            int votes = 0;
            for (const float3 &direction : directions) {
              int crossings = 0;
              tree.ray_intersect_all(bke::bvh::Ray(local, direction),
                                     [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
              votes += crossings % 2;
            }
            if (votes >= 2) {
              body_of_cell[grid.cell(x, y, z)] = b;
            }
          }
        }
      }
    });
  }
  return body_of_cell;
}

/**
 * The liquid's pressure on the body's surface pushes it: buoyancy, and being carried by the flow.
 * The pressure is integrated over the body's real triangles, sampled a few times per grid cell,
 * so the result does not depend on how the body fills the grid cells. With the pressure scaled by
 * dt / (dx * water density), the impulse on an area A during the substep is p * 1000 * dx * A.
 */
static void add_pressure_impulse(const Grid &grid,
                                 rbd::BodySet &bodies,
                                 const Span<int> /*body_of_cell*/,
                                 const Span<uint8_t> types,
                                 const Span<float> pressure,
                                 const float t,
                                 const Settings &settings)
{
  /* Pressure at a point from the liquid cells around it, or -1 when they are mostly not
   * liquid. */
  const auto sample = [&](const float3 &position) {
    const float3 g = (position - grid.origin) / grid.dx - 0.5f;
    const int3 base = int3(math::floor(g));
    const float3 f = g - float3(base);
    float sum = 0.0f;
    float weight = 0.0f;
    for (const int k : IndexRange(8)) {
      const int3 o(k & 1, (k >> 1) & 1, (k >> 2) & 1);
      const int3 c = base + o;
      if (!grid.in_grid(c)) {
        continue;
      }
      const int cell = grid.cell(c.x, c.y, c.z);
      if (types[cell] != Fluid) {
        continue;
      }
      const float w = (o.x ? f.x : 1.0f - f.x) * (o.y ? f.y : 1.0f - f.y) *
                      (o.z ? f.z : 1.0f - f.z);
      sum += w * pressure[cell];
      weight += w;
    }
    return weight > 0.5f ? sum / weight : -1.0f;
  };
  const float scale = 1000.0f * grid.dx;
  for (const int b : IndexRange(bodies.size())) {
    const Mesh *mesh = bodies.meshes[b];
    if (mesh == nullptr || bodies.inv_mass[b] == 0.0f) {
      continue;
    }
    const float4x4 transform = bodies.transform(b, t, settings.delta_time);
    const float3 center = transform.location();
    const Span<float3> body_positions = mesh->vert_positions();
    const Span<int> corner_verts = mesh->corner_verts();
    float3 impulse(0.0f);
    float3 angular(0.0f);
    for (const int3 &tri : mesh->corner_tris()) {
      const float3 a = math::transform_point(transform, body_positions[corner_verts[tri[0]]]);
      const float3 b_ = math::transform_point(transform, body_positions[corner_verts[tri[1]]]);
      const float3 c = math::transform_point(transform, body_positions[corner_verts[tri[2]]]);
      const float3 cross = math::cross(b_ - a, c - a);
      const float area = math::length(cross) * 0.5f;
      if (area < 1.0e-12f) {
        continue;
      }
      const float3 normal = cross / (area * 2.0f);
      const float longest = std::max(
          {math::distance(a, b_), math::distance(b_, c), math::distance(c, a)});
      const int n = std::clamp(int(std::ceil(longest * 2.0f / grid.dx)), 1, 64);
      /* Points at the centers of the n * n small triangles of the subdivided triangle. */
      const float sample_area = area / float(n * n);
      for (int i = 0; i < n; i++) {
        for (int j = 0; j < n - i; j++) {
          for (int up = 0; up < 2; up++) {
            if (up && j == n - i - 1) {
              continue;
            }
            const float u = (float(i) + (up ? 2.0f : 1.0f) / 3.0f) / float(n);
            const float v = (float(j) + (up ? 2.0f : 1.0f) / 3.0f) / float(n);
            const float3 p = a + (b_ - a) * u + (c - a) * v;
            /* Sampled outside the body, where the cells are liquid, at two distances, and
             * extended back to the surface. */
            const float close_value = sample(p + normal * (0.75f * grid.dx));
            const float far_value = sample(p + normal * (1.75f * grid.dx));
            float value;
            if (close_value >= 0.0f && far_value >= 0.0f) {
              value = close_value - (far_value - close_value) * 0.75f;
            }
            else if (close_value >= 0.0f) {
              value = close_value;
            }
            else {
              continue;
            }
            if (value <= 0.0f) {
              continue;
            }
            /* Pressure pushes into the body, against its outward normal. */
            const float3 push = -normal * (value * scale * sample_area);
            impulse += push;
            angular += math::cross(p - center, push);
          }
        }
      }
    }
    bodies.impulse[b] += impulse;
    bodies.angular_impulse[b] += angular;
  }
}

/** Particles that ended up inside a body go back out, without velocity into it. */
static void push_out_of_bodies(rbd::BodySet &bodies,
                               MutableSpan<float3> positions,
                               MutableSpan<float3> velocities,
                               const Span<float3> previous,
                               const float t,
                               const float dt,
                               const Settings &settings)
{
  const Array<float3> before(positions.as_span());
  const Array<float> radii(positions.size(), settings.separation * 0.5f);
  const Array<float> inv_mass(positions.size(), 1.0f);
  /* The pressure already gives the bodies the liquid's push; keep only the position fix. */
  const Array<float3> impulse = bodies.impulse;
  const Array<float3> angular_impulse = bodies.angular_impulse;
  rbd::push_points_out(bodies,
                       positions,
                       previous,
                       radii,
                       inv_mass,
                       0.0f,
                       t,
                       dt,
                       settings.delta_time,
                       rbd::Coupling::Momentum);
  bodies.impulse = impulse;
  bodies.angular_impulse = angular_impulse;
  threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const float3 moved = positions[i] - before[i];
      const float length = math::length(moved);
      if (length < 1.0e-9f) {
        continue;
      }
      const float3 normal = moved / length;
      const float into = math::dot(velocities[i], normal);
      if (into < 0.0f) {
        velocities[i] -= normal * into;
      }
    }
  });
}

static void step(MutableSpan<float3> positions,
                 MutableSpan<float3> velocities,
                 const Span<float> viscosity,
                 const Span<float> density,
                 const Span<float> divergence,
                 const Span<float> stickiness,
                 std::array<MutableSpan<float3>, 3> apic,
                 const Mesh *collider,
                 const Span<float3> previous_collider_positions,
                 rbd::BodySet *bodies,
                 const Settings &settings,
                 MutableSpan<bool> r_keep)
{
  Grid grid;
  grid.dx = settings.separation * 2.0f;
  grid.origin = math::min(settings.domain_min, settings.domain_max);
  const float3 size = math::max(settings.domain_min, settings.domain_max) - grid.origin;
  /* Whole cells that fit in the box; the tolerance keeps an exact fit exact despite float
   * rounding (1.2 / 0.08 is a little over 15). */
  grid.n = math::max(int3(math::floor(size / grid.dx + 1.0e-3f)), int3(1));
  /* The walls are where the grid ends, at most a cell inside the box. Holding particles inside a
   * smaller box than the grid left a gap of empty cells along the walls, where the pressure is
   * zero, and the liquid squeezed toward it and lost volume. */
  const float3 domain_max = grid.origin + float3(grid.n) * grid.dx;

  /* Collider cells: cell centers inside the closed collision mesh. An animated collider gets a
   * mesh at its position for each substep, and its velocity is put on the faces next to it. */
  Array<uint8_t> solid(grid.cells_num(), 0);
  const bool moving_collider = collider &&
                               previous_collider_positions.size() == collider->verts_num;
  Mesh *moving = moving_collider ? BKE_mesh_copy_for_eval(*collider) : nullptr;
  const Mesh *collider_now = collider;
  Array<float3> collider_vertex_velocity;
  if (moving_collider) {
    collider_vertex_velocity.reinitialize(collider->verts_num);
    for (const int v : collider_vertex_velocity.index_range()) {
      collider_vertex_velocity[v] = (collider->vert_positions()[v] -
                                     previous_collider_positions[v]) /
                                    std::max(settings.delta_time, 1.0e-6f);
    }
  }
  const auto mark_solid = [&](const Mesh &mesh) {
    solid.fill(0);
    const bke::bvh::Tree &tree = mesh.bvh_tris();
    const Bounds<float3> collider_bounds = *bounds::min_max(mesh.vert_positions());
    static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                         math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                         math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
    threading::parallel_for(IndexRange(grid.n.z), 1, [&](const IndexRange range) {
      for (const int z : range) {
        for (const int y : IndexRange(grid.n.y)) {
          for (const int x : IndexRange(grid.n.x)) {
            const float3 center = grid.origin + (float3(x, y, z) + 0.5f) * grid.dx;
            if (math::reduce_min(center - collider_bounds.min) < 0.0f ||
                math::reduce_min(collider_bounds.max - center) < 0.0f)
            {
              continue;
            }
            int votes = 0;
            for (const float3 &direction : directions) {
              int crossings = 0;
              tree.ray_intersect_all(bke::bvh::Ray(center, direction),
                                     [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
              votes += crossings % 2;
            }
            solid[grid.cell(x, y, z)] = votes >= 2;
          }
        }
      }
    });
  };
  /* Velocity of the collider surface at a point, from its closest triangle. */
  const auto collider_velocity_at = [&](const Mesh &mesh, const int tri_index, const float3 &bary) {
    if (collider_vertex_velocity.is_empty()) {
      return float3(0.0f);
    }
    const int3 &tri = mesh.corner_tris()[tri_index];
    const Span<int> corner_verts = mesh.corner_verts();
    return collider_vertex_velocity[corner_verts[tri[0]]] * bary[0] +
           collider_vertex_velocity[corner_verts[tri[1]]] * bary[1] +
           collider_vertex_velocity[corner_verts[tri[2]]] * bary[2];
  };
  if (collider && !moving_collider) {
    mark_solid(*collider);
  }

  /* Substeps from the fastest particle and the CFL condition. */
  float max_speed = 0.0f;
  for (const float3 &v : velocities) {
    max_speed = std::max(max_speed, math::length(v));
  }
  max_speed += math::length(settings.gravity) * settings.delta_time;
  const int substeps = std::clamp(
      int(std::ceil(max_speed * settings.delta_time / (grid.dx * settings.cfl))),
      1,
      settings.max_substeps);
  const float dt = settings.delta_time / float(substeps);

  FaceField velocity;
  FaceField weights;
  FaceField inv_density;
  for (const int axis : IndexRange(3)) {
    const int3 d = grid.face_dims(axis);
    velocity[axis].reinitialize(d.x * d.y * d.z);
    weights[axis].reinitialize(d.x * d.y * d.z);
    inv_density[axis].reinitialize(d.x * d.y * d.z);
  }
  Array<uint8_t> types(grid.cells_num());
  Array<float> cell_viscosity(grid.cells_num());
  Array<float> cell_divergence(grid.cells_num());
  Array<float> cell_count(grid.cells_num());
  bool any_viscosity = false;
  for (const float v : viscosity) {
    any_viscosity |= v * settings.viscosity_scale > 0.0f;
  }
  Array<bool> droplet(positions.size(), false);
  /* Pressure of the last solve, the starting guess for the next one. */
  Array<float> cell_pressure;

  for ([[maybe_unused]] const int substep : IndexRange(substeps)) {
    /* Droplets: particles with few neighbors fly freely. */
    if (settings.detect_droplets && settings.droplet_neighbors > 0) {
      const PointHash hash(positions, settings.separation * 1.5f);
      threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
        for (const int i : range) {
          int neighbors = 0;
          hash.foreach_in_radius(
              positions[i], settings.separation * 1.5f, [&](const int j, const float /*d*/) {
                neighbors += j != i;
              });
          droplet[i] = neighbors < settings.droplet_neighbors;
        }
      });
    }

    /* A moving collider for this substep. */
    std::optional<FaceField> solid_velocity;
    if (moving) {
      const float t = float(substep + 1) / float(substeps);
      MutableSpan<float3> moving_positions = moving->vert_positions_for_write();
      for (const int v : moving_positions.index_range()) {
        moving_positions[v] = math::interpolate(
            previous_collider_positions[v], collider->vert_positions()[v], t);
      }
      moving->tag_positions_changed();
      collider_now = moving;
      mark_solid(*moving);
      solid_velocity.emplace();
      const bke::bvh::Tree &moving_tree = moving->bvh_tris();
      for (const int axis : IndexRange(3)) {
        const int3 d = grid.face_dims(axis);
        (*solid_velocity)[axis] = Array<float>(d.x * d.y * d.z, 0.0f);
        threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
          for (const int z : range) {
            for (const int y : IndexRange(d.y)) {
              for (const int x : IndexRange(d.x)) {
                int3 lo(x, y, z);
                lo[axis] -= 1;
                const int3 hi(x, y, z);
                const bool next_to_solid = (grid.in_grid(lo) &&
                                            solid[grid.cell(lo.x, lo.y, lo.z)]) ||
                                           (grid.in_grid(hi) && solid[grid.cell(hi.x, hi.y, hi.z)]);
                if (!next_to_solid) {
                  continue;
                }
                float3 offset(0.5f);
                offset[axis] = 0.0f;
                const float3 center = grid.origin + (float3(x, y, z) + offset) * grid.dx;
                if (const std::optional<bke::bvh::ClosestPointResult> nearest =
                        moving_tree.closest_point(center, grid.dx * 2.0f))
                {
                  (*solid_velocity)[axis][Grid::face(d, x, y, z)] =
                      collider_velocity_at(*moving, nearest->index, nearest->bary_coord)[axis];
                }
              }
            }
          }
        });
      }
    }
    /* Rigid bodies for this substep: solid cells moving with the body. */
    Array<int> body_of_cell;
    const float body_t = float(substep + 1) / float(substeps);
    if (bodies) {
      body_of_cell = mark_bodies(grid, *bodies, body_t, settings.delta_time);
      if (!solid_velocity) {
        solid_velocity.emplace();
        for (const int axis : IndexRange(3)) {
          const int3 d = grid.face_dims(axis);
          (*solid_velocity)[axis] = Array<float>(d.x * d.y * d.z, 0.0f);
        }
      }
      for (const int axis : IndexRange(3)) {
        const int3 d = grid.face_dims(axis);
        threading::parallel_for(IndexRange(d.z), 1, [&](const IndexRange range) {
          for (const int z : range) {
            for (const int y : IndexRange(d.y)) {
              for (const int x : IndexRange(d.x)) {
                int3 lo(x, y, z);
                lo[axis] -= 1;
                const int3 hi(x, y, z);
                int body = grid.in_grid(lo) ? body_of_cell[grid.cell(lo.x, lo.y, lo.z)] : -1;
                if (body < 0 && grid.in_grid(hi)) {
                  body = body_of_cell[grid.cell(hi.x, hi.y, hi.z)];
                }
                if (body < 0) {
                  continue;
                }
                float3 offset(0.5f);
                offset[axis] = 0.0f;
                const float3 center = grid.origin + (float3(x, y, z) + offset) * grid.dx;
                const float3 body_center =
                    bodies->transform(body, body_t, settings.delta_time).location();
                (*solid_velocity)[axis][Grid::face(d, x, y, z)] =
                    bodies->point_velocity(body, center, body_center)[axis];
              }
            }
          }
        });
      }
    }
    const FaceField *solid_velocity_ptr = solid_velocity ? &*solid_velocity : nullptr;
    const bke::bvh::Tree *tree = collider_now ? &collider_now->bvh_tris() : nullptr;

    /* 1. Particles to grid. */
    for (const int axis : IndexRange(3)) {
      velocity[axis].fill(0.0f);
      weights[axis].fill(0.0f);
      inv_density[axis].fill(0.0f);
    }
    for (const int cell : types.index_range()) {
      types[cell] = (solid[cell] || (!body_of_cell.is_empty() && body_of_cell[cell] >= 0)) ?
                        Solid :
                        Air;
    }
    cell_viscosity.fill(0.0f);
    cell_divergence.fill(0.0f);
    cell_count.fill(0.0f);
    for (const int i : positions.index_range()) {
      if (droplet[i]) {
        continue;
      }
      const float3 g = (positions[i] - grid.origin) / grid.dx;
      const int3 c = math::clamp(int3(math::floor(g)), int3(0), grid.n - 1);
      const int cell = grid.cell(c.x, c.y, c.z);
      if (types[cell] != Solid) {
        types[cell] = Fluid;
      }
      cell_viscosity[cell] += viscosity[i] * settings.viscosity_scale;
      cell_divergence[cell] += divergence[i];
      cell_count[cell] += 1.0f;
      for (const int axis : IndexRange(3)) {
        const int3 d = grid.face_dims(axis);
        float3 offset(0.5f);
        offset[axis] = 0.0f;
        const float3 f_grid = g - offset;
        const int3 base = int3(math::floor(f_grid));
        const float3 f = f_grid - float3(base);
        for (int k = 0; k < 2; k++) {
          for (int j = 0; j < 2; j++) {
            for (int l = 0; l < 2; l++) {
              const int x = base.x + l;
              const int y = base.y + j;
              const int z = base.z + k;
              if (x < 0 || y < 0 || z < 0 || x >= d.x || y >= d.y || z >= d.z) {
                continue;
              }
              const float w = (l ? f.x : 1.0f - f.x) * (j ? f.y : 1.0f - f.y) *
                              (k ? f.z : 1.0f - f.z);
              const int face = Grid::face(d, x, y, z);
              float value = velocities[i][axis];
              if (settings.apic) {
                /* The particle's velocity at the face, with how it changes around it. */
                const float3 face_position = grid.origin + (float3(x, y, z) + offset) * grid.dx;
                value += math::dot(apic[axis][i], face_position - positions[i]);
              }
              velocity[axis][face] += w * value;
              weights[axis][face] += w;
              /* Faces store the average density for now, inverted below. */
              inv_density[axis][face] += w * density[i];
            }
          }
        }
      }
    }
    for (const int axis : IndexRange(3)) {
      threading::parallel_for(velocity[axis].index_range(), 8192, [&](const IndexRange range) {
        for (const int face : range) {
          const float w = weights[axis][face];
          if (w > 0.0f) {
            velocity[axis][face] /= w;
            inv_density[axis][face] = w / std::max(inv_density[axis][face], 1.0e-6f);
          }
          else {
            inv_density[axis][face] = 1.0f;
          }
        }
      });
    }
    threading::parallel_for(types.index_range(), 8192, [&](const IndexRange range) {
      for (const int cell : range) {
        if (cell_count[cell] > 0.0f) {
          cell_viscosity[cell] /= cell_count[cell];
          cell_divergence[cell] /= cell_count[cell];
        }
        /* A full cell holds eight particles, one per half cell. Crowded cells expand. */
        if (settings.volume_correction > 0.0f && types[cell] == Fluid) {
          const float crowding = cell_count[cell] / 8.0f - 1.0f;
          if (crowding > 0.0f) {
            cell_divergence[cell] += settings.volume_correction * crowding / dt;
          }
        }
      }
    });
    extrapolate(grid, types, velocity);
    const FaceField old_velocity = velocity;

    /* 2. Gravity, viscosity and boundaries. */
    for (const int axis : IndexRange(3)) {
      const float add = settings.gravity[axis] * dt;
      threading::parallel_for(velocity[axis].index_range(), 8192, [&](const IndexRange range) {
        for (const int face : range) {
          velocity[axis][face] += add;
        }
      });
    }
    enforce_boundaries(grid, types, velocity, settings.closed, solid_velocity_ptr);

    /* 3. Viscosity and pressure. They are solved one after the other, a few times over, so the
     * motion the pressure adds is damped by the viscosity too. */
    const int rounds = any_viscosity ? 3 : 1;
    if (cell_pressure.is_empty()) {
      cell_pressure = Array<float>(grid.cells_num(), 0.0f);
    }
    for ([[maybe_unused]] const int round : IndexRange(rounds)) {
      if (any_viscosity) {
        apply_viscosity(grid, types, cell_viscosity, dt, velocity, settings);
        enforce_boundaries(grid, types, velocity, settings.closed, solid_velocity_ptr);
      }
      project(grid,
              types,
              inv_density,
              cell_divergence,
              velocity,
              settings,
              cell_pressure.as_mutable_span(),
              cell_pressure.as_span());
      enforce_boundaries(grid, types, velocity, settings.closed, solid_velocity_ptr);
    }
    if (bodies) {
      add_pressure_impulse(grid, *bodies, body_of_cell, types, cell_pressure, body_t, settings);
    }
    extrapolate(grid, types, velocity);

    const Array<float3> start_positions(positions.as_span());
    /* 4. Grid to particles, then move them. Droplets keep their own velocity with gravity. */
    threading::parallel_for(positions.index_range(), 2048, [&](const IndexRange range) {
      for (const int i : range) {
        float3 p;
        if (droplet[i]) {
          velocities[i] += settings.gravity * dt;
          p = positions[i] + velocities[i] * dt;
        }
        else {
          const float3 new_grid = sample_velocity(grid, velocity, positions[i]);
          if (settings.apic) {
            /* APIC: the grid velocity, and how it changes around the particle. */
            velocities[i] = new_grid;
            for (const int axis : IndexRange(3)) {
              apic[axis][i] = sample_component_gradient(
                  grid, velocity[axis], axis, positions[i]);
            }
          }
          else {
            const float3 old_grid = sample_velocity(grid, old_velocity, positions[i]);
            const float3 flip = velocities[i] + new_grid - old_grid;
            /* Viscous particles take more of the grid velocity (PIC): their own velocity
             * changes would otherwise keep them moving inside fluid that should be nearly
             * still. */
            const float k = viscosity[i] * settings.viscosity_scale * dt / (grid.dx * grid.dx);
            velocities[i] = math::interpolate(new_grid, flip, settings.flip_ratio / (1.0f + k));
          }
          /* Second order movement through the grid velocity. */
          const float3 mid = positions[i] + new_grid * (dt * 0.5f);
          p = positions[i] + sample_velocity(grid, velocity, mid) * dt;
        }

        /* Out of the collider, along the face normal. */
        if (tree) {
          const float3 c = math::clamp(
              (p - grid.origin) / grid.dx, float3(0.0f), float3(grid.n) - 0.001f);
          const bool in_solid = solid[grid.cell(int(c.x), int(c.y), int(c.z))];
          const float search = std::max(in_solid ? grid.dx * 2.0f : settings.separation * 0.5f,
                                        stickiness[i] > 0.0f ? settings.stick_distance : 0.0f);
          if (const std::optional<bke::bvh::ClosestPointResult> nearest = tree->closest_point(
                  p, search))
          {
            const Span<float3> cp = collider_now->vert_positions();
            const Span<int> cv = collider_now->corner_verts();
            const int3 &tri = collider_now->corner_tris()[nearest->index];
            const float3 normal = math::normalize(
                math::cross(cp[cv[tri[1]]] - cp[cv[tri[0]]], cp[cv[tri[2]]] - cp[cv[tri[0]]]));
            const float3 surface_velocity = collider_velocity_at(
                *collider_now, nearest->index, nearest->bary_coord);
            const float side = math::dot(p - nearest->position, normal);
            if (in_solid || side < settings.separation * 0.5f) {
              p = nearest->position + normal * (settings.separation * 0.5f);
              /* No velocity into the collider, relative to its own motion. */
              const float into = math::dot(velocities[i] - surface_velocity, normal);
              if (into < 0.0f) {
                velocities[i] -= normal * into;
              }
            }
            /* Sticky liquid takes on the collider's velocity. */
            if (stickiness[i] > 0.0f && side < settings.stick_distance) {
              velocities[i] = math::interpolate(velocities[i], surface_velocity, stickiness[i]);
            }
          }
        }
        positions[i] = p;
      }
    });

    if (bodies) {
      push_out_of_bodies(*bodies, positions, velocities, start_positions, body_t, dt, settings);
    }

    /* Only near solid viscosities, a million cells of diffusion per substep and more, regions move
     * rigidly. Thick liquids like honey (viscosity around 1000) still flow and are left to the
     * viscosity solve: fitting rigid motion to them made their edges next to thin liquid
     * jitter. */
    Array<float> rigidity(positions.size(), 0.0f);
    if (any_viscosity) {
      for (const int i : positions.index_range()) {
        const float k = viscosity[i] * settings.viscosity_scale * dt / (grid.dx * grid.dx);
        rigidity[i] = droplet[i] ? 0.0f : k / (k + 1.0e6f);
      }
    }

    /* 5. Surface tension: pull neighbors together, so the surface becomes smooth and round. */
    if (settings.surface_tension > 0.0f) {
      const float reach = settings.separation * 2.0f;
      const PointHash hash(positions, reach);
      Array<float3> pull(positions.size(), float3(0.0f));
      threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
        for (const int i : range) {
          hash.foreach_in_radius(positions[i], reach, [&](const int j, const float distance_sq) {
            if (j == i) {
              return;
            }
            const float distance = std::sqrt(distance_sq);
            const float k = 1.0f - distance / reach;
            pull[i] += (positions[j] - positions[i]) * k;
          });
        }
      });
      const float strength = settings.surface_tension * dt / (settings.separation * settings.separation);
      threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          velocities[i] += pull[i] * strength;
        }
      });
    }

    /* 6. Push apart particles closer than the separation. */
    if (settings.separation_enabled) {
      const float separation = settings.separation;
      for ([[maybe_unused]] const int iteration : IndexRange(settings.separation_iterations)) {
        const PointHash hash(positions, separation);
        Array<float3> pushed(positions.size());
        threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
          for (const int i : range) {
            float3 push(0.0f);
            hash.foreach_in_radius(
                positions[i], separation, [&](const int j, const float distance_sq) {
                  if (j == i) {
                    return;
                  }
                  const float distance = std::sqrt(distance_sq);
                  const float3 away = distance > 1.0e-7f ?
                                          (positions[i] - positions[j]) / distance :
                                          float3(i < j ? -1.0f : 1.0f, 0.0f, 0.0f);
                  push += away * ((separation - distance) * settings.separation_rate);
                });
            /* Rigid particles keep their shape, so they are not pushed apart. */
            pushed[i] = positions[i] + push * (1.0f - rigidity[i]);
          }
        });
        positions.copy_from(pushed);
      }
    }

    /* Domain: closed walls clamp, open sides remove particles. The floor always clamps. */
    const float margin = settings.separation * 0.5f;
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        float3 &p = positions[i];
        for (const int axis : IndexRange(3)) {
          const float lo = grid.origin[axis] + margin;
          const float hi = domain_max[axis] - margin;
          const bool floor = axis == 2;
          if (p[axis] < lo) {
            if (settings.closed || floor) {
              p[axis] = lo;
              velocities[i][axis] = std::max(velocities[i][axis], 0.0f);
            }
            else {
              r_keep[i] = false;
            }
          }
          else if (p[axis] > hi) {
            if (settings.closed) {
              p[axis] = hi;
              velocities[i][axis] = std::min(velocities[i][axis], 0.0f);
            }
            else {
              r_keep[i] = false;
            }
          }
        }
      }
    });

    /* Very viscous regions move rigidly, after everything else moved the particles. */
    if (any_viscosity) {
      rigidify(positions,
               velocities,
               start_positions,
               rigidity,
               settings.separation,
               dt,
               grid.origin + margin,
               domain_max - margin,
               settings.closed);
    }
  }
  if (moving) {
    BKE_id_free(nullptr, moving);
  }
}

/** Add particles to the point cloud, copying the attributes of the existing ones. */
static PointCloud *append_points(const PointCloud *old,
                                 const Span<float3> new_positions,
                                 const float3 &velocity,
                                 const float radius)
{
  const int old_num = old ? old->totpoint : 0;
  PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points,
                                                         old_num + new_positions.size());
  bke::MutableAttributeAccessor dst = result->attributes_for_write();
  const IndexRange old_range(old_num);
  const IndexRange new_range(old_num, new_positions.size());
  if (old) {
    old->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
      if (iter.domain != AttrDomain::Point) {
        return;
      }
      bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
          iter.name, AttrDomain::Point, iter.data_type);
      if (!writer) {
        return;
      }
      iter.get().varray.materialize(writer.span.slice(old_range).data());
      const CPPType &type = writer.span.type();
      type.fill_construct_n(type.default_value(),
                            writer.span.slice(new_range).data(),
                            new_range.size());
      writer.finish();
    });
  }
  if (!dst.contains("position")) {
    dst.add("position", AttrDomain::Point, bke::AttrType::Float3, bke::AttributeInitConstruct());
  }
  result->positions_for_write().slice(new_range).copy_from(new_positions);
  bke::SpanAttributeWriter<float3> velocities = dst.lookup_or_add_for_write_span<float3>(
      "velocity", AttrDomain::Point);
  velocities.span.slice(new_range).fill(velocity);
  velocities.finish();
  bke::SpanAttributeWriter<float> radii = dst.lookup_or_add_for_write_span<float>(
      "radius", AttrDomain::Point);
  radii.span.slice(new_range).fill(radius);
  radii.finish();
  return result;
}

/** Fill the source with new particles where there are none yet. */
static void emit(GeometrySet &geometry_set,
                 const Mesh &source,
                 const float3 &velocity,
                 const float separation)
{
  const PointCloud *old = geometry_set.get_pointcloud();
  const Span<float3> existing = old ? old->positions() : Span<float3>();
  /* A different jitter every frame, from the number of particles. */
  const int seed = existing.size();
  const std::optional<Vector<float3>> candidates = flip::fill_mesh(
      source, separation, 0.5f, seed, 10'000'000);
  if (!candidates || candidates->is_empty()) {
    return;
  }
  Vector<float3> added;
  if (existing.is_empty()) {
    added = *candidates;
  }
  else {
    const float keep_away = separation * 0.75f;
    const PointHash hash(existing, keep_away);
    for (const float3 &p : *candidates) {
      bool free = true;
      hash.foreach_in_radius(p, keep_away, [&](const int /*i*/, const float /*d*/) { free = false; });
      if (free) {
        added.append(p);
      }
    }
  }
  if (added.is_empty()) {
    return;
  }
  geometry_set.replace_pointcloud(append_points(old, added, velocity, separation * 0.5f));
}

/** Remove the points that are not kept. */
static PointCloud *remove_points(const PointCloud &points, const Span<bool> keep)
{
  IndexMaskMemory memory;
  const IndexMask kept = IndexMask::from_bools(keep, memory);
  PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points, kept.size());
  bke::MutableAttributeAccessor dst = result->attributes_for_write();
  points.attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.domain != AttrDomain::Point) {
      return;
    }
    bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
        iter.name, AttrDomain::Point, iter.data_type);
    if (!writer) {
      return;
    }
    array_utils::gather(iter.get().varray, kept, writer.span);
    writer.finish();
  });
  return result;
}

/**
 * Keep the number of particles per grid cell near the target inside the liquid: cells with too
 * few get new particles, which copy the attributes of a particle in the same cell, and crowded
 * cells lose some. Cells at the surface (with a neighbor cell that has few particles) are left
 * alone, so the surface stays where it is. Returns null when nothing changed.
 */
static PointCloud *reseed(const PointCloud &points,
                          const float separation,
                          const int target,
                          const float birth,
                          const float death,
                          const int seed)
{
  const Span<float3> positions = points.positions();
  const float cell_size = separation * 2.0f;
  Map<int3, Vector<int>> cells;
  for (const int i : positions.index_range()) {
    cells.lookup_or_add_default(int3(math::floor(positions[i] / cell_size))).append(i);
  }
  Array<bool> keep(positions.size(), true);
  Vector<int> sources;
  Vector<float3> new_positions;
  bool changed = false;
  const int3 offsets[6] = {{-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};
  for (const auto item : cells.items()) {
    const int3 &cell = item.key;
    const Vector<int> &indices = item.value;
    const int count = indices.size();
    if (count > death * target) {
      for (const int k : IndexRange(target, count - target)) {
        keep[indices[k]] = false;
      }
      changed = true;
      continue;
    }
    if (count >= birth * target) {
      continue;
    }
    /* Only inside the liquid: every neighbor cell is well filled. */
    bool inside = true;
    for (const int3 &o : offsets) {
      const Vector<int> *neighbor = cells.lookup_ptr(cell + o);
      if (neighbor == nullptr || neighbor->size() < target / 2) {
        inside = false;
        break;
      }
    }
    if (!inside) {
      continue;
    }
    for (const int k : IndexRange(target - count)) {
      const float3 random = noise::hash_float_to_float3(
          float3(cell) + float3(float(k) * 0.137f, float(seed) * 0.0731f, 0.5f));
      new_positions.append((float3(cell) + random) * cell_size);
      sources.append(indices[k % count]);
    }
    changed = true;
  }
  if (!changed) {
    return nullptr;
  }
  Vector<int> order;
  for (const int i : positions.index_range()) {
    if (keep[i]) {
      order.append(i);
    }
  }
  const int kept_num = order.size();
  order.extend(sources);
  PointCloud *result = bke::pointcloud_new_no_attributes(PointCloudType::Points, order.size());
  bke::MutableAttributeAccessor dst = result->attributes_for_write();
  points.attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.domain != AttrDomain::Point) {
      return;
    }
    bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
        iter.name, AttrDomain::Point, iter.data_type);
    if (writer) {
      array_utils::gather(iter.get().varray, order.as_span(), writer.span);
      writer.finish();
    }
  });
  result->positions_for_write().drop_front(kept_num).copy_from(new_positions);
  return result;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Points"_ustr);
  GeometrySet bodies_set = params.extract_input<GeometrySet>("Rigid Bodies"_ustr);
  const GeometrySet collision_set = fx::collision_geometry(params.extract_input<GeometrySet>("Collision Geometry"_ustr));
  const GeometrySet source_set = params.extract_input<GeometrySet>("Source"_ustr);
  const float3 source_velocity = params.extract_input<float3>("Source Velocity"_ustr);
  const bool emit_enabled = params.extract_input<bool>("Emit"_ustr);
  const Field<float> viscosity_field = params.extract_input<Field<float>>("Viscosity"_ustr);
  const Field<float> density_field = params.extract_input<Field<float>>("Density"_ustr);
  const Field<float> divergence_field = params.extract_input<Field<float>>("Divergence"_ustr);
  const Field<float> stickiness_field = params.extract_input<Field<float>>("Stickiness"_ustr);
  const GeometrySet previous_collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Previous Collision Geometry"_ustr));
  const bool reseed_enabled = params.extract_input<bool>("Reseed"_ustr);
  const int particles_per_cell = std::max(params.extract_input<int>("Particles Per Cell"_ustr), 1);
  const float birth = std::clamp(params.extract_input<float>("Birth Threshold"_ustr), 0.0f, 1.0f);
  const float death = std::max(params.extract_input<float>("Death Threshold"_ustr), 1.0f);
  Settings settings;
  settings.delta_time = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  settings.separation = std::max(params.extract_input<float>("Particle Separation"_ustr), 0.001f);
  settings.domain_min = params.extract_input<float3>("Domain Min"_ustr);
  settings.domain_max = params.extract_input<float3>("Domain Max"_ustr);
  settings.closed = params.extract_input<bool>("Closed Boundaries"_ustr);
  settings.gravity = params.extract_input<float3>("Gravity"_ustr);
  settings.viscosity_scale = std::max(params.extract_input<float>("Viscosity Scale"_ustr), 0.0f);
  settings.slip = params.extract_input<bool>("Slip on Collision"_ustr);
  settings.viscosity_iterations = std::max(params.extract_input<int>("Viscosity Iterations"_ustr),
                                           1);
  settings.surface_tension = std::max(params.extract_input<float>("Surface Tension"_ustr), 0.0f);
  settings.flip_ratio = std::clamp(params.extract_input<float>("FLIP Ratio"_ustr), 0.0f, 1.0f);
  settings.max_substeps = std::max(params.extract_input<int>("Max Substeps"_ustr), 1);
  settings.cfl = std::max(params.extract_input<float>("CFL Condition"_ustr), 0.1f);
  settings.volume_correction = std::clamp(
      params.extract_input<float>("Volume Correction"_ustr), 0.0f, 1.0f);
  settings.pressure_iterations = std::max(params.extract_input<int>("Pressure Iterations"_ustr),
                                          1);
  settings.separation_enabled = params.extract_input<bool>("Particle Separation Enabled"_ustr);
  settings.separation_rate = std::clamp(params.extract_input<float>("Separation Rate"_ustr),
                                        0.0f,
                                        1.0f);
  settings.separation_iterations = std::max(
      params.extract_input<int>("Separation Iterations"_ustr), 1);
  settings.detect_droplets = params.extract_input<bool>("Detect Droplets"_ustr);
  settings.droplet_neighbors = std::max(params.extract_input<int>("Droplet Neighbors"_ustr), 0);
  settings.apic = params.extract_input<bool>("APIC"_ustr);
  settings.stick_distance = std::max(params.extract_input<float>("Stick Distance"_ustr), 0.0f);

  const float3 size = math::abs(settings.domain_max - settings.domain_min);
  const float3 cells = math::ceil(size / (settings.separation * 2.0f));
  if (double(cells.x) * cells.y * cells.z > 32.0e6) {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("The domain has too many cells, make it smaller or increase the "
                                  "particle separation"));
    params.set_output("Points"_ustr, std::move(geometry_set));
    params.set_output("Rigid Bodies"_ustr, std::move(bodies_set));
    return;
  }
  std::optional<rbd::BodySet> bodies = rbd::load_bodies(bodies_set);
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

  /* Emission, also when the simulation starts without particles. */
  const Mesh *source = source_set.get_mesh();
  if (emit_enabled && source && source->faces_num > 0 && settings.delta_time > 0.0f) {
    if (geometry_set.has_instances()) {
      params.error_message_add(NodeWarningType::Warning,
                               TIP_("Emission adds to the top level point cloud only"));
    }
    emit(geometry_set, *source, source_velocity, settings.separation);
  }

  if (settings.delta_time > 0.0f) {
    geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
      if (!geometry_set.has_pointcloud()) {
        return;
      }
      PointCloud &points = *geometry_set.get_pointcloud_for_write();
      if (points.totpoint == 0) {
        return;
      }
      /* Material fields, evaluated on the particles every frame. */
      const bke::PointCloudFieldContext context(points);
      fn::FieldEvaluator evaluator(context, points.totpoint);
      evaluator.add(viscosity_field);
      evaluator.add(density_field);
      evaluator.add(divergence_field);
      evaluator.add(stickiness_field);
      evaluator.evaluate();
      Array<float> viscosity(VArraySpan<float>(evaluator.get_evaluated<float>(0)));
      Array<float> density(VArraySpan<float>(evaluator.get_evaluated<float>(1)));
      Array<float> divergence(VArraySpan<float>(evaluator.get_evaluated<float>(2)));
      Array<float> stickiness(VArraySpan<float>(evaluator.get_evaluated<float>(3)));
      /* As in Houdini, the particles' own attributes are used where they exist, so they can be
       * changed per particle over time, for example lowering `viscosity` to melt. */
      const auto use_attribute = [&](const StringRef name, MutableSpan<float> values,
                                     const float scale) {
        if (const VArray<float> attribute = *points.attributes().lookup<float>(name,
                                                                                AttrDomain::Point))
        {
          for (const int i : values.index_range()) {
            values[i] = attribute[i] * scale;
          }
        }
      };
      use_attribute("viscosity", viscosity, 1.0f);
      /* Density in kilograms per cubic meter, relative to water for the solver. */
      use_attribute("density", density, 1.0f / 1000.0f);
      use_attribute("divergence", divergence, 1.0f);
      use_attribute("stick", stickiness, 1.0f);
      for (float &d : density) {
        d = std::max(d, 1.0e-3f);
      }

      bke::MutableAttributeAccessor attributes = points.attributes_for_write();
      bke::SpanAttributeWriter<float3> velocities =
          attributes.lookup_or_add_for_write_span<float3>("velocity", AttrDomain::Point);
      const Array<float3> start_velocity(velocities.span.as_span());
      Array<bool> keep(points.totpoint, true);
      MutableSpan<float3> positions = points.positions_for_write();
      /* APIC: how velocity changes around each particle, one row per velocity component. */
      std::array<bke::SpanAttributeWriter<float3>, 3> apic_writers;
      std::array<MutableSpan<float3>, 3> apic;
      if (settings.apic) {
        const char *names[3] = {"apic_cx", "apic_cy", "apic_cz"};
        for (const int axis : IndexRange(3)) {
          apic_writers[axis] = attributes.lookup_or_add_for_write_span<float3>(names[axis],
                                                                               AttrDomain::Point);
          apic[axis] = apic_writers[axis].span;
        }
      }
      step(positions,
           velocities.span,
           viscosity,
           density,
           divergence,
           stickiness,
           apic,
           collider,
           previous_collider_positions,
           bodies ? &*bodies : nullptr,
           settings,
           keep);
      for (bke::SpanAttributeWriter<float3> &writer : apic_writers) {
        if (writer) {
          writer.finish();
        }
      }

      /* Attributes for whitewater and shading. */
      bke::SpanAttributeWriter<float3> acceleration =
          attributes.lookup_or_add_for_write_span<float3>("acceleration", AttrDomain::Point);
      bke::SpanAttributeWriter<float> age = attributes.lookup_or_add_for_write_span<float>(
          "age", AttrDomain::Point);
      threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
        for (const int i : range) {
          acceleration.span[i] = (velocities.span[i] - start_velocity[i]) / settings.delta_time;
          age.span[i] += settings.delta_time;
        }
      });
      acceleration.finish();
      age.finish();
      /* Vorticity from the particle velocities: the curl of their local velocity field. */
      bke::SpanAttributeWriter<float3> vorticity =
          attributes.lookup_or_add_for_write_span<float3>("vorticity", AttrDomain::Point);
      {
        const float reach = settings.separation * 2.0f;
        const PointHash hash(positions, reach);
        threading::parallel_for(positions.index_range(), 1024, [&](const IndexRange range) {
          for (const int i : range) {
            float3 curl(0.0f);
            float weight = 0.0f;
            hash.foreach_in_radius(positions[i], reach, [&](const int j, const float distance_sq) {
              if (j == i || distance_sq < 1.0e-12f) {
                return;
              }
              const float3 r = positions[j] - positions[i];
              curl += math::cross(r, velocities.span[j] - velocities.span[i]) / distance_sq;
              weight += 1.0f;
            });
            vorticity.span[i] = weight > 0.0f ? curl / weight * 3.0f : float3(0.0f);
          }
        });
      }
      vorticity.finish();
      velocities.finish();
      points.tag_positions_changed();

      /* Particles that left through open boundaries. */
      bool any_removed = false;
      for (const bool k : keep) {
        any_removed |= !k;
      }
      if (any_removed) {
        geometry_set.replace_pointcloud(remove_points(points, keep));
      }
      if (reseed_enabled) {
        const PointCloud &current = *geometry_set.get_pointcloud();
        if (PointCloud *reseeded = reseed(current,
                                          settings.separation,
                                          particles_per_cell,
                                          birth,
                                          death,
                                          current.totpoint))
        {
          geometry_set.replace_pointcloud(reseeded);
        }
      }
    });
  }
  if (bodies && settings.delta_time > 0.0f) {
    rbd::store_bodies(*bodies, bodies_set, settings.delta_time);
  }
  params.set_output("Rigid Bodies"_ustr, std::move(bodies_set));
  params.set_output("Points"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeFLIPSolver"_ustr);
  ntype.ui_name = "FLIP Solver";
  ntype.ui_description =
      "Simulate liquid particles by one time step. Use it inside a simulation zone";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_flip_solver_cc
