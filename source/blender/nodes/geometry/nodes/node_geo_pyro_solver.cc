/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Pyro Solver: smoke and fire on a sparse grid, by one time step.
 *
 * The state is a volume with the fields as grids, passed through the simulation zone:
 * `density`, `temperature`, `fuel`, `flame`, `heat` and `vel` (velocity at the voxel centers, for
 * rendering and motion blur). `pyro_vel_face` keeps the velocity on the voxel faces and
 * `pyro_pressure` the pressure, so the next step continues exactly.
 *
 * Each step only a box around the active voxels and the sources is simulated, padded by how far
 * things can move; the domain can be very large without cost. Per substep:
 * 1. Sources from points (Pyro Source): density, temperature, fuel and flame, added or by maximum,
 *    and velocity pulled towards the source velocity.
 * 2. Combustion: fuel above the ignition temperature burns. It makes heat, flame and smoke and
 *    expands the gas.
 * 3. Forces: buoyancy, vorticity confinement, disturbance, turbulence and shredding.
 * 4. Pressure projection, with walls, a ground plane and colliders, and the gas expansion.
 * 5. Advection of all fields with MacCormack or semi-Lagrangian steps.
 * 6. Cooling, dissipation and flame decay.
 */

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/Dense.h>
#endif

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_bvh.hh"
#include "BKE_geometry_set.hh"
#include "BKE_lib_id.hh"
#include "BKE_mesh.hh"
#include "BKE_volume.hh"
#include "BKE_volume_grid.hh"
#include "BKE_volume_openvdb.hh"

#include "node_geo_fx_collider.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_solver_cc {

enum AdvectionMode : int {
  ADVECT_SEMI_LAGRANGIAN = 0,
  ADVECT_MACCORMACK = 1,
};

enum SourceOperation : int {
  SOURCE_MAXIMUM = 0,
  SOURCE_ADD = 1,
};

static const EnumPropertyItem advection_items[] = {
    {ADVECT_SEMI_LAGRANGIAN,
     "SEMI_LAGRANGIAN",
     0,
     N_("Semi-Lagrangian"),
     N_("Fast and stable, softer details")},
    {ADVECT_MACCORMACK,
     "MACCORMACK",
     0,
     N_("MacCormack"),
     N_("Sharper details, about three times the advection cost")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem source_items[] = {
    {SOURCE_MAXIMUM,
     "MAXIMUM",
     0,
     N_("Maximum"),
     N_("Fields become at least the source values, so a source never makes more than it holds")},
    {SOURCE_ADD, "ADD", 0, N_("Add"), N_("Source values are added per second")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Volume"_ustr)
      .supported_type(GeometryComponent::Type::Volume)
      .description("The pyro fields of the previous step. Connect the simulation zone; empty on "
                   "the first frame");
  b.add_output<decl::Geometry>("Volume"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .description("Time step. Connect the Delta Time of the simulation zone");
  b.add_input<decl::Geometry>("Source"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Points from Pyro Source with `density`, `temperature`, `fuel`, `flame`, "
                   "`velocity` and `pscale` attributes");
  {
    auto &p = b.add_panel("Container"_ustr);
    p.add_input<decl::Float>("Voxel Size"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Size of the voxels. Half the size is about ten times slower");
    p.add_input<decl::Vector>("Domain Min"_ustr)
        .default_value(float3(-5.0f, -5.0f, 0.0f))
        .subtype(PROP_TRANSLATION)
        .description("Lower corner of the largest box the pyro may fill. Only the active part is "
                     "simulated, so this can be large");
    p.add_input<decl::Vector>("Domain Max"_ustr)
        .default_value(float3(5.0f, 5.0f, 10.0f))
        .subtype(PROP_TRANSLATION)
        .description("Upper corner of the largest box the pyro may fill");
    p.add_input<decl::Bool>("Closed Boundaries"_ustr)
        .default_value(false)
        .description("The domain sides and top are walls. When off, smoke flows out of them");
    p.add_input<decl::Bool>("Ground Plane"_ustr)
        .default_value(true)
        .description("The bottom of the domain is a wall");
    p.add_input<decl::Int>("Padding"_ustr)
        .default_value(4)
        .min(1)
        .max(64)
        .description("Empty voxels kept around the active ones, so fast smoke has room to move");
  }
  {
    auto &p = b.add_panel("Sources"_ustr).default_closed(true);
    p.add_input<decl::Menu>("Source Operation"_ustr)
        .static_items(source_items)
        .default_value(SOURCE_MAXIMUM)
        .optional_label();
    p.add_input<decl::Float>("Density Scale"_ustr).default_value(1.0f).min(0.0f);
    p.add_input<decl::Float>("Temperature Scale"_ustr).default_value(1.0f).min(0.0f);
    p.add_input<decl::Float>("Fuel Scale"_ustr).default_value(1.0f).min(0.0f);
    p.add_input<decl::Float>("Velocity Pull"_ustr)
        .default_value(4.0f)
        .min(0.0f)
        .description("How fast the velocity in the source becomes the source velocity, per "
                     "second");
  }
  {
    auto &p = b.add_panel("Smoke"_ustr).default_closed(true);
    p.add_input<decl::Float>("Buoyancy Lift"_ustr)
        .default_value(2.0f)
        .description("Upward acceleration per unit of temperature, in m/s^2");
    p.add_input<decl::Vector>("Buoyancy Direction"_ustr)
        .default_value(float3(0.0f, 0.0f, 1.0f))
        .description("Direction hot gas rises in");
    p.add_input<decl::Float>("Smoke Weight"_ustr)
        .default_value(0.0f)
        .description("Downward acceleration per unit of density. Heavy smoke sinks and spreads");
    p.add_input<decl::Float>("Ambient Temperature"_ustr)
        .default_value(0.0f)
        .description("Temperature of the surrounding air, with no lift");
    p.add_input<decl::Float>("Dissipation"_ustr)
        .default_value(0.1f)
        .min(0.0f)
        .description("How fast the smoke thins out, per second");
    p.add_input<decl::Float>("Cooling Rate"_ustr)
        .default_value(0.6f)
        .min(0.0f)
        .description("How fast the temperature falls to the ambient temperature, per second");
  }
  {
    auto &p = b.add_panel("Combustion"_ustr).default_closed(true);
    p.add_input<decl::Bool>("Enable Combustion"_ustr).default_value(true);
    p.add_input<decl::Float>("Ignition Temperature"_ustr)
        .default_value(0.1f)
        .description("Fuel burns where the temperature is above this");
    p.add_input<decl::Float>("Burn Rate"_ustr)
        .default_value(0.9f)
        .min(0.0f)
        .description("Fraction of the fuel that burns per tenth of a second");
    p.add_input<decl::Float>("Fuel Inefficiency"_ustr)
        .default_value(0.3f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("Fraction of the burnt fuel that becomes smoke instead of disappearing");
    p.add_input<decl::Float>("Temperature Output"_ustr)
        .default_value(0.3f)
        .min(0.0f)
        .description("Temperature made per unit of burnt fuel");
    p.add_input<decl::Float>("Gas Release"_ustr)
        .default_value(10.0f)
        .min(0.0f)
        .description("How much the gas expands per unit of burnt fuel. Makes fire billow out");
    p.add_input<decl::Float>("Flame Lifespan"_ustr)
        .default_value(0.4f)
        .min(0.001f)
        .description("Seconds the flame field lasts after burning, which sets the flame height");
  }
  {
    auto &p = b.add_panel("Shape"_ustr).default_closed(true);
    p.add_input<decl::Float>("Confinement"_ustr)
        .default_value(0.3f)
        .min(0.0f)
        .description("Vorticity confinement: keeps small swirls alive for curly detail");
    p.add_input<decl::Float>("Disturbance"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Random pushes in blocks of voxels where there is temperature, breaking up "
                     "smooth smoke");
    p.add_input<decl::Float>("Disturbance Block Size"_ustr)
        .default_value(0.2f)
        .min(0.001f)
        .subtype(PROP_DISTANCE);
    p.add_input<decl::Float>("Turbulence"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Large swirling noise where there is temperature");
    p.add_input<decl::Float>("Turbulence Size"_ustr)
        .default_value(1.0f)
        .min(0.001f)
        .subtype(PROP_DISTANCE);
    p.add_input<decl::Float>("Shredding"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .description("Tears hot gas apart along temperature edges, for licking flames");
    p.add_input<decl::Int>("Seed"_ustr).default_value(0);
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Closed mesh the smoke flows around. Use Object Info in relative space");
    p.add_input<decl::Geometry>("Previous Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("The collision geometry of the previous frame, so an animated collider "
                     "pushes the smoke");
  }
  {
    auto &p = b.add_panel("Solver"_ustr).default_closed(true);
    p.add_input<decl::Menu>("Advection"_ustr)
        .static_items(advection_items)
        .default_value(ADVECT_MACCORMACK)
        .optional_label();
    p.add_input<decl::Int>("Max Substeps"_ustr)
        .default_value(1)
        .min(1)
        .max(64)
        .description("Substeps for fast gas, as Houdini's default one is usually enough: the "
                     "advection is stable at any speed. Each substep costs a full step");
    p.add_input<decl::Float>("CFL Condition"_ustr)
        .default_value(2.0f)
        .min(0.1f)
        .description("Voxels the fastest gas may move per substep");
    p.add_input<decl::Int>("Pressure Iterations"_ustr)
        .default_value(40)
        .min(1)
        .max(2000)
        .description("Iterations of the pressure solve. The previous pressure is the start, so "
                     "few are needed");
  }
}

#ifdef WITH_OPENVDB

struct Settings {
  float dt;
  float dx;
  float3 domain_min;
  int3 domain_cells;
  bool closed;
  bool ground;
  int padding;
  SourceOperation source_op;
  float density_scale, temperature_scale, fuel_scale, velocity_pull;
  float lift;
  float3 lift_direction;
  float weight;
  float ambient;
  float dissipation, cooling;
  bool combustion;
  float ignition, burn_rate, inefficiency, temperature_output, gas_release, flame_lifespan;
  float confinement, disturbance, disturbance_block, turbulence, turbulence_size, shredding;
  int seed;
  AdvectionMode advection;
  int max_substeps;
  float cfl;
  int pressure_iterations;
};

/** The dense part of the domain that is simulated. Index (x, y, z) has z changing fastest, like
 * OpenVDB's dense layout. */
struct Box {
  int3 lo;
  int3 n;
  int64_t cells() const
  {
    return int64_t(n.x) * n.y * n.z;
  }
  int64_t cell(const int x, const int y, const int z) const
  {
    return (int64_t(x) * n.y + y) * n.z + z;
  }
  bool inside(const int3 &c) const
  {
    return c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < n.x && c.y < n.y && c.z < n.z;
  }
  int3 face_dims(const int axis) const
  {
    int3 d = n;
    d[axis] += 1;
    return d;
  }
  static int64_t face(const int3 &d, const int x, const int y, const int z)
  {
    return (int64_t(x) * d.y + y) * d.z + z;
  }
};

using FaceField = std::array<Array<float>, 3>;


static const int3 offsets6[6] = {
    {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1}};

/* -------------------------------------------------------------------- */
/** \name Grid input and output
 * \{ */

static openvdb::math::Transform::Ptr make_transform(const Settings &s)
{
  openvdb::math::Transform::Ptr t = openvdb::math::Transform::createLinearTransform(s.dx);
  const float3 center = s.domain_min + 0.5f * s.dx;
  t->postTranslate(openvdb::Vec3d(center.x, center.y, center.z));
  return t;
}

static openvdb::CoordBBox box_bbox(const Box &box, const int3 extra = int3(0))
{
  return openvdb::CoordBBox(openvdb::Coord(box.lo.x, box.lo.y, box.lo.z),
                            openvdb::Coord(box.lo.x + box.n.x - 1 + extra.x,
                                           box.lo.y + box.n.y - 1 + extra.y,
                                           box.lo.z + box.n.z - 1 + extra.z));
}

template<typename GridT>
static const GridT *find_grid(const Volume *volume,
                              const StringRef name,
                              const Settings &s,
                              bke::VolumeTreeAccessToken &r_token)
{
  if (volume == nullptr) {
    return nullptr;
  }
  const bke::VolumeGridData *data = BKE_volume_grid_find(volume, name);
  if (data == nullptr) {
    return nullptr;
  }
  const GridT *grid = dynamic_cast<const GridT *>(&data->grid(r_token));
  if (grid == nullptr) {
    return nullptr;
  }
  /* A different voxel size, for example after changing the setting: start again. */
  if (std::abs(grid->voxelSize()[0] - double(s.dx)) > 1.0e-6 * s.dx) {
    return nullptr;
  }
  return grid;
}

static void read_scalar(const Volume *volume,
                        const StringRef name,
                        const Settings &s,
                        const Box &box,
                        MutableSpan<float> r_values)
{
  r_values.fill(0.0f);
  bke::VolumeTreeAccessToken token;
  if (const openvdb::FloatGrid *grid = find_grid<openvdb::FloatGrid>(volume, name, s, token)) {
    openvdb::tools::Dense<float, openvdb::tools::LayoutZYX> dense(box_bbox(box), r_values.data());
    openvdb::tools::copyToDense(*grid, dense);
  }
}

static void write_scalar(Volume &volume,
                         const StringRef name,
                         const Settings &s,
                         const Box &box,
                         MutableSpan<float> values,
                         const float tolerance)
{
  openvdb::FloatGrid::Ptr grid = openvdb::FloatGrid::create(0.0f);
  grid->setGridClass(openvdb::GRID_FOG_VOLUME);
  grid->setTransform(make_transform(s));
  openvdb::tools::Dense<float, openvdb::tools::LayoutZYX> dense(box_bbox(box), values.data());
  openvdb::tools::copyFromDense(dense, *grid, tolerance);
  BKE_volume_grid_add_vdb(volume, name, std::move(grid));
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Sampling
 * \{ */

/** Trilinear sample of an array with the given dims at continuous index coordinates. Outside is
 * clamped to the border when `clamp` is set, else zero. */
static float sample(const Span<float> field, const int3 &d, const float3 &g, const bool clamp)
{
  const float3 f0 = math::floor(g);
  const int3 base = int3(f0);
  const float3 f = g - f0;
  if (base.x >= 0 && base.y >= 0 && base.z >= 0 && base.x + 1 < d.x && base.y + 1 < d.y &&
      base.z + 1 < d.z)
  {
    /* Fast path away from the borders: no clamping. */
    const int64_t sy = d.z;
    const int64_t sx = int64_t(d.y) * d.z;
    const float *p = field.data() + base.x * sx + base.y * sy + base.z;
    const float c00 = p[0] + (p[1] - p[0]) * f.z;
    const float c01 = p[sy] + (p[sy + 1] - p[sy]) * f.z;
    const float c10 = p[sx] + (p[sx + 1] - p[sx]) * f.z;
    const float c11 = p[sx + sy] + (p[sx + sy + 1] - p[sx + sy]) * f.z;
    const float c0 = c00 + (c01 - c00) * f.y;
    const float c1 = c10 + (c11 - c10) * f.y;
    return c0 + (c1 - c0) * f.x;
  }
  float result = 0.0f;
  for (int k = 0; k < 2; k++) {
    for (int j = 0; j < 2; j++) {
      for (int i = 0; i < 2; i++) {
        int3 c = base + int3(i, j, k);
        if (clamp) {
          c = math::clamp(c, int3(0), d - 1);
        }
        else if (c.x < 0 || c.y < 0 || c.z < 0 || c.x >= d.x || c.y >= d.y || c.z >= d.z) {
          continue;
        }
        const float w = (i ? f.x : 1.0f - f.x) * (j ? f.y : 1.0f - f.y) * (k ? f.z : 1.0f - f.z);
        result += w * field[Box::face(d, c.x, c.y, c.z)];
      }
    }
  }
  return result;
}

/** Velocity at a point in cell coordinates (cell centers at integers). */
static float3 sample_velocity(const Box &box, const FaceField &u, const float3 &c)
{
  float3 v;
  for (const int axis : IndexRange(3)) {
    float3 g = c;
    g[axis] += 0.5f;
    v[axis] = sample(u[axis], box.face_dims(axis), g, true);
  }
  return v;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Advection
 * \{ */

/**
 * Departure points of a grid with `dims`, whose sample `(x, y, z)` sits at cell coordinates
 * `(x, y, z) + offset`, traced through the velocity by `scale` (dt / dx, negative to trace
 * forward). Computed once per substep and shared by all fields on that grid.
 */
static Array<float3> trace_grid(const Box &box,
                                const FaceField &u,
                                const float scale,
                                const int3 &dims,
                                const float3 &offset)
{
  Array<float3> result(int64_t(dims.x) * dims.y * dims.z);
  threading::parallel_for(IndexRange(dims.x), 1, [&](const IndexRange range) {
    for (const int x : range) {
      for (const int y : IndexRange(dims.y)) {
        for (const int z : IndexRange(dims.z)) {
          const float3 c = float3(x, y, z) + offset;
          /* Second order: velocity at the midpoint. */
          const float3 mid = c - sample_velocity(box, u, c) * (0.5f * scale);
          result[Box::face(dims, x, y, z)] = c - sample_velocity(box, u, mid) * scale - offset;
        }
      }
    }
  });
  return result;
}

struct Traces {
  int3 dims;
  Array<float3> back;
  /** Only for MacCormack. */
  Array<float3> forward;
};

static Traces make_traces(const Box &box,
                          const FaceField &u,
                          const float scale,
                          const int3 &dims,
                          const float3 &offset,
                          const bool maccormack)
{
  Traces t;
  t.dims = dims;
  t.back = trace_grid(box, u, scale, dims, offset);
  if (maccormack) {
    /* The forward path mirrors the backward one, exact for steady flow and half the cost of
     * tracing it again. */
    t.forward.reinitialize(t.back.size());
    threading::parallel_for(IndexRange(dims.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(dims.y)) {
          for (const int z : IndexRange(dims.z)) {
            const int64_t i = Box::face(dims, x, y, z);
            t.forward[i] = 2.0f * float3(x, y, z) - t.back[i];
          }
        }
      }
    });
  }
  return t;
}

/** Advect a field along precomputed traces, semi-Lagrangian or MacCormack. */
static void advect(const Traces &t, const bool clamp, const Span<float> src, MutableSpan<float> dst)
{
  const int3 &dims = t.dims;
  const int64_t num = dst.size();
  threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      dst[i] = sample(src, dims, t.back[i], clamp);
    }
  });
  if (t.forward.is_empty()) {
    return;
  }
  /* MacCormack: advect the result back, correct by half the error, and clamp to the values
   * around the departure point so it does not overshoot. */
  Array<float> back(num);
  threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      back[i] = sample(dst, dims, t.forward[i], clamp);
    }
  });
  threading::parallel_for(IndexRange(num), 4096, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const float corrected = dst[i] + 0.5f * (src[i] - back[i]);
      const int3 base = int3(math::floor(t.back[i]));
      float lo = std::numeric_limits<float>::max();
      float hi = -std::numeric_limits<float>::max();
      for (const int k : IndexRange(8)) {
        int3 n = base + int3(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        float value = 0.0f;
        if (clamp) {
          n = math::clamp(n, int3(0), dims - 1);
          value = src[Box::face(dims, n.x, n.y, n.z)];
        }
        else if (n.x >= 0 && n.y >= 0 && n.z >= 0 && n.x < dims.x && n.y < dims.y && n.z < dims.z)
        {
          value = src[Box::face(dims, n.x, n.y, n.z)];
        }
        lo = std::min(lo, value);
        hi = std::max(hi, value);
      }
      dst[i] = std::clamp(corrected, lo, hi);
    }
  });
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Pressure
 * \{ */

enum CellKind : uint8_t { Fluid = 0, Solid = 1, Air = 2 };

/** Kind of a cell, also outside the box: the domain walls, the ground, or open air. */
static uint8_t cell_kind(const Box &box,
                         const Span<uint8_t> kinds,
                         const int3 &c,
                         const Settings &s)
{
  if (box.inside(c)) {
    return kinds[box.cell(c.x, c.y, c.z)];
  }
  const int3 global = c + box.lo;
  const bool outside_domain = math::reduce_min(global) < 0 ||
                              global.x >= s.domain_cells.x || global.y >= s.domain_cells.y ||
                              global.z >= s.domain_cells.z;
  if (outside_domain) {
    if (s.ground && global.z < 0) {
      return Solid;
    }
    return s.closed ? Solid : Air;
  }
  return Air;
}

static float dot(const Span<float> a, const Span<float> b)
{
  return threading::parallel_reduce(
      a.index_range(),
      65536,
      0.0,
      [&](const IndexRange range, double sum) {
        for (const int64_t i : range) {
          sum += double(a[i]) * b[i];
        }
        return sum;
      },
      std::plus<>());
}

/**
 * Multigrid preconditioner for the pressure solve: a V-cycle over coarser and coarser grids, each
 * cell of a coarser level covering 2x2x2 cells. Coarse levels carry the correction across the
 * whole region in a few iterations, where Gauss-Seidel alone only spreads it a cell per sweep.
 * The smoothing is red-black Gauss-Seidel, before (red, black) and after (black, red), and the
 * restriction is the transpose of the prolongation, so the preconditioner stays symmetric for
 * conjugate gradients.
 */
struct MGLevel {
  int3 n;
  /** Number of non-solid neighbors, zero for cells that are not fluid. */
  Array<uint8_t> diagonal;
  /** Fluid neighbor index or -1, six per cell. */
  Array<int> neighbor;
  Array<float> b;
  Array<float> x;
  Array<float> r;
  int64_t cells() const
  {
    return int64_t(n.x) * n.y * n.z;
  }
  int64_t cell(const int x, const int y, const int z) const
  {
    return (int64_t(x) * n.y + y) * n.z + z;
  }
};

class Multigrid {
 public:
  Vector<MGLevel> levels;

  /** `fluid` and the neighbor kinds outside the box come from the fine level. */
  Multigrid(const Box &box, const Span<uint8_t> kinds, const Settings &s)
  {
    /* Finest level. */
    Array<bool> fluid(box.cells());
    for (const int64_t i : IndexRange(box.cells())) {
      fluid[i] = kinds[i] == Fluid;
    }
    int factor = 1;
    while (true) {
      MGLevel level;
      level.n = factor == 1 ? box.n : (box.n + factor - 1) / factor;
      const int64_t num = level.cells();
      level.diagonal.reinitialize(num);
      level.neighbor.reinitialize(num * 6);
      level.b.reinitialize(num);
      level.x.reinitialize(num);
      level.r.reinitialize(num);
      Array<bool> level_fluid(num, false);
      if (factor == 1) {
        level_fluid.as_mutable_span().copy_from(fluid);
      }
      else {
        /* A coarse cell is fluid when any of its fine cells is. */
        const MGLevel &fine = levels.last();
        const Span<uint8_t> fine_diag = fine.diagonal;
        for (const int x : IndexRange(fine.n.x)) {
          for (const int y : IndexRange(fine.n.y)) {
            for (const int z : IndexRange(fine.n.z)) {
              if (fine_diag[fine.cell(x, y, z)] > 0) {
                level_fluid[level.cell(x / 2, y / 2, z / 2)] = true;
              }
            }
          }
        }
      }
      threading::parallel_for(IndexRange(level.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(level.n.y)) {
            for (const int z : IndexRange(level.n.z)) {
              const int64_t i = level.cell(x, y, z);
              uint8_t diag = 0;
              for (const int k : IndexRange(6)) {
                const int3 c = int3(x, y, z) + offsets6[k];
                int nb = -1;
                bool solid;
                if (c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < level.n.x && c.y < level.n.y &&
                    c.z < level.n.z)
                {
                  const int64_t j = level.cell(c.x, c.y, c.z);
                  solid = !level_fluid[j];
                  if (!solid) {
                    nb = int(j);
                  }
                }
                else {
                  /* Outside the box: what the fine cell next to the shared face is. */
                  const int axis = k / 2;
                  int3 fine_c = int3(x, y, z) * factor;
                  fine_c[axis] = offsets6[k][axis] > 0 ? c[axis] * factor :
                                                         int3(x, y, z)[axis] * factor - 1;
                  solid = cell_kind(box, kinds, fine_c, s) == Solid;
                }
                level.neighbor[i * 6 + k] = nb;
                diag += !solid;
              }
              level.diagonal[i] = level_fluid[i] ? diag : 0;
            }
          }
        }
      });
      levels.append(std::move(level));
      if (math::reduce_min(levels.last().n) <= 3 || levels.last().cells() <= 512 ||
          levels.size() >= 12)
      {
        break;
      }
      factor *= 2;
    }
  }

  /** Apply the preconditioner: z = M^-1 r. */
  void apply(const Span<float> r, MutableSpan<float> z)
  {
    MGLevel &top = levels[0];
    top.b.as_mutable_span().copy_from(r);
    vcycle(0);
    z.copy_from(top.x);
  }

 private:
  static void smooth(MGLevel &l, const int color)
  {
    threading::parallel_for(IndexRange(l.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(l.n.y)) {
          for (int z = (x + y + color) & 1; z < l.n.z; z += 2) {
            const int64_t i = l.cell(x, y, z);
            if (l.diagonal[i] == 0) {
              continue;
            }
            float sum = l.b[i];
            for (const int k : IndexRange(6)) {
              const int j = l.neighbor[i * 6 + k];
              if (j >= 0) {
                sum += l.x[j];
              }
            }
            l.x[i] = sum / float(l.diagonal[i]);
          }
        }
      }
    });
  }

  void vcycle(const int index)
  {
    MGLevel &l = levels[index];
    l.x.fill(0.0f);
    if (index == levels.size() - 1) {
      /* Coarsest: many symmetric sweeps. */
      for ([[maybe_unused]] const int i : IndexRange(8)) {
        smooth(l, 0);
        smooth(l, 1);
      }
      for ([[maybe_unused]] const int i : IndexRange(8)) {
        smooth(l, 1);
        smooth(l, 0);
      }
      return;
    }
    smooth(l, 0);
    smooth(l, 1);
    /* Residual, restricted: the coarse right hand side is half the sum of the fine residuals,
     * from the Laplacian on twice the spacing. */
    MGLevel &c = levels[index + 1];
    threading::parallel_for(IndexRange(l.cells()), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        if (l.diagonal[i] == 0) {
          l.r[i] = 0.0f;
          continue;
        }
        float ax = float(l.diagonal[i]) * l.x[i];
        for (const int k : IndexRange(6)) {
          const int j = l.neighbor[i * 6 + k];
          if (j >= 0) {
            ax -= l.x[j];
          }
        }
        l.r[i] = l.b[i] - ax;
      }
    });
    threading::parallel_for(IndexRange(c.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(c.n.y)) {
          for (const int z : IndexRange(c.n.z)) {
            float sum = 0.0f;
            for (int fx = 2 * x; fx < std::min(2 * x + 2, l.n.x); fx++) {
              for (int fy = 2 * y; fy < std::min(2 * y + 2, l.n.y); fy++) {
                for (int fz = 2 * z; fz < std::min(2 * z + 2, l.n.z); fz++) {
                  sum += l.r[l.cell(fx, fy, fz)];
                }
              }
            }
            c.b[c.cell(x, y, z)] = 0.5f * sum;
          }
        }
      }
    });
    vcycle(index + 1);
    /* Prolongation: each fine cell takes its coarse cell's correction. */
    threading::parallel_for(IndexRange(l.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(l.n.y)) {
          for (const int z : IndexRange(l.n.z)) {
            const int64_t i = l.cell(x, y, z);
            if (l.diagonal[i] > 0) {
              l.x[i] += c.x[c.cell(x / 2, y / 2, z / 2)];
            }
          }
        }
      }
    });
    smooth(l, 1);
    smooth(l, 0);
  }
};

/**
 * Make the velocity divergence free, or as divergent as `target` asks (1/s). With p scaled by
 * dt / dx, u -= p(hi) - p(lo), and per fluid cell sum over non-solid neighbors (p_c - p_n) =
 * target * dx - outflow. `pressure` is the start and the result.
 */
static void project(const Box &box,
                    const Span<uint8_t> kinds,
                    const Span<float> target,
                    const Settings &s,
                    FaceField &u,
                    MutableSpan<float> pressure)
{
  const int64_t num = box.cells();
  /* Neighbor table: index of the fluid neighbor or -1, and whether the face is open. */
  Array<int64_t> neighbor(num * 6);
  Array<uint8_t> diagonal(num);
  threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
    for (const int x : range) {
      for (const int y : IndexRange(box.n.y)) {
        for (const int z : IndexRange(box.n.z)) {
          const int64_t i = box.cell(x, y, z);
          uint8_t diag = 0;
          for (const int k : IndexRange(6)) {
            const int3 c = int3(x, y, z) + offsets6[k];
            const uint8_t kind = cell_kind(box, kinds, c, s);
            neighbor[i * 6 + k] = (kind == Fluid) ? box.cell(c.x, c.y, c.z) : -1;
            diag += kind != Solid;
          }
          diagonal[i] = kinds[i] == Fluid ? diag : 0;
        }
      }
    }
  });
  Array<float> rhs(num, 0.0f);
  threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
    for (const int x : range) {
      for (const int y : IndexRange(box.n.y)) {
        for (const int z : IndexRange(box.n.z)) {
          const int64_t i = box.cell(x, y, z);
          if (kinds[i] != Fluid) {
            continue;
          }
          float outflow = 0.0f;
          for (const int axis : IndexRange(3)) {
            const int3 d = box.face_dims(axis);
            int3 hi(x, y, z);
            hi[axis] += 1;
            outflow += u[axis][Box::face(d, hi.x, hi.y, hi.z)] - u[axis][Box::face(d, x, y, z)];
          }
          rhs[i] = target[i] * s.dx - outflow;
        }
      }
    }
  });
  const auto apply = [&](const Span<float> p, MutableSpan<float> result) {
    threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        if (diagonal[i] == 0) {
          result[i] = 0.0f;
          continue;
        }
        float sum = float(diagonal[i]) * p[i];
        for (const int k : IndexRange(6)) {
          const int64_t j = neighbor[i * 6 + k];
          if (j >= 0) {
            sum -= p[j];
          }
        }
        result[i] = sum;
      }
    });
  };
  Array<float> r(num);
  Array<float> z(num);
  Array<float> d(num);
  Array<float> q(num);
  for (const int64_t i : IndexRange(num)) {
    if (diagonal[i] == 0) {
      pressure[i] = 0.0f;
    }
  }
  apply(pressure, q);
  threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      r[i] = rhs[i] - q[i];
    }
  });
  /* Red-black symmetric Gauss-Seidel preconditioner. */
  const auto sweep = [&](const int color) {
    threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(box.n.y)) {
          for (int zz = (x + y + color) & 1; zz < box.n.z; zz += 2) {
            const int64_t i = box.cell(x, y, zz);
            if (diagonal[i] == 0) {
              continue;
            }
            float sum = r[i];
            for (const int k : IndexRange(6)) {
              const int64_t j = neighbor[i * 6 + k];
              if (j >= 0) {
                sum += z[j];
              }
            }
            z[i] = sum / float(diagonal[i]);
          }
        }
      }
    });
  };
  /* Multigrid for regions that are not tiny, where it needs far fewer iterations. */
  std::optional<Multigrid> multigrid;
  if (num > 4096) {
    multigrid.emplace(box, kinds, s);
  }
  const auto precondition = [&]() {
    if (multigrid) {
      multigrid->apply(r, z);
      return;
    }
    z.fill(0.0f);
    sweep(0);
    sweep(1);
    sweep(0);
  };
  precondition();
  d.as_mutable_span().copy_from(z);
  float rz = dot(r, z);
  const float tolerance = 1.0e-4f * std::max(1.0f, std::sqrt(dot(rhs, rhs)));
  for ([[maybe_unused]] const int iteration : IndexRange(s.pressure_iterations)) {
    if (std::sqrt(dot(r, r)) < tolerance) {
      break;
    }
    apply(d, q);
    const float dq = dot(d, q);
    if (dq == 0.0f) {
      break;
    }
    const float alpha = rz / dq;
    threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        pressure[i] += alpha * d[i];
        r[i] -= alpha * q[i];
      }
    });
    precondition();
    const float rz_new = dot(r, z);
    const float beta = rz_new / rz;
    rz = rz_new;
    threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        d[i] = z[i] + beta * d[i];
      }
    });
  }
  /* Subtract the gradient on faces between non-solid cells. */
  for (const int axis : IndexRange(3)) {
    const int3 fd = box.face_dims(axis);
    threading::parallel_for(IndexRange(fd.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(fd.y)) {
          for (const int z : IndexRange(fd.z)) {
            const int3 hi(x, y, z);
            int3 lo = hi;
            lo[axis] -= 1;
            const uint8_t a = cell_kind(box, kinds, lo, s);
            const uint8_t b = cell_kind(box, kinds, hi, s);
            if (a == Solid || b == Solid || (a != Fluid && b != Fluid)) {
              continue;
            }
            const float pa = a == Fluid ? pressure[box.cell(lo.x, lo.y, lo.z)] : 0.0f;
            const float pb = b == Fluid ? pressure[box.cell(hi.x, hi.y, hi.z)] : 0.0f;
            u[axis][Box::face(fd, x, y, z)] -= pb - pa;
          }
        }
      }
    });
  }
}

/** Velocity into walls, the ground and colliders becomes the wall's velocity. */
static void enforce_walls(const Box &box,
                          const Span<uint8_t> kinds,
                          const Settings &s,
                          const FaceField *solid_velocity,
                          FaceField &u)
{
  for (const int axis : IndexRange(3)) {
    const int3 fd = box.face_dims(axis);
    threading::parallel_for(IndexRange(fd.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(fd.y)) {
          for (const int z : IndexRange(fd.z)) {
            const int3 hi(x, y, z);
            int3 lo = hi;
            lo[axis] -= 1;
            if (cell_kind(box, kinds, lo, s) == Solid || cell_kind(box, kinds, hi, s) == Solid) {
              const int64_t f = Box::face(fd, x, y, z);
              u[axis][f] = solid_velocity ? (*solid_velocity)[axis][f] : 0.0f;
            }
          }
        }
      }
    });
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Step
 * \{ */

struct Fields {
  Array<float> density, temperature, fuel, flame, heat, pressure;
  FaceField u;
};

struct SourcePoints {
  Span<float3> positions;
  VArraySpan<float> density, temperature, fuel, flame, pscale;
  VArraySpan<float3> velocity;
};

/** Gather the source points into cells: the weighted source values and a weight per cell. */
struct RasterizedSource {
  Array<float> weight, density, temperature, fuel, flame;
  Array<float3> velocity;
};

static RasterizedSource rasterize(const Box &box, const SourcePoints &src, const Settings &s)
{
  RasterizedSource r;
  const int64_t num = box.cells();
  r.weight = Array<float>(num, 0.0f);
  r.density = Array<float>(num, 0.0f);
  r.temperature = Array<float>(num, 0.0f);
  r.fuel = Array<float>(num, 0.0f);
  r.flame = Array<float>(num, 0.0f);
  r.velocity = Array<float3>(num, float3(0.0f));
  /* Splat by slabs of x, each thread writes its own cells. */
  threading::parallel_for(IndexRange(box.n.x), 4, [&](const IndexRange range) {
    for (const int64_t p : src.positions.index_range()) {
      const float radius = std::max(src.pscale[p], s.dx * 0.75f);
      const float3 c = (src.positions[p] - s.domain_min) / s.dx - 0.5f - float3(box.lo);
      const float rc = radius / s.dx;
      const int3 lo = math::max(int3(math::floor(c - rc)), int3(0));
      const int3 hi = math::min(int3(math::ceil(c + rc)), box.n - 1);
      if (hi.x < int(range.first()) || lo.x > int(range.last())) {
        continue;
      }
      for (int x = std::max(lo.x, int(range.first())); x <= std::min(hi.x, int(range.last())); x++)
      {
        for (int y = lo.y; y <= hi.y; y++) {
          for (int z = lo.z; z <= hi.z; z++) {
            const float dist = math::distance(float3(x, y, z), c) / rc;
            if (dist >= 1.0f) {
              continue;
            }
            const float w = 1.0f - dist * dist;
            const int64_t i = box.cell(x, y, z);
            r.weight[i] += w;
            r.density[i] += w * src.density[p];
            r.temperature[i] += w * src.temperature[p];
            r.fuel[i] += w * src.fuel[p];
            r.flame[i] += w * src.flame[p];
            r.velocity[i] += w * src.velocity[p];
          }
        }
      }
    }
  });
  threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      const float w = r.weight[i];
      if (w > 0.0f) {
        r.density[i] /= w;
        r.temperature[i] /= w;
        r.fuel[i] /= w;
        r.flame[i] /= w;
        r.velocity[i] /= w;
        /* Coverage, so soft edges source less. */
        r.weight[i] = std::min(w, 1.0f);
      }
    }
  });
  return r;
}

/** Velocity at the cell centers, from the faces. */
static float3 cell_velocity(const Box &box, const FaceField &u, const int x, const int y, const int z)
{
  float3 v;
  for (const int axis : IndexRange(3)) {
    const int3 d = box.face_dims(axis);
    int3 hi(x, y, z);
    hi[axis] += 1;
    v[axis] = 0.5f * (u[axis][Box::face(d, x, y, z)] + u[axis][Box::face(d, hi.x, hi.y, hi.z)]);
  }
  return v;
}

/** Add a force given at the cell centers to the faces. */
static void add_cell_force(const Box &box, const Span<float3> force, const float dt, FaceField &u)
{
  for (const int axis : IndexRange(3)) {
    const int3 d = box.face_dims(axis);
    threading::parallel_for(IndexRange(d.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(d.y)) {
          for (const int z : IndexRange(d.z)) {
            int3 lo(x, y, z);
            lo[axis] -= 1;
            const int3 hi(x, y, z);
            float f = 0.0f;
            int count = 0;
            if (box.inside(lo)) {
              f += force[box.cell(lo.x, lo.y, lo.z)][axis];
              count++;
            }
            if (box.inside(hi)) {
              f += force[box.cell(hi.x, hi.y, hi.z)][axis];
              count++;
            }
            if (count > 0) {
              u[axis][Box::face(d, x, y, z)] += f / float(count) * dt;
            }
          }
        }
      }
    });
  }
}

static float3 noise_vector(const float3 &p, const float t)
{
  return float3(noise::perlin_signed(float4(p.x, p.y, p.z, t)),
                noise::perlin_signed(float4(p.x + 31.7f, p.y - 13.1f, p.z + 7.3f, t)),
                noise::perlin_signed(float4(p.x - 5.9f, p.y + 23.3f, p.z - 17.7f, t)));
}

static void step(const Box &box,
                 Fields &f,
                 const Span<uint8_t> kinds,
                 const FaceField *solid_velocity,
                 const RasterizedSource *source,
                 const Settings &s,
                 const float time)
{
  const int64_t num = box.cells();
  /* Substeps from the fastest gas. */
  float max_speed = 0.0f;
  for (const int axis : IndexRange(3)) {
    for (const float v : f.u[axis]) {
      max_speed = std::max(max_speed, std::abs(v));
    }
  }
  max_speed += std::abs(s.lift) * 2.0f * s.dt;
  const int substeps = std::clamp(
      int(std::ceil(max_speed * s.dt / (s.dx * s.cfl))), 1, s.max_substeps);
  const float dt = s.dt / float(substeps);
  Array<float> scratch(num);
  Array<float> divergence(num);
  Array<float3> force(num);

  for (const int substep : IndexRange(substeps)) {
    const float t = time + float(substep) * dt;
    /* 1. Sources. */
    if (source) {
      threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
        for (const int64_t i : range) {
          const float w = source->weight[i];
          if (w <= 0.0f || kinds[i] == Solid) {
            continue;
          }
          const auto apply = [&](float &value, const float src, const float scale) {
            const float target = src * scale;
            if (s.source_op == SOURCE_ADD) {
              value += target * w * dt;
            }
            else {
              value = std::max(value, target * w);
            }
          };
          apply(f.density[i], source->density[i], s.density_scale);
          apply(f.temperature[i], source->temperature[i], s.temperature_scale);
          apply(f.fuel[i], source->fuel[i], s.fuel_scale);
          f.flame[i] = std::max(f.flame[i], source->flame[i] * w);
        }
      });
      /* Velocity pulled towards the source velocity on the faces. */
      if (s.velocity_pull > 0.0f) {
        const float pull = 1.0f - std::exp(-s.velocity_pull * dt);
        for (const int axis : IndexRange(3)) {
          const int3 d = box.face_dims(axis);
          threading::parallel_for(IndexRange(d.x), 1, [&](const IndexRange range) {
            for (const int x : range) {
              for (const int y : IndexRange(d.y)) {
                for (const int z : IndexRange(d.z)) {
                  int3 lo(x, y, z);
                  lo[axis] -= 1;
                  const int3 hi(x, y, z);
                  float w = 0.0f;
                  float v = 0.0f;
                  for (const int3 &c : {lo, hi}) {
                    if (box.inside(c)) {
                      const int64_t i = box.cell(c.x, c.y, c.z);
                      w += source->weight[i];
                      v += source->weight[i] * source->velocity[i][axis];
                    }
                  }
                  if (w > 0.0f) {
                    float &uf = f.u[axis][Box::face(d, x, y, z)];
                    uf += (v / w - uf) * pull * std::min(w, 1.0f);
                  }
                }
              }
            }
          });
        }
      }
    }

    /* 2. Combustion. */
    divergence.fill(0.0f);
    if (s.combustion) {
      const float burn_fraction = 1.0f - std::pow(std::max(1.0f - s.burn_rate, 0.0f), dt * 10.0f);
      threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
        for (const int64_t i : range) {
          if (f.fuel[i] <= 0.0f || f.temperature[i] < s.ignition) {
            continue;
          }
          const float burned = f.fuel[i] * burn_fraction;
          f.fuel[i] -= burned;
          f.temperature[i] += burned * s.temperature_output;
          f.density[i] += burned * s.inefficiency;
          f.flame[i] = std::max(f.flame[i], std::min(burned / std::max(dt, 1.0e-6f) * 0.1f, 1.0f));
          f.heat[i] = std::max(f.heat[i], std::min(burned * 10.0f, 1.0f));
          /* Expansion per second, from the fuel burnt in this substep. */
          divergence[i] = burned * s.gas_release * 0.01f / std::max(dt, 1.0e-6f);
        }
      });
    }

    /* 3. Forces at the cell centers: buoyancy, confinement, disturbance, turbulence, shred. */
    const float3 up = math::normalize(s.lift_direction);
    threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(box.n.y)) {
          for (const int z : IndexRange(box.n.z)) {
            const int64_t i = box.cell(x, y, z);
            const float hot = f.temperature[i] - s.ambient;
            force[i] = up * (s.lift * hot) - up * (s.weight * f.density[i]);
          }
        }
      }
    });
    const bool any_shape = s.confinement > 0.0f || s.shredding > 0.0f;
    if (any_shape) {
      /* Cell velocities and vorticity, for confinement; temperature gradients for shredding. */
      Array<float3> v(num);
      Array<float3> w(num, float3(0.0f));
      Array<float> w_len(num, 0.0f);
      threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(box.n.y)) {
            for (const int z : IndexRange(box.n.z)) {
              v[box.cell(x, y, z)] = cell_velocity(box, f.u, x, y, z);
            }
          }
        }
      });
      const auto at = [&](const Span<float3> a, int x, int y, int z) {
        x = std::clamp(x, 0, box.n.x - 1);
        y = std::clamp(y, 0, box.n.y - 1);
        z = std::clamp(z, 0, box.n.z - 1);
        return a[box.cell(x, y, z)];
      };
      const float inv2dx = 0.5f / s.dx;
      threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(box.n.y)) {
            for (const int z : IndexRange(box.n.z)) {
              const float3 dvx = (at(v, x + 1, y, z) - at(v, x - 1, y, z)) * inv2dx;
              const float3 dvy = (at(v, x, y + 1, z) - at(v, x, y - 1, z)) * inv2dx;
              const float3 dvz = (at(v, x, y, z + 1) - at(v, x, y, z - 1)) * inv2dx;
              const float3 curl(dvy.z - dvz.y, dvz.x - dvx.z, dvx.y - dvy.x);
              const int64_t i = box.cell(x, y, z);
              w[i] = curl;
              w_len[i] = math::length(curl);
            }
          }
        }
      });
      const auto at_scalar = [&](const Span<float> a, int x, int y, int z) {
        x = std::clamp(x, 0, box.n.x - 1);
        y = std::clamp(y, 0, box.n.y - 1);
        z = std::clamp(z, 0, box.n.z - 1);
        return a[box.cell(x, y, z)];
      };
      threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(box.n.y)) {
            for (const int z : IndexRange(box.n.z)) {
              const int64_t i = box.cell(x, y, z);
              /* Only where there is smoke or heat, so empty air stays calm. */
              const float control = std::min(f.density[i] + std::max(f.temperature[i] - s.ambient,
                                                                       0.0f),
                                              1.0f);
              if (control <= 1.0e-4f) {
                continue;
              }
              if (s.confinement > 0.0f && w_len[i] > 1.0e-6f) {
                const float3 grad((at_scalar(w_len, x + 1, y, z) - at_scalar(w_len, x - 1, y, z)),
                                  (at_scalar(w_len, x, y + 1, z) - at_scalar(w_len, x, y - 1, z)),
                                  (at_scalar(w_len, x, y, z + 1) - at_scalar(w_len, x, y, z - 1)));
                const float glen = math::length(grad);
                if (glen > 1.0e-9f) {
                  force[i] += math::cross(grad / glen, w[i]) * (s.confinement * s.dx * control);
                }
              }
              if (s.shredding > 0.0f) {
                const float3 grad_t(
                    (at_scalar(f.temperature, x + 1, y, z) - at_scalar(f.temperature, x - 1, y, z)) *
                        inv2dx,
                    (at_scalar(f.temperature, x, y + 1, z) - at_scalar(f.temperature, x, y - 1, z)) *
                        inv2dx,
                    (at_scalar(f.temperature, x, y, z + 1) - at_scalar(f.temperature, x, y, z - 1)) *
                        inv2dx);
                const float glen = math::length(grad_t);
                if (glen > 1.0e-6f) {
                  const float3 n = grad_t / glen;
                  const float3 tangential = v[i] - n * math::dot(v[i], n);
                  force[i] += tangential * (s.shredding * std::min(glen * s.dx, 1.0f) * 10.0f);
                }
              }
            }
          }
        }
      });
    }
    if (s.disturbance > 0.0f || s.turbulence > 0.0f) {
      const int frame_seed = int(std::floor(t / std::max(s.dt, 1.0e-6f) + 0.5f)) * 7919 + s.seed;
      threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(box.n.y)) {
            for (const int z : IndexRange(box.n.z)) {
              const int64_t i = box.cell(x, y, z);
              const float hot = std::max(f.temperature[i] - s.ambient, 0.0f);
              const float control = std::min(hot + f.flame[i], 1.0f);
              if (control <= 1.0e-4f) {
                continue;
              }
              const float3 world = s.domain_min +
                                   (float3(int3(x, y, z) + box.lo) + 0.5f) * s.dx;
              if (s.disturbance > 0.0f) {
                const float3 block = math::floor(world / s.disturbance_block);
                const float3 r = noise::hash_float_to_float3(
                                     float4(block.x, block.y, block.z, float(frame_seed))) *
                                     2.0f -
                                 1.0f;
                force[i] += r * (s.disturbance * 10.0f * control);
              }
              if (s.turbulence > 0.0f) {
                force[i] += noise_vector(world / s.turbulence_size + float(s.seed) * 1.7f,
                                         t * 0.5f) *
                            (s.turbulence * 10.0f * control);
              }
            }
          }
        }
      });
    }
    add_cell_force(box, force, dt, f.u);
    enforce_walls(box, kinds, s, solid_velocity, f.u);

    /* 4. Pressure, with the gas expansion as the target divergence. */
    project(box, kinds, divergence, s, f.u, f.pressure);
    enforce_walls(box, kinds, s, solid_velocity, f.u);

    /* 5. Advection. */
    const bool mac = s.advection == ADVECT_MACCORMACK;
    const float scale = dt / s.dx;
    const FaceField u_old = f.u;
    const Traces cell_traces = make_traces(box, u_old, scale, box.n, float3(0.0f), mac);
    for (Array<float> *field : {&f.density, &f.temperature, &f.fuel, &f.flame, &f.heat}) {
      bool any = false;
      for (const float value : *field) {
        if (value != 0.0f) {
          any = true;
          break;
        }
      }
      if (!any) {
        continue;
      }
      advect(cell_traces, false, *field, scratch);
      field->as_mutable_span().copy_from(scratch);
    }
    for (const int axis : IndexRange(3)) {
      float3 offset(0.0f);
      offset[axis] = -0.5f;
      Array<float> advected(f.u[axis].size());
      const Traces face_traces = make_traces(box, u_old, scale, box.face_dims(axis), offset, mac);
      advect(face_traces, true, u_old[axis], advected);
      f.u[axis] = std::move(advected);
    }
    enforce_walls(box, kinds, s, solid_velocity, f.u);

    /* 6. Cooling, dissipation, flame decay. Solids hold nothing. */
    const float keep_density = std::exp(-s.dissipation * dt);
    const float keep_temperature = std::exp(-s.cooling * dt);
    const float keep_flame = std::exp(-dt / s.flame_lifespan);
    threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
      for (const int64_t i : range) {
        if (kinds[i] == Solid) {
          f.density[i] = f.temperature[i] = f.fuel[i] = f.flame[i] = f.heat[i] = 0.0f;
          continue;
        }
        f.density[i] = std::max(f.density[i] * keep_density, 0.0f);
        f.temperature[i] = s.ambient + (f.temperature[i] - s.ambient) * keep_temperature;
        f.flame[i] = std::max(f.flame[i] * keep_flame, 0.0f);
        f.heat[i] = std::max(f.heat[i] * keep_flame, 0.0f);
        f.fuel[i] = std::max(f.fuel[i], 0.0f);
      }
    });
  }
}

/** \} */

/** Voxel bounding box of the active voxels of a grid, in domain index space. */
static std::optional<openvdb::CoordBBox> active_bbox(const Volume *volume,
                                                     const StringRef name,
                                                     const Settings &s)
{
  bke::VolumeTreeAccessToken token;
  const openvdb::FloatGrid *grid = find_grid<openvdb::FloatGrid>(volume, name, s, token);
  if (grid == nullptr || grid->activeVoxelCount() == 0) {
    return std::nullopt;
  }
  return grid->evalActiveVoxelBoundingBox();
}

static void moving_collider_velocity(const Mesh &current,
                                     const Mesh *previous,
                                     const float dt,
                                     Array<float3> &r_velocity)
{
  r_velocity = Array<float3>(current.verts_num, float3(0.0f));
  if (previous && previous->verts_num == current.verts_num && dt > 0.0f) {
    for (const int v : IndexRange(current.verts_num)) {
      r_velocity[v] = (current.vert_positions()[v] - previous->vert_positions()[v]) / dt;
    }
  }
}

/** Seconds simulated so far, kept as metadata of the pressure grid, for animated noise. */
static float read_time(const Volume *volume, const Settings &s)
{
  bke::VolumeTreeAccessToken token;
  if (const openvdb::FloatGrid *grid = find_grid<openvdb::FloatGrid>(
          volume, "pyro_pressure", s, token))
  {
    if (const openvdb::FloatMetadata::ConstPtr meta =
            grid->getMetadata<openvdb::FloatMetadata>("pyro_time"))
    {
      return meta->value();
    }
  }
  return 0.0f;
}

/** Grow a mask by `reach` cells, one axis at a time. */
static void dilate(const Box &box, MutableSpan<bool> mask, const int reach)
{
  Array<bool> tmp(mask.size());
  for (const int axis : IndexRange(3)) {
    threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(box.n.y)) {
          for (const int z : IndexRange(box.n.z)) {
            bool found = false;
            int3 c(x, y, z);
            const int center = c[axis];
            for (int o = -reach; o <= reach && !found; o++) {
              c[axis] = center + o;
              if (c[axis] >= 0 && c[axis] < box.n[axis]) {
                found = mask[box.cell(c.x, c.y, c.z)];
              }
            }
            tmp[box.cell(x, y, z)] = found;
          }
        }
      }
    });
    mask.copy_from(tmp);
  }
}

#endif /* WITH_OPENVDB */

static void node_geo_exec(GeoNodeExecParams params)
{
#ifdef WITH_OPENVDB
  GeometrySet state = params.extract_input<GeometrySet>("Volume"_ustr);
  const GeometrySet source_set = params.extract_input<GeometrySet>("Source"_ustr);
  const GeometrySet collision_set = fx::collision_geometry(params.extract_input<GeometrySet>("Collision Geometry"_ustr));
  const GeometrySet previous_collision_set = fx::collision_geometry(
      params.extract_input<GeometrySet>("Previous Collision Geometry"_ustr));
  Settings s;
  s.dt = std::max(params.extract_input<float>("Delta Time"_ustr), 0.0f);
  s.dx = std::max(params.extract_input<float>("Voxel Size"_ustr), 0.001f);
  const float3 dmin = params.extract_input<float3>("Domain Min"_ustr);
  const float3 dmax = params.extract_input<float3>("Domain Max"_ustr);
  s.domain_min = math::min(dmin, dmax);
  s.domain_cells = math::max(int3(math::ceil((math::max(dmin, dmax) - s.domain_min) / s.dx - 1.0e-3f)),
                             int3(1));
  s.closed = params.extract_input<bool>("Closed Boundaries"_ustr);
  s.ground = params.extract_input<bool>("Ground Plane"_ustr);
  s.padding = std::max(params.extract_input<int>("Padding"_ustr), 1);
  s.source_op = params.extract_input<SourceOperation>("Source Operation"_ustr);
  s.density_scale = params.extract_input<float>("Density Scale"_ustr);
  s.temperature_scale = params.extract_input<float>("Temperature Scale"_ustr);
  s.fuel_scale = params.extract_input<float>("Fuel Scale"_ustr);
  s.velocity_pull = std::max(params.extract_input<float>("Velocity Pull"_ustr), 0.0f);
  s.lift = params.extract_input<float>("Buoyancy Lift"_ustr);
  s.lift_direction = params.extract_input<float3>("Buoyancy Direction"_ustr);
  if (math::length_squared(s.lift_direction) < 1.0e-12f) {
    s.lift_direction = float3(0.0f, 0.0f, 1.0f);
  }
  s.weight = params.extract_input<float>("Smoke Weight"_ustr);
  s.ambient = params.extract_input<float>("Ambient Temperature"_ustr);
  s.dissipation = std::max(params.extract_input<float>("Dissipation"_ustr), 0.0f);
  s.cooling = std::max(params.extract_input<float>("Cooling Rate"_ustr), 0.0f);
  s.combustion = params.extract_input<bool>("Enable Combustion"_ustr);
  s.ignition = params.extract_input<float>("Ignition Temperature"_ustr);
  s.burn_rate = std::clamp(params.extract_input<float>("Burn Rate"_ustr), 0.0f, 1.0f);
  s.inefficiency = std::clamp(params.extract_input<float>("Fuel Inefficiency"_ustr), 0.0f, 1.0f);
  s.temperature_output = std::max(params.extract_input<float>("Temperature Output"_ustr), 0.0f);
  s.gas_release = std::max(params.extract_input<float>("Gas Release"_ustr), 0.0f);
  s.flame_lifespan = std::max(params.extract_input<float>("Flame Lifespan"_ustr), 0.001f);
  s.confinement = std::max(params.extract_input<float>("Confinement"_ustr), 0.0f);
  s.disturbance = std::max(params.extract_input<float>("Disturbance"_ustr), 0.0f);
  s.disturbance_block = std::max(params.extract_input<float>("Disturbance Block Size"_ustr),
                                 0.001f);
  s.turbulence = std::max(params.extract_input<float>("Turbulence"_ustr), 0.0f);
  s.turbulence_size = std::max(params.extract_input<float>("Turbulence Size"_ustr), 0.001f);
  s.shredding = std::max(params.extract_input<float>("Shredding"_ustr), 0.0f);
  s.seed = params.extract_input<int>("Seed"_ustr);
  s.advection = params.extract_input<AdvectionMode>("Advection"_ustr);
  s.max_substeps = std::max(params.extract_input<int>("Max Substeps"_ustr), 1);
  s.cfl = std::max(params.extract_input<float>("CFL Condition"_ustr), 0.1f);
  s.pressure_iterations = std::max(params.extract_input<int>("Pressure Iterations"_ustr), 1);

  const Volume *previous = state.get_volume();
  if (s.dt == 0.0f) {
    params.set_output("Volume"_ustr, std::move(state));
    return;
  }

  /* The box to simulate: the active voxels and the sources, padded. */
  openvdb::CoordBBox region;
  for (const StringRef name : {"density", "temperature", "fuel", "flame"}) {
    if (const std::optional<openvdb::CoordBBox> b = active_bbox(previous, name, s)) {
      region.expand(*b);
    }
  }
  const PointCloud *source_points = source_set.get_pointcloud();
  SourcePoints source;
  if (source_points && source_points->totpoint > 0) {
    const bke::AttributeAccessor a = source_points->attributes();
    source.positions = source_points->positions();
    source.density = VArraySpan<float>(
        *a.lookup_or_default<float>("density", AttrDomain::Point, 0.0f));
    source.temperature = VArraySpan<float>(
        *a.lookup_or_default<float>("temperature", AttrDomain::Point, 0.0f));
    source.fuel = VArraySpan<float>(
        *a.lookup_or_default<float>("fuel", AttrDomain::Point, 0.0f));
    source.flame = VArraySpan<float>(
        *a.lookup_or_default<float>("flame", AttrDomain::Point, 0.0f));
    source.pscale = VArraySpan<float>(
        *a.lookup_or_default<float>("pscale", AttrDomain::Point, s.dx));
    source.velocity = VArraySpan<float3>(
        *a.lookup_or_default<float3>("velocity", AttrDomain::Point, float3(0.0f)));
    for (const int64_t p : source.positions.index_range()) {
      const float3 c = (source.positions[p] - s.domain_min) / s.dx - 0.5f;
      const float r = std::max(source.pscale[p], s.dx) / s.dx + 1.0f;
      region.expand(openvdb::CoordBBox(
          openvdb::Coord(int(std::floor(c.x - r)), int(std::floor(c.y - r)), int(std::floor(c.z - r))),
          openvdb::Coord(int(std::ceil(c.x + r)), int(std::ceil(c.y + r)), int(std::ceil(c.z + r)))));
    }
  }
  if (region.empty()) {
    params.set_output("Volume"_ustr, std::move(state));
    return;
  }
  /* Room for what can move this step. */
  float max_speed = 0.0f;
  {
    bke::VolumeTreeAccessToken token;
    if (const openvdb::Vec3SGrid *vel = find_grid<openvdb::Vec3SGrid>(
            previous, "pyro_vel_face", s, token))
    {
      for (auto iter = vel->cbeginValueOn(); iter; ++iter) {
        const openvdb::Vec3s &v = *iter;
        max_speed = std::max({max_speed, std::abs(v.x()), std::abs(v.y()), std::abs(v.z())});
      }
    }
  }
  const int pad = s.padding + int(std::ceil(max_speed * s.dt / s.dx));
  region.expand(pad);
  region.intersect(openvdb::CoordBBox(
      openvdb::Coord(0, 0, 0),
      openvdb::Coord(s.domain_cells.x - 1, s.domain_cells.y - 1, s.domain_cells.z - 1)));
  if (region.empty()) {
    params.set_output("Volume"_ustr, std::move(state));
    return;
  }
  Box box;
  box.lo = int3(region.min().x(), region.min().y(), region.min().z());
  box.n = int3(region.dim().x(), region.dim().y(), region.dim().z());
  if (double(box.n.x) * box.n.y * box.n.z > 64.0e6) {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("The active region has too many voxels, increase the voxel "
                                  "size or make the domain smaller"));
    params.set_output("Volume"_ustr, std::move(state));
    return;
  }
  const int64_t num = box.cells();

  /* Read the state. */
  Fields f;
  for (Array<float> *field : {&f.density, &f.temperature, &f.fuel, &f.flame, &f.heat, &f.pressure})
  {
    field->reinitialize(num);
  }
  read_scalar(previous, "density", s, box, f.density);
  read_scalar(previous, "temperature", s, box, f.temperature);
  read_scalar(previous, "fuel", s, box, f.fuel);
  read_scalar(previous, "flame", s, box, f.flame);
  read_scalar(previous, "heat", s, box, f.heat);
  read_scalar(previous, "pyro_pressure", s, box, f.pressure);
  {
    /* Faces: the lower face of each cell, one more cell on the upper side for the last faces. */
    const int3 n1 = box.n + 1;
    Array<openvdb::Vec3s> faces(int64_t(n1.x) * n1.y * n1.z, openvdb::Vec3s(0.0f));
    bke::VolumeTreeAccessToken token;
    if (const openvdb::Vec3SGrid *vel = find_grid<openvdb::Vec3SGrid>(
            previous, "pyro_vel_face", s, token))
    {
      openvdb::tools::Dense<openvdb::Vec3s, openvdb::tools::LayoutZYX> dense(
          box_bbox(box, int3(1)), faces.data());
      openvdb::tools::copyToDense(*vel, dense);
    }
    for (const int axis : IndexRange(3)) {
      const int3 d = box.face_dims(axis);
      f.u[axis].reinitialize(int64_t(d.x) * d.y * d.z);
      threading::parallel_for(IndexRange(d.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(d.y)) {
            for (const int z : IndexRange(d.z)) {
              f.u[axis][Box::face(d, x, y, z)] =
                  faces[(int64_t(x) * n1.y + y) * n1.z + z][axis];
            }
          }
        }
      });
    }
  }

  /* Colliders: cells inside the closed mesh, with the mesh velocity on the faces next to them. */
  Array<uint8_t> kinds(num, uint8_t(Fluid));
  std::optional<FaceField> solid_velocity;
  if (const Mesh *collider = collision_set.get_mesh()) {
    if (collider->faces_num > 0) {
      const bke::bvh::Tree &tree = collider->bvh_tris();
      static const float3 directions[3] = {math::normalize(float3(0.3172f, 0.5413f, 0.7790f)),
                                           math::normalize(float3(-0.6837f, 0.2129f, 0.6980f)),
                                           math::normalize(float3(0.4381f, -0.8516f, 0.2878f))};
      const Bounds<float3> bounds = *bounds::min_max(collider->vert_positions());
      threading::parallel_for(IndexRange(box.n.x), 1, [&](const IndexRange range) {
        for (const int x : range) {
          for (const int y : IndexRange(box.n.y)) {
            for (const int z : IndexRange(box.n.z)) {
              const float3 p = s.domain_min + (float3(int3(x, y, z) + box.lo) + 0.5f) * s.dx;
              if (math::reduce_min(p - bounds.min) < 0.0f ||
                  math::reduce_min(bounds.max - p) < 0.0f)
              {
                continue;
              }
              int votes = 0;
              for (const float3 &dir : directions) {
                int crossings = 0;
                tree.ray_intersect_all(bke::bvh::Ray(p, dir),
                                       [&](const bke::bvh::RayHit & /*hit*/) { crossings++; });
                votes += crossings % 2;
              }
              if (votes >= 2) {
                kinds[box.cell(x, y, z)] = Solid;
              }
            }
          }
        }
      });
      Array<float3> vertex_velocity;
      moving_collider_velocity(
          *collider, previous_collision_set.get_mesh(), s.dt, vertex_velocity);
      solid_velocity.emplace();
      for (const int axis : IndexRange(3)) {
        const int3 d = box.face_dims(axis);
        (*solid_velocity)[axis] = Array<float>(int64_t(d.x) * d.y * d.z, 0.0f);
        threading::parallel_for(IndexRange(d.x), 1, [&](const IndexRange range) {
          for (const int x : range) {
            for (const int y : IndexRange(d.y)) {
              for (const int z : IndexRange(d.z)) {
                int3 lo(x, y, z);
                lo[axis] -= 1;
                const int3 hi(x, y, z);
                const bool next_to_solid = (box.inside(lo) &&
                                            kinds[box.cell(lo.x, lo.y, lo.z)] == Solid) ||
                                           (box.inside(hi) &&
                                            kinds[box.cell(hi.x, hi.y, hi.z)] == Solid);
                if (!next_to_solid) {
                  continue;
                }
                float3 offset(0.5f);
                offset[axis] = 0.0f;
                const float3 p = s.domain_min + (float3(int3(x, y, z) + box.lo) + offset) * s.dx;
                if (const std::optional<bke::bvh::ClosestPointResult> nearest = tree.closest_point(
                        p, s.dx * 2.0f))
                {
                  const int3 &tri = collider->corner_tris()[nearest->index];
                  const Span<int> cv = collider->corner_verts();
                  const float3 v = vertex_velocity[cv[tri[0]]] * nearest->bary_coord[0] +
                                   vertex_velocity[cv[tri[1]]] * nearest->bary_coord[1] +
                                   vertex_velocity[cv[tri[2]]] * nearest->bary_coord[2];
                  (*solid_velocity)[axis][Box::face(d, x, y, z)] = v[axis];
                }
              }
            }
          }
        });
      }
    }
  }

  std::optional<RasterizedSource> rasterized;
  if (!source.positions.is_empty()) {
    rasterized = rasterize(box, source, s);
  }
  const float time = read_time(previous, s);
  step(box,
       f,
       kinds,
       solid_velocity ? &*solid_velocity : nullptr,
       rasterized ? &*rasterized : nullptr,
       s,
       time);

  /* Write the new state. Velocity is kept only near_mask smoke, heat and fuel, so the region stays
   * small. */
  Array<bool> near_mask(num);
  threading::parallel_for(IndexRange(num), 8192, [&](const IndexRange range) {
    for (const int64_t i : range) {
      near_mask[i] = f.density[i] > 1.0e-4f || std::abs(f.temperature[i] - s.ambient) > 1.0e-4f ||
                f.fuel[i] > 1.0e-4f || f.flame[i] > 1.0e-4f;
    }
  });
  dilate(box, near_mask, 2);
  Volume *volume = BKE_id_new_nomain<Volume>(nullptr);
  write_scalar(*volume, "density", s, box, f.density, 1.0e-4f);
  write_scalar(*volume, "temperature", s, box, f.temperature, 1.0e-4f);
  write_scalar(*volume, "flame", s, box, f.flame, 1.0e-4f);
  write_scalar(*volume, "heat", s, box, f.heat, 1.0e-4f);
  write_scalar(*volume, "fuel", s, box, f.fuel, 1.0e-4f);
  for (const int64_t i : IndexRange(num)) {
    if (!near_mask[i]) {
      f.pressure[i] = 0.0f;
    }
  }
  write_scalar(*volume, "pyro_pressure", s, box, f.pressure, 1.0e-7f);
  if (bke::VolumeGridData *pressure_grid = BKE_volume_grid_find_for_write(volume, "pyro_pressure")) {
    bke::VolumeTreeAccessToken token;
    pressure_grid->grid_for_write(token).insertMeta("pyro_time",
                                                   openvdb::FloatMetadata(time + s.dt));
  }
  {
    const int3 n1 = box.n + 1;
    Array<openvdb::Vec3s> faces(int64_t(n1.x) * n1.y * n1.z, openvdb::Vec3s(0.0f));
    Array<openvdb::Vec3s> centers(num, openvdb::Vec3s(0.0f));
    threading::parallel_for(IndexRange(n1.x), 1, [&](const IndexRange range) {
      for (const int x : range) {
        for (const int y : IndexRange(n1.y)) {
          for (const int z : IndexRange(n1.z)) {
            /* A face is kept when a cell next to it is near_mask the smoke. */
            const int3 c(std::min(x, box.n.x - 1), std::min(y, box.n.y - 1), std::min(z, box.n.z - 1));
            if (!near_mask[box.cell(c.x, c.y, c.z)]) {
              continue;
            }
            openvdb::Vec3s v(0.0f);
            for (const int axis : IndexRange(3)) {
              const int3 d = box.face_dims(axis);
              if (x < d.x && y < d.y && z < d.z) {
                v[axis] = f.u[axis][Box::face(d, x, y, z)];
              }
            }
            faces[(int64_t(x) * n1.y + y) * n1.z + z] = v;
            if (x < box.n.x && y < box.n.y && z < box.n.z) {
              const float3 cv = cell_velocity(box, f.u, x, y, z);
              centers[box.cell(x, y, z)] = openvdb::Vec3s(cv.x, cv.y, cv.z);
            }
          }
        }
      }
    });
    openvdb::Vec3SGrid::Ptr face_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
    face_grid->setTransform(make_transform(s));
    openvdb::tools::Dense<openvdb::Vec3s, openvdb::tools::LayoutZYX> face_dense(
        box_bbox(box, int3(1)), faces.data());
    openvdb::tools::copyFromDense(face_dense, *face_grid, openvdb::Vec3s(1.0e-5f));
    BKE_volume_grid_add_vdb(*volume, "pyro_vel_face", std::move(face_grid));
    openvdb::Vec3SGrid::Ptr vel_grid = openvdb::Vec3SGrid::create(openvdb::Vec3s(0.0f));
    vel_grid->setTransform(make_transform(s));
    vel_grid->setVectorType(openvdb::VEC_CONTRAVARIANT_RELATIVE);
    openvdb::tools::Dense<openvdb::Vec3s, openvdb::tools::LayoutZYX> vel_dense(box_bbox(box),
                                                                                centers.data());
    openvdb::tools::copyFromDense(vel_dense, *vel_grid, openvdb::Vec3s(1.0e-5f));
    BKE_volume_grid_add_vdb(*volume, "vel", std::move(vel_grid));
  }
  GeometrySet result = std::move(state);
  result.replace_volume(volume);
  params.set_output("Volume"_ustr, std::move(result));
#else
  node_geo_exec_with_missing_openvdb(params);
#endif
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodePyroSolver"_ustr);
  ntype.ui_name = "Pyro Solver";
  ntype.ui_description =
      "Simulate smoke and fire on a sparse grid by one time step. Use it inside a simulation "
      "zone, with points from Pyro Source";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_solver_cc
