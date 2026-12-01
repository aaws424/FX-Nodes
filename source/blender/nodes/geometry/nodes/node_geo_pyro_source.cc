/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Pyro Source: points with the attributes the Pyro Solver sources from: `density`,
 * `temperature`, `fuel`, `flame`, `velocity` and `pscale` (the radius each point fills).
 *
 * Points are scattered inside a closed mesh, on its surface, or taken from the input points. What
 * they hold follows the Initialize mode: smoke (density and heat), fire (heat, flame and some
 * smoke), fuel (fuel and enough heat to ignite) or custom values.
 */

#include "BLI_math_vector.hh"
#include "BLI_noise.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "node_geo_flip.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_pyro_source_cc {

enum ScatterMode : int {
  SCATTER_VOLUME = 0,
  SCATTER_SURFACE = 1,
  SCATTER_POINTS = 2,
};

enum InitializeMode : int {
  INIT_SMOKE = 0,
  INIT_FIRE = 1,
  INIT_FUEL = 2,
  INIT_CUSTOM = 3,
};

static const EnumPropertyItem mode_items[] = {
    {SCATTER_VOLUME, "VOLUME", 0, N_("Volume Scatter"), N_("Fill the inside of a closed mesh")},
    {SCATTER_SURFACE, "SURFACE", 0, N_("Surface Scatter"), N_("Cover the surface of the mesh")},
    {SCATTER_POINTS, "POINTS", 0, N_("Points"), N_("Use the input points, or the mesh vertices")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem init_items[] = {
    {INIT_SMOKE, "SMOKE", 0, N_("Source Smoke"), N_("Density and temperature")},
    {INIT_FIRE,
     "FIRE",
     0,
     N_("Source Fire"),
     N_("Temperature and flame with a little smoke, burning without fuel")},
    {INIT_FUEL,
     "FUEL",
     0,
     N_("Source Fuel"),
     N_("Fuel and enough temperature to ignite it: the solver's combustion makes the fire")},
    {INIT_CUSTOM, "CUSTOM", 0, N_("Custom"), N_("Exactly the values of the inputs")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Closed mesh to emit from, or points");
  b.add_input<decl::Menu>("Mode"_ustr)
      .static_items(mode_items)
      .default_value(SCATTER_VOLUME)
      .optional_label();
  b.add_input<decl::Menu>("Initialize"_ustr)
      .static_items(init_items)
      .default_value(INIT_FIRE)
      .optional_label();
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Distance between the scattered points. About the voxel size of the solver");
  b.add_input<decl::Float>("Particle Scale"_ustr)
      .default_value(1.5f)
      .min(0.01f)
      .description("Radius each point fills, as a factor of the separation. Stored as `pscale`");
  {
    auto &p = b.add_panel("Attributes"_ustr);
    p.add_input<decl::Float>("Density"_ustr)
        .default_value(1.0f)
        .evaluated_geometry_field()
        .description("Smoke density. Use noise here for patchy smoke");
    p.add_input<decl::Float>("Temperature"_ustr)
        .default_value(1.0f)
        .evaluated_geometry_field()
        .description("Heat, which lifts the gas and ignites fuel");
    p.add_input<decl::Float>("Fuel"_ustr)
        .default_value(1.0f)
        .evaluated_geometry_field()
        .description("Fuel, which burns into heat, flame and smoke");
    p.add_input<decl::Float>("Flame"_ustr)
        .default_value(1.0f)
        .evaluated_geometry_field()
        .description("Visible flame, for shading");
    p.add_input<decl::Vector>("Velocity"_ustr)
        .subtype(PROP_VELOCITY)
        .evaluated_geometry_field()
        .description("Velocity the gas is pushed to in the source");
  }
  {
    auto &p = b.add_panel("Scatter"_ustr).default_closed(true);
    p.add_input<decl::Float>("Jitter"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    p.add_input<decl::Int>("Seed"_ustr).default_value(0);
  }
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry();
}

static Vector<float3> surface_points(const Mesh &mesh, const float separation, const int seed)
{
  Vector<float3> result;
  const Span<float3> positions = mesh.vert_positions();
  const Span<int> corner_verts = mesh.corner_verts();
  const Span<int3> tris = mesh.corner_tris();
  for (const int t : tris.index_range()) {
    const float3 a = positions[corner_verts[tris[t][0]]];
    const float3 b = positions[corner_verts[tris[t][1]]];
    const float3 c = positions[corner_verts[tris[t][2]]];
    const float area = 0.5f * math::length(math::cross(b - a, c - a));
    /* Expected count from the area; the fraction decides one more point at random. */
    const float expected = area / (separation * separation);
    int count = int(expected);
    if (noise::hash_to_float(seed, t, 0x51ed) < expected - float(count)) {
      count++;
    }
    for (const int k : IndexRange(count)) {
      float u = noise::hash_to_float(seed, t, k * 2);
      float v = noise::hash_to_float(seed, t, k * 2 + 1);
      if (u + v > 1.0f) {
        u = 1.0f - u;
        v = 1.0f - v;
      }
      result.append(a + (b - a) * u + (c - a) * v);
    }
  }
  return result;
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet input = params.extract_input<GeometrySet>("Geometry"_ustr);
  const ScatterMode mode = params.extract_input<ScatterMode>("Mode"_ustr);
  const InitializeMode init = params.extract_input<InitializeMode>("Initialize"_ustr);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float scale = std::max(params.extract_input<float>("Particle Scale"_ustr), 0.01f);
  const float jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  const int seed = params.extract_input<int>("Seed"_ustr);
  const Field<float> density_field = params.extract_input<Field<float>>("Density"_ustr);
  const Field<float> temperature_field = params.extract_input<Field<float>>("Temperature"_ustr);
  const Field<float> fuel_field = params.extract_input<Field<float>>("Fuel"_ustr);
  const Field<float> flame_field = params.extract_input<Field<float>>("Flame"_ustr);
  const Field<float3> velocity_field = params.extract_input<Field<float3>>("Velocity"_ustr);

  Vector<float3> positions;
  const Mesh *mesh = input.get_mesh();
  if (mode == SCATTER_POINTS || mesh == nullptr) {
    if (const PointCloud *points = input.get_pointcloud()) {
      positions.extend(points->positions());
    }
    if (mesh) {
      positions.extend(mesh->vert_positions());
    }
  }
  else if (mode == SCATTER_SURFACE) {
    positions = surface_points(*mesh, separation, seed);
  }
  else {
    std::optional<Vector<float3>> filled = flip::fill_mesh(*mesh, separation, jitter, seed);
    if (!filled) {
      params.error_message_add(NodeWarningType::Error,
                               TIP_("Too many points, increase the particle separation"));
      params.set_default_remaining_outputs();
      return;
    }
    positions = std::move(*filled);
  }

  PointCloud *points = bke::pointcloud_new_no_attributes(PointCloudType::Points,
                                                         positions.size());
  points->positions_for_write().copy_from(positions);
  bke::MutableAttributeAccessor attributes = points->attributes_for_write();
  const bke::PointCloudFieldContext context(*points);
  fn::FieldEvaluator evaluator(context, points->totpoint);
  evaluator.add(density_field);
  evaluator.add(temperature_field);
  evaluator.add(fuel_field);
  evaluator.add(flame_field);
  evaluator.add(velocity_field);
  evaluator.evaluate();
  const VArraySpan<float> density = evaluator.get_evaluated<float>(0);
  const VArraySpan<float> temperature = evaluator.get_evaluated<float>(1);
  const VArraySpan<float> fuel = evaluator.get_evaluated<float>(2);
  const VArraySpan<float> flame = evaluator.get_evaluated<float>(3);
  const VArraySpan<float3> velocity = evaluator.get_evaluated<float3>(4);

  const auto write = [&](const StringRef name, const auto &fn) {
    bke::SpanAttributeWriter<float> writer = attributes.lookup_or_add_for_write_only_span<float>(
        name, AttrDomain::Point);
    threading::parallel_for(writer.span.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        writer.span[i] = fn(i);
      }
    });
    writer.finish();
  };
  /* Which fields each mode writes, like the presets of Houdini's Pyro Source. */
  const bool smoke = init == INIT_SMOKE || init == INIT_FIRE || init == INIT_CUSTOM;
  const bool fire = init == INIT_FIRE || init == INIT_CUSTOM;
  const bool fueled = init == INIT_FUEL || init == INIT_CUSTOM;
  write("density", [&](const int i) {
    return smoke ? density[i] * (init == INIT_FIRE ? 0.2f : 1.0f) : 0.0f;
  });
  write("temperature", [&](const int i) {
    /* Fuel needs heat to ignite. */
    return init == INIT_FUEL ? std::max(temperature[i] * 0.5f, 0.2f) : temperature[i];
  });
  write("fuel", [&](const int i) { return fueled ? fuel[i] : 0.0f; });
  write("flame", [&](const int i) { return fire ? flame[i] : 0.0f; });
  write("pscale", [&](const int /*i*/) { return separation * scale; });
  bke::SpanAttributeWriter<float3> v = attributes.lookup_or_add_for_write_only_span<float3>(
      "velocity", AttrDomain::Point);
  v.span.copy_from(velocity);
  v.finish();

  params.set_output("Points"_ustr, GeometrySet::from_pointcloud(points));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodePyroSource"_ustr);
  ntype.ui_name = "Pyro Source";
  ntype.ui_description =
      "Points with smoke, fire or fuel attributes, scattered in or on a mesh, for the Pyro "
      "Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_pyro_source_cc
