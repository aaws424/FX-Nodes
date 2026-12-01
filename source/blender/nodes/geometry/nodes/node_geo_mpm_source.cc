/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * MPM Source: fills the inside of a closed mesh with material points for the MPM Solver and
 * stores the material on every point, so several materials can be joined and solved together.
 * Points given as input are used as they are, for example from Distribute Points in Volume.
 */

#include "BLI_array.hh"
#include "BLI_math_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_pointcloud.hh"

#include "RNA_enum_types.hh"

#include "node_geo_flip.hh"
#include "node_geo_mpm.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_mpm_source_cc {

using mpm::Model;
using mpm::Preset;

static const EnumPropertyItem preset_items[] = {
    {int(Preset::Water), "WATER", 0, N_("Water"), N_("Liquid that only resists compression")},
    {int(Preset::Snow), "SNOW", 0, N_("Snow"), N_("Packs, breaks into chunks and gets harder")},
    {int(Preset::Sand), "SAND", 0, N_("Sand"), N_("Dry grains that pile up and flow")},
    {int(Preset::Soil), "SOIL", 0, N_("Soil"), N_("Grains with a little cohesion, holds edges")},
    {int(Preset::Mud), "MUD", 0, N_("Mud"), N_("Thick paste that flows slowly and holds shape")},
    {int(Preset::Concrete),
     "CONCRETE",
     0,
     N_("Concrete"),
     N_("Stiff and brittle, cracks and crumbles on impact")},
    {int(Preset::Jelly), "JELLY", 0, N_("Jelly"), N_("Soft elastic material that wobbles")},
    {int(Preset::Rubber), "RUBBER", 0, N_("Rubber"), N_("Stiff elastic material that bounces")},
    {int(Preset::Metal), "METAL", 0, N_("Metal"), N_("Heavy, bends and stays bent")},
    {int(Preset::Custom), "CUSTOM", 0, N_("Custom"), N_("Use the values in the Custom panel")},
    {0, nullptr, 0, nullptr, nullptr},
};

static const EnumPropertyItem model_items[] = {
    {int(Model::Elastic), "ELASTIC", 0, N_("Elastic"), N_("Springs back to its shape")},
    {int(Model::Snow), "SNOW", 0, N_("Snow"), N_("Elastic until a limit, then packs and breaks")},
    {int(Model::Granular),
     "GRANULAR",
     0,
     N_("Granular"),
     N_("Grains held by friction (Drucker-Prager)")},
    {int(Model::Fluid), "FLUID", 0, N_("Fluid"), N_("Only resists a change of volume")},
    {int(Model::Plastic),
     "PLASTIC",
     0,
     N_("Plastic"),
     N_("Bends permanently past the yield stress (von Mises)")},
    {0, nullptr, 0, nullptr, nullptr},
};

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Closed mesh whose inside is filled with material, or points to use as they "
                   "are");
  b.add_input<decl::Menu>("Material"_ustr)
      .static_items(preset_items)
      .default_value(MenuValue(Preset::Snow))
      .optional_label()
      .description("Material preset");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Distance between points. Use the same value in the MPM Solver");
  b.add_input<decl::Vector>("Velocity"_ustr)
      .subtype(PROP_VELOCITY)
      .description("Starting velocity");
  b.add_input<decl::Float>("Stiffness Scale"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .description("Multiplies the stiffness and incompressibility of the material");
  b.add_input<decl::Float>("Jitter"_ustr)
      .default_value(0.5f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Random offset of the points, as a fraction of the separation");
  b.add_input<decl::Int>("Seed"_ustr);
  {
    auto &p = b.add_panel("Custom"_ustr).default_closed(true);
    p.add_input<decl::Menu>("Model"_ustr)
        .static_items(model_items)
        .default_value(MenuValue(Model::Elastic))
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("How the material responds to deformation");
    p.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(1.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Kilograms per cubic meter");
    p.add_input<decl::Float>("Stiffness"_ustr)
        .default_value(5.0e4f)
        .min(0.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Resistance to shearing and stretching, in pascals (Young's modulus)");
    p.add_input<decl::Float>("Incompressibility"_ustr)
        .default_value(5.0e4f)
        .min(0.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Resistance to compression, in pascals (bulk modulus)");
    p.add_input<decl::Float>("Friction Angle"_ustr)
        .default_value(30.0f)
        .min(0.0f)
        .max(80.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Granular: steepest slope in degrees a pile can hold");
    p.add_input<decl::Float>("Cohesion"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(0.2f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Granular: how much the grains stick together under tension");
    p.add_input<decl::Float>("Hardening"_ustr)
        .default_value(10.0f)
        .min(0.0f)
        .max(50.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Snow: how much harder it gets when packed");
    p.add_input<decl::Float>("Critical Compression"_ustr)
        .default_value(0.025f)
        .min(0.0f)
        .max(0.5f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Snow: how far it can be squashed before it stays deformed");
    p.add_input<decl::Float>("Critical Stretch"_ustr)
        .default_value(0.0075f)
        .min(0.0f)
        .max(0.5f)
        .subtype(PROP_FACTOR)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Snow: how far it can be stretched before it breaks");
    p.add_input<decl::Float>("Yield Stress"_ustr)
        .default_value(1.0e4f)
        .min(0.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Plastic: stress in pascals where it starts to bend permanently");
    p.add_input<decl::Float>("Viscosity"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .usage_by_menu("Material"_ustr, int(Preset::Custom))
        .description("Resistance to flowing, in pascal seconds");
  }
  b.add_output<decl::Geometry>("Points"_ustr).propagate_all_geometry();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet input = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Preset preset = params.extract_input<Preset>("Material"_ustr);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float3 velocity = params.extract_input<float3>("Velocity"_ustr);
  const float stiffness_scale = std::max(params.extract_input<float>("Stiffness Scale"_ustr),
                                         0.0f);
  const float jitter = std::clamp(params.extract_input<float>("Jitter"_ustr), 0.0f, 1.0f);
  const int seed = params.extract_input<int>("Seed"_ustr);

  mpm::Material m = mpm::preset_material(preset);
  if (preset == Preset::Custom) {
    m.model = params.extract_input<Model>("Model"_ustr);
    m.density = std::max(params.extract_input<float>("Density"_ustr), 1.0f);
    m.stiffness = std::max(params.extract_input<float>("Stiffness"_ustr), 0.0f);
    m.incompressibility = std::max(params.extract_input<float>("Incompressibility"_ustr), 0.0f);
    m.friction_angle = std::clamp(params.extract_input<float>("Friction Angle"_ustr), 0.0f, 80.0f);
    m.cohesion = std::clamp(params.extract_input<float>("Cohesion"_ustr), 0.0f, 0.2f);
    m.hardening = std::clamp(params.extract_input<float>("Hardening"_ustr), 0.0f, 50.0f);
    m.critical_compression = std::clamp(
        params.extract_input<float>("Critical Compression"_ustr), 0.0f, 0.5f);
    m.critical_stretch = std::clamp(params.extract_input<float>("Critical Stretch"_ustr),
                                    0.0f,
                                    0.5f);
    m.yield_stress = std::max(params.extract_input<float>("Yield Stress"_ustr), 0.0f);
    m.viscosity = std::max(params.extract_input<float>("Viscosity"_ustr), 0.0f);
  }
  m.stiffness *= stiffness_scale;
  m.incompressibility *= stiffness_scale;

  Vector<float3> positions;
  if (const Mesh *mesh = input.get_mesh()) {
    if (mesh->faces_num > 0) {
      const std::optional<Vector<float3>> filled = flip::fill_mesh(
          *mesh, separation, jitter, seed, 20'000'000);
      if (!filled) {
        params.error_message_add(NodeWarningType::Error,
                                 TIP_("Too many points, increase the particle separation"));
        params.set_output("Points"_ustr, GeometrySet());
        return;
      }
      positions.extend(*filled);
    }
  }
  if (const PointCloud *points = input.get_pointcloud()) {
    positions.extend(points->positions());
  }
  if (positions.is_empty()) {
    params.set_output("Points"_ustr, GeometrySet());
    return;
  }

  PointCloud *pointcloud = bke::pointcloud_new_no_attributes(PointCloudType::Points,
                                                                positions.size());
  bke::MutableAttributeAccessor attributes = pointcloud->attributes_for_write();
  attributes.add("position", AttrDomain::Point, bke::AttrType::Float3, bke::AttributeInitConstruct());
  pointcloud->positions_for_write().copy_from(positions);
  const auto fill_float3 = [&](const StringRef name, const float3 value) {
    bke::SpanAttributeWriter<float3> writer = attributes.lookup_or_add_for_write_only_span<float3>(
        name, AttrDomain::Point);
    writer.span.fill(value);
    writer.finish();
  };
  const auto fill_float = [&](const StringRef name, const float value) {
    bke::SpanAttributeWriter<float> writer = attributes.lookup_or_add_for_write_only_span<float>(
        name, AttrDomain::Point);
    writer.span.fill(value);
    writer.finish();
  };
  bke::SpanAttributeWriter<int> model = attributes.lookup_or_add_for_write_only_span<int>(
      "mpm_model", AttrDomain::Point);
  model.span.fill(int(m.model));
  model.finish();
  fill_float3("velocity", velocity);
  fill_float("radius", separation * 0.5f);
  fill_float("mpm_volume", separation * separation * separation);
  fill_float("density", m.density);
  fill_float("mpm_stiffness", m.stiffness);
  fill_float("mpm_incompressibility", m.incompressibility);
  fill_float("mpm_friction_angle", m.friction_angle);
  fill_float("mpm_cohesion", m.cohesion);
  fill_float("mpm_hardening", m.hardening);
  fill_float("mpm_critical_compression", m.critical_compression);
  fill_float("mpm_critical_stretch", m.critical_stretch);
  fill_float("mpm_yield_stress", m.yield_stress);
  fill_float("viscosity", m.viscosity);
  /* Deformation state: no deformation yet. */
  fill_float3("mpm_F0", float3(1.0f, 0.0f, 0.0f));
  fill_float3("mpm_F1", float3(0.0f, 1.0f, 0.0f));
  fill_float3("mpm_F2", float3(0.0f, 0.0f, 1.0f));
  fill_float("mpm_Jp", 1.0f);
  fill_float("mpm_plastic_strain", 0.0f);
  params.set_output("Points"_ustr, GeometrySet::from_pointcloud(pointcloud));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeMPMSource"_ustr);
  ntype.ui_name = "MPM Source";
  ntype.ui_description =
      "Fill a closed mesh with material points (snow, sand, water, jelly, metal...) for the MPM "
      "Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_mpm_source_cc
