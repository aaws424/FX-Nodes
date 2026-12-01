/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Inputs shared by the Vellum constraint nodes: stiffness options, breaking and plasticity, in
 * panels. Include after `node_geometry_util.hh`.
 */

#include "node_geo_vellum.hh"

namespace blender::nodes::vellum {

inline const EnumPropertyItem break_type_items[] = {
    {BREAK_NONE, "NONE", 0, N_("None"), N_("Never break")},
    {BREAK_STRETCH_RATIO,
     "STRETCH_RATIO",
     0,
     N_("Stretch Ratio"),
     N_("Break when longer than the threshold times the rest length")},
    {BREAK_STRETCH_DISTANCE,
     "STRETCH_DISTANCE",
     0,
     N_("Stretch Distance"),
     N_("Break when stretched or compressed by more than the threshold distance. Works for glue "
        "between touching points, which has almost no rest length")},
    {BREAK_STRETCH_STRESS,
     "STRETCH_STRESS",
     0,
     N_("Stretch Stress"),
     N_("Break when the force on the constraint is larger than the threshold, in newtons")},
    {0, nullptr, 0, nullptr, nullptr},
};

/** Damping and compression, added to the node's stiffness panel. */
template<typename Builder> inline void declare_stiffness_options(Builder &p)
{
  p.template add_input<decl::Float>("Compression Stiffness"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .subtype(PROP_FACTOR)
      .description("Stiffness when shorter than the rest length, as a factor of the stiffness. "
                   "Lower lets the constraint buckle and crumple");
  p.template add_input<decl::Float>("Damping Ratio"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Removes motion along the constraints, for less bouncy and jiggly results");
}

inline void declare_breaking(NodeDeclarationBuilder &b,
                             const BreakType default_type,
                             const float default_threshold)
{
  auto &p = b.add_panel("Breaking"_ustr).default_closed(true);
  p.add_input<decl::Menu>("Break Type"_ustr)
      .static_items(break_type_items)
      .default_value(default_type)
      .optional_label()
      .description("When the constraints break. Broken constraints get the `broken` attribute");
  p.add_input<decl::Float>("Breaking Threshold"_ustr)
      .default_value(default_threshold)
      .evaluated_geometry_field()
      .description("Threshold for the break type, per point. A constraint breaks with the weaker "
                   "of its two points; zero or less on either point never breaks, so parts can "
                   "be made unbreakable with a field");
}

inline void declare_plasticity(NodeDeclarationBuilder &b)
{
  auto &p = b.add_panel("Plasticity"_ustr).default_closed(true);
  p.add_input<decl::Float>("Plastic Threshold"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .subtype(PROP_FACTOR)
      .description("Constraints deformed by more than this fraction of their rest length change "
                   "their rest length, so the shape stays bent or stretched. Zero turns "
                   "plasticity off");
  p.add_input<decl::Float>("Plastic Rate"_ustr)
      .default_value(10.0f)
      .min(0.0f)
      .description("How fast the rest length follows the deformation, per second");
  p.add_input<decl::Float>("Plastic Hardening"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .description("How much stiffer constraints become as they deform plastically");
}

/** Read the options of #declare_stiffness_options, #declare_breaking and #declare_plasticity. */
inline ConstraintOptions read_options(GeoNodeExecParams &params, const bool has_plasticity = true)
{
  ConstraintOptions options;
  options.break_type = params.extract_input<BreakType>("Break Type"_ustr);
  options.compression_scale = std::max(params.extract_input<float>("Compression Stiffness"_ustr),
                                       0.0f);
  options.damping_ratio = std::clamp(params.extract_input<float>("Damping Ratio"_ustr), 0.0f, 1.0f);
  if (has_plasticity) {
    options.plastic_threshold = std::max(params.extract_input<float>("Plastic Threshold"_ustr),
                                         0.0f);
    options.plastic_rate = std::max(params.extract_input<float>("Plastic Rate"_ustr), 0.0f);
    options.plastic_hardening = std::max(params.extract_input<float>("Plastic Hardening"_ustr),
                                         0.0f);
  }
  return options;
}

}  // namespace blender::nodes::vellum
