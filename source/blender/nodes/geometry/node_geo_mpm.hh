/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * Shared code for the MPM nodes: the material models and their presets.
 */

#include <algorithm>
#include <cmath>

namespace blender::nodes::mpm {

/** How a material responds to deformation, stored per point in `mpm_model`. */
enum class Model : int {
  /** Springs back to its shape: jelly, rubber. */
  Elastic = 0,
  /** Elastic until it is squashed or stretched too far, then it stays deformed and gets harder
   * where it is packed (Stomakhin et al. 2013). */
  Snow = 1,
  /** Grains held by friction: sand, soil, concrete with cohesion (Drucker-Prager plasticity). */
  Granular = 2,
  /** Only resists a change of volume: water. */
  Fluid = 3,
  /** Bends and stays bent once it is stressed past its yield stress: metal, mud (von Mises). */
  Plastic = 4,
};

enum class Preset : int {
  Water = 0,
  Snow = 1,
  Sand = 2,
  Soil = 3,
  Mud = 4,
  Concrete = 5,
  Jelly = 6,
  Rubber = 7,
  Metal = 8,
  Custom = 9,
};

/** Material settings, stored per point so different materials can be mixed in one solve. */
struct Material {
  Model model = Model::Elastic;
  /** Kilograms per cubic meter. */
  float density = 1000.0f;
  /** Young's modulus in pascals: how hard it is to shear and stretch. */
  float stiffness = 5.0e4f;
  /** Bulk modulus in pascals: how hard it is to compress. */
  float incompressibility = 5.0e4f;
  /** Degrees, for granular materials. */
  float friction_angle = 30.0f;
  /** Strain the grains hold together under tension, for granular materials. */
  float cohesion = 0.0f;
  /** How much harder snow gets when it is compressed. */
  float hardening = 10.0f;
  /** Snow: how far it can be squashed (fraction) before it stays deformed. */
  float critical_compression = 0.025f;
  /** Snow: how far it can be stretched (fraction) before it breaks or stays deformed. */
  float critical_stretch = 0.0075f;
  /** Plastic: stress in pascals where it starts to bend permanently. */
  float yield_stress = 1.0e4f;
  /** Pascal seconds. */
  float viscosity = 0.0f;
};

/** Values chosen for a stable look at common particle sizes, not measured real world values;
 * real stiffness would need millions of substeps. */
inline Material preset_material(const Preset preset)
{
  Material m;
  switch (preset) {
    case Preset::Water:
      m.model = Model::Fluid;
      m.density = 1000.0f;
      m.stiffness = 0.0f;
      m.incompressibility = 2.0e5f;
      m.viscosity = 0.0f;
      break;
    case Preset::Snow:
      m.model = Model::Snow;
      m.density = 400.0f;
      m.stiffness = 1.4e5f;
      m.incompressibility = 7.8e4f;
      m.hardening = 10.0f;
      m.critical_compression = 0.025f;
      m.critical_stretch = 0.0075f;
      break;
    case Preset::Sand:
      m.model = Model::Granular;
      m.density = 1600.0f;
      m.stiffness = 3.5e5f;
      m.incompressibility = 2.9e5f;
      m.friction_angle = 35.0f;
      m.cohesion = 0.0f;
      break;
    case Preset::Soil:
      m.model = Model::Granular;
      m.density = 1500.0f;
      m.stiffness = 3.0e5f;
      m.incompressibility = 2.5e5f;
      m.friction_angle = 30.0f;
      m.cohesion = 0.003f;
      break;
    case Preset::Mud:
      m.model = Model::Plastic;
      m.density = 1700.0f;
      m.stiffness = 1.0e5f;
      m.incompressibility = 2.0e5f;
      m.yield_stress = 1500.0f;
      m.viscosity = 50.0f;
      break;
    case Preset::Concrete:
      m.model = Model::Granular;
      m.density = 2400.0f;
      m.stiffness = 2.0e6f;
      m.incompressibility = 1.1e6f;
      m.friction_angle = 40.0f;
      m.cohesion = 0.01f;
      break;
    case Preset::Jelly:
      m.model = Model::Elastic;
      m.density = 1000.0f;
      m.stiffness = 5.0e4f;
      m.incompressibility = 4.2e4f;
      m.viscosity = 80.0f;
      break;
    case Preset::Rubber:
      m.model = Model::Elastic;
      m.density = 1100.0f;
      m.stiffness = 2.0e5f;
      m.incompressibility = 6.7e5f;
      m.viscosity = 20.0f;
      break;
    case Preset::Metal:
      m.model = Model::Plastic;
      m.density = 7800.0f;
      m.stiffness = 2.0e7f;
      m.incompressibility = 1.7e7f;
      m.yield_stress = 3.0e5f;
      break;
    case Preset::Custom:
      break;
  }
  return m;
}

/** Lamé parameters from stiffness (Young's modulus) and incompressibility (bulk modulus). */
inline void lame(const float stiffness, const float incompressibility, float &r_mu, float &r_lambda)
{
  /* Poisson ratio 0.3 relation for the shear part, then lambda from the bulk modulus. */
  r_mu = std::max(stiffness, 0.0f) / (2.0f * 1.3f);
  r_lambda = std::max(incompressibility - 2.0f * r_mu / 3.0f, 0.0f);
}

}  // namespace blender::nodes::mpm
