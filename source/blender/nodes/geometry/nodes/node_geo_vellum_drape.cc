/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Drape: runs the Vellum Solver for a number of frames without a simulation zone, so
 * cloth settles into a draped starting state. Optionally the draped shape becomes the rest state,
 * so the cloth stays in that shape when the real simulation starts. Use it before the
 * simulation zone.
 */

#include "BLI_array.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_drape_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh set up with Vellum Configure nodes");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Set Rest State"_ustr)
      .default_value(true)
      .description("Make the draped shape the rest state, so it does not spring back");
  {
    auto &p = b.add_panel("Solver"_ustr);
    p.add_input<decl::Int>("Frames"_ustr)
        .default_value(24)
        .min(0)
        .max(10000)
        .description("Number of frames to simulate while draping");
    p.add_input<decl::Int>("Substeps"_ustr).default_value(5).min(1).max(1000);
    p.add_input<decl::Int>("Constraint Iterations"_ustr).default_value(10).min(1).max(1000);
  }
  {
    auto &p = b.add_panel("Forces"_ustr).default_closed(true);
    p.add_input<decl::Vector>("Gravity"_ustr)
        .default_value(float3(0.0f, 0.0f, -9.81f))
        .subtype(PROP_ACCELERATION);
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Geometry>("Collision Geometry"_ustr)
        .supported_type(GeometryComponent::Type::Mesh)
        .description("Mesh to drape onto. Use Object Info in relative space");
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(0.5f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR);
    p.add_input<decl::Bool>("Self Collisions"_ustr).default_value(true);
    p.add_input<decl::Bool>("Ground Plane"_ustr).default_value(false);
    p.add_input<decl::Float>("Ground Position"_ustr).default_value(0.0f).subtype(PROP_DISTANCE);
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const GeometrySet collision_set = params.extract_input<GeometrySet>("Collision Geometry"_ustr);
  const int frames = std::max(params.extract_input<int>("Frames"_ustr), 0);
  const bool set_rest = params.extract_input<bool>("Set Rest State"_ustr);
  vellum::SolverSettings settings;
  settings.substeps = std::max(params.extract_input<int>("Substeps"_ustr), 1);
  settings.iterations = std::max(params.extract_input<int>("Constraint Iterations"_ustr), 1);
  settings.gravity = params.extract_input<float3>("Gravity"_ustr);
  settings.friction = std::clamp(params.extract_input<float>("Friction"_ustr), 0.0f, 1.0f);
  settings.self_collisions = params.extract_input<bool>("Self Collisions"_ustr);
  settings.ground = params.extract_input<bool>("Ground Plane"_ustr);
  settings.ground_height = params.extract_input<float>("Ground Position"_ustr);

  const Mesh *collider = collision_set.get_mesh();
  if (collider && collider->faces_num == 0) {
    collider = nullptr;
  }

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (!geometry_set.has_mesh() || frames == 0) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    for ([[maybe_unused]] const int frame : IndexRange(frames)) {
      vellum::solve_step(mesh, collider, std::nullopt, settings);
    }
    /* The draped state starts at rest. */
    if (bke::SpanAttributeWriter<float3> velocity =
            mesh.attributes_for_write().lookup_for_write_span<float3>(vellum::velocity_name))
    {
      velocity.span.fill(float3(0.0f));
      velocity.finish();
    }
    if (set_rest) {
      const Array<bool> all(mesh.verts_num, true);
      const Array<float3> positions(mesh.vert_positions());
      vellum::blend_rest_state(mesh, positions, all, 1.0f);
    }
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumDrape"_ustr);
  ntype.ui_name = "Vellum Drape";
  ntype.ui_description =
      "Let Vellum geometry settle for a number of frames before the simulation starts";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_drape_cc
