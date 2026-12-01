/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Distance Constraint: keeps the points of every mesh edge at their rest length, for use in a
 * position based dynamics simulation. Edges are colored so that the constraints can be solved
 * in parallel Gauss-Seidel style.
 */

#include "BLI_array.hh"
#include "BLI_math_vector.hh"
#include "BLI_offset_indices.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_distance_constraint_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Mesh"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh whose edges are the constraints, for example from Connect Points");
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Pin"_ustr)
      .default_value(false)
      .hide_value()
      .evaluated_geometry_field()
      .description("Pinned points are not moved by the constraints");
  {
    auto &p = b.add_panel("Stiffness"_ustr);
    p.add_input<decl::Float>("Stretch Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How strongly edges longer than their rest length are pulled back");
    p.add_input<decl::Float>("Compression Stiffness"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .max(1.0f)
        .subtype(PROP_FACTOR)
        .description("How strongly edges shorter than their rest length are pushed back");
    p.add_input<decl::Float>("Rest Length Scale"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description("Multiplier for the rest length of each edge, below 1 makes the edges shrink");
    p.add_input<decl::String>("Rest Length Name"_ustr)
        .default_value("rest_length")
        .description(
            "Edge attribute with the rest length. When it does not exist, the current edge lengths "
            "are stored in it");
  }
  {
    auto &p = b.add_panel("Solver"_ustr).default_closed(true);
    p.add_input<decl::Int>("Iterations"_ustr)
        .default_value(10)
        .min(1)
        .max(1000)
        .description("More iterations make the connections stiffer, but are slower");
  }
  {
    auto &p = b.add_panel("Breaking"_ustr).default_closed(true);
    p.add_input<decl::Float>("Break Threshold"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description(
            "An edge breaks when its length is more than this many times its rest length. Broken "
            "edges stop acting and are marked in the \"broken\" edge attribute. 0 never breaks");
  }
}

struct Settings {
  Field<bool> pin;
  Field<float> rest_length_scale;
  float stretch;
  float compression;
  int iterations;
  Field<float> break_threshold;
  std::string rest_name;
};

static void solve_mesh(Mesh &mesh, const Settings &settings)
{
  const Span<int2> edges = mesh.edges();
  if (edges.is_empty()) {
    return;
  }
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();

  /* The first time the node runs, the current lengths become the rest lengths. */
  if (!attributes.contains(settings.rest_name)) {
    const Span<float3> positions = mesh.vert_positions();
    bke::SpanAttributeWriter<float> rest = attributes.lookup_or_add_for_write_only_span<float>(
        settings.rest_name, AttrDomain::Edge);
    if (!rest) {
      return;
    }
    threading::parallel_for(edges.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        rest.span[i] = math::distance(positions[edges[i][0]], positions[edges[i][1]]);
      }
    });
    rest.finish();
  }

  const bke::MeshFieldContext point_context(mesh, AttrDomain::Point);
  fn::FieldEvaluator point_evaluator(point_context, mesh.verts_num);
  point_evaluator.add(settings.pin);
  point_evaluator.evaluate();
  const VArraySpan<bool> pins = point_evaluator.get_evaluated<bool>(0);
  /* Houdini's per point controls: heavier points move less, and a mass of zero or the stopped
   * attribute keep a point still, like a pin. */
  const VArraySpan<float> masses = *attributes.lookup_or_default<float>(
      "mass", AttrDomain::Point, 1.0f);
  const VArraySpan<int> stopped = *attributes.lookup_or_default<int>(
      "stopped", AttrDomain::Point, 0);
  Array<float> inv_mass(mesh.verts_num);
  for (const int i : inv_mass.index_range()) {
    inv_mass[i] = (pins[i] || stopped[i] != 0 || !(masses[i] > 0.0f)) ? 0.0f : 1.0f / masses[i];
  }

  const bke::MeshFieldContext edge_context(mesh, AttrDomain::Edge);
  fn::FieldEvaluator edge_evaluator(edge_context, edges.size());
  edge_evaluator.add(settings.rest_length_scale);
  edge_evaluator.add(settings.break_threshold);
  edge_evaluator.evaluate();
  const VArraySpan<float> scales = edge_evaluator.get_evaluated<float>(0);
  const VArray<float> thresholds = edge_evaluator.get_evaluated<float>(1);
  /* Breaking is off when the threshold is a single value of zero. */
  const bool can_break = !(thresholds.is_single() && thresholds.get_internal_single() <= 0.0f);

  const VArraySpan<float> rest_attribute = *attributes.lookup_or_default<float>(
      settings.rest_name, AttrDomain::Edge, 0.0f);
  Array<float> rest_lengths(edges.size());
  for (const int i : edges.index_range()) {
    rest_lengths[i] = rest_attribute[i] * scales[i];
  }

  bke::SpanAttributeWriter<bool> broken;
  if (can_break || attributes.contains("broken")) {
    broken = attributes.lookup_or_add_for_write_span<bool>("broken", AttrDomain::Edge);
  }

  /* Color the edges so that edges of the same color share no point. Edges of one color can then
   * be solved in parallel, while colors are solved one after another (Gauss-Seidel). This
   * converges much faster than averaging all corrections. */
  Array<int> edge_colors(edges.size());
  int colors_num = 0;
  {
    Array<uint64_t> used_colors(mesh.verts_num, 0);
    Vector<int> overflow_colors;
    for (const int edge : edges.index_range()) {
      const int2 verts = edges[edge];
      const uint64_t used = used_colors[verts[0]] | used_colors[verts[1]];
      int color = 0;
      if (used != ~uint64_t(0)) {
        while (used & (uint64_t(1) << color)) {
          color++;
        }
        used_colors[verts[0]] |= uint64_t(1) << color;
        used_colors[verts[1]] |= uint64_t(1) << color;
      }
      else {
        /* More than 64 edges at a point, very rare. These are solved one at a time. */
        color = 64;
      }
      edge_colors[edge] = color;
      colors_num = std::max(colors_num, color + 1);
    }
  }
  Array<int> color_offset_data;
  Array<int> color_index_data;
  const GroupedSpan<int> edges_by_color = offset_indices::build_groups_from_indices(
      edge_colors, colors_num, color_offset_data, color_index_data);

  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  const auto solve_edge = [&](const int edge) {
    if (broken && broken.span[edge]) {
      return;
    }
    const int a = edges[edge][0];
    const int b = edges[edge][1];
    const float weight_a = inv_mass[a];
    const float weight_b = inv_mass[b];
    const float weight_sum = weight_a + weight_b;
    if (a == b || weight_sum == 0.0f) {
      return;
    }
    const float3 delta = positions[b] - positions[a];
    const float length = math::length(delta);
    if (length < 1.0e-9f) {
      return;
    }
    const float difference = length - rest_lengths[edge];
    const float stiffness = difference > 0.0f ? settings.stretch : settings.compression;
    const float3 correction = delta * (stiffness * difference / (length * weight_sum));
    positions[a] += correction * weight_a;
    positions[b] -= correction * weight_b;
  };

  for ([[maybe_unused]] const int iteration : IndexRange(settings.iterations)) {
    for (const int color : edges_by_color.index_range()) {
      const Span<int> color_edges = edges_by_color[color];
      if (color == 64) {
        for (const int edge : color_edges) {
          solve_edge(edge);
        }
        continue;
      }
      threading::parallel_for(color_edges.index_range(), 2048, [&](const IndexRange range) {
        for (const int edge : color_edges.slice(range)) {
          solve_edge(edge);
        }
      });
    }
  }

  if (broken && can_break) {
    threading::parallel_for(edges.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        const float length = math::distance(positions[edges[i][0]], positions[edges[i][1]]);
        const float threshold = thresholds[i];
        if (threshold > 0.0f && length > rest_lengths[i] * threshold) {
          broken.span[i] = true;
        }
      }
    });
  }
  if (broken) {
    broken.finish();
  }
  mesh.tag_positions_changed();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Mesh"_ustr);
  Settings settings;
  settings.pin = params.extract_input<Field<bool>>("Pin"_ustr);
  settings.rest_length_scale = params.extract_input<Field<float>>("Rest Length Scale"_ustr);
  settings.stretch = std::clamp(params.extract_input<float>("Stretch Stiffness"_ustr), 0.0f, 1.0f);
  settings.compression = std::clamp(
      params.extract_input<float>("Compression Stiffness"_ustr), 0.0f, 1.0f);
  settings.iterations = std::max(params.extract_input<int>("Iterations"_ustr), 1);
  settings.break_threshold = params.extract_input<Field<float>>("Break Threshold"_ustr);
  settings.rest_name = params.extract_input<std::string>("Rest Length Name"_ustr);

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (geometry_set.has_mesh()) {
      solve_mesh(*geometry_set.get_mesh_for_write(), settings);
    }
  });

  params.set_output("Mesh"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeDistanceConstraint"_ustr);
  ntype.ui_name = "Distance Constraint";
  ntype.ui_description =
      "Keep connected points at their rest distance. Use in a simulation zone after moving the "
      "points";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_distance_constraint_cc
