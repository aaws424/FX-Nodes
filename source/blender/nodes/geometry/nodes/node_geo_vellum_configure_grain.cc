/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Vellum Configure Grain: Set up points as grains like sand that collide with each other, for the Vellum Solver.
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_mesh.hh"
#include "BKE_mesh_mapping.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_vellum_configure_grain_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::Mesh, GeometryComponent::Type::PointCloud})
      .description("Points to simulate as grains. Point clouds become meshes");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field()
      .description("Points to set up");
  b.add_input<decl::Float>("Particle Size"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .evaluated_geometry_field()
      .description("Diameter of each grain");
  b.add_input<decl::Float>("Mass"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .evaluated_geometry_field()
      .description("Heavier grains push lighter grains away more");
  b.add_input<decl::Float>("Friction"_ustr)
      .default_value(2.0f)
      .min(0.0f)
      .evaluated_geometry_field()
      .description("Scale of the solver's friction for the grains, stored as `friction`. Sand "
                   "grips more than cloth: two times the solver's 0.5 makes piles stand at about "
                   "the angle real sand does");
  b.add_input<decl::Bool>("Relax Overlaps"_ustr)
      .default_value(true)
      .description("Move overlapping grains apart before the simulation, so a jittered fill "
                   "does not explode. Overlap that is left is handled by `overlap_self`");
  {
    auto &p = b.add_panel("Attraction"_ustr);
    p.add_input<decl::Float>("Attraction"_ustr)
        .default_value(0.0f)
        .min(0.0f)
        .max(10.0f)
        .evaluated_geometry_field()
        .description("Cohesion like wet sand: touching grains pull back together, so piles "
                     "stand steep and crumble in clumps. 1 holds about five times a grain's "
                     "weight; higher packs castles harder. Stored as the `attraction` attribute");
    p.add_input<decl::Float>("Attraction Range"_ustr)
        .default_value(0.3f)
        .min(0.0f)
        .max(2.0f)
        .subtype(PROP_FACTOR)
        .evaluated_geometry_field()
        .description("How far grains can be pulled apart, as a fraction of their size, before "
                     "they let go. Grains that touch again stick again");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<float> size_field = params.extract_input<Field<float>>("Particle Size"_ustr);
  const Field<float> mass_field = params.extract_input<Field<float>>("Mass"_ustr);
  const bool relax = params.extract_input<bool>("Relax Overlaps"_ustr);
  const Field<float> friction_field = params.extract_input<Field<float>>("Friction"_ustr);
  const Field<float> attraction_field = params.extract_input<Field<float>>("Attraction"_ustr);
  const Field<float> range_field = params.extract_input<Field<float>>("Attraction Range"_ustr);
  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (const PointCloud *points = geometry_set.get_pointcloud()) {
      Mesh *mesh = bke::mesh_new_no_attributes(points->totpoint, 0, 0, 0);
      bke::MutableAttributeAccessor dst = mesh->attributes_for_write();
      points->attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
        if ((iter.is_builtin && !dst.is_builtin(iter.name)) || iter.name == ".selection") {
          return;
        }
        const bke::GAttributeReader src = iter.get();
        if (bke::GSpanAttributeWriter writer = dst.lookup_or_add_for_write_only_span(
                iter.name, AttrDomain::Point, iter.data_type))
        {
          src.varray.materialize(writer.span.data());
          writer.finish();
        }
      });
      geometry_set.replace_pointcloud(nullptr);
      geometry_set.replace_mesh(mesh);
    }
    if (!geometry_set.has_mesh()) {
      return;
    }
    Mesh &mesh = *geometry_set.get_mesh_for_write();
    const bke::MeshFieldContext context(mesh, AttrDomain::Point);
    fn::FieldEvaluator evaluator(context, mesh.verts_num);
    evaluator.set_selection(selection_field);
    evaluator.add(size_field);
    evaluator.add(mass_field);
    evaluator.add(attraction_field);
    evaluator.add(range_field);
    evaluator.add(friction_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    const VArraySpan<float> sizes = evaluator.get_evaluated<float>(0);
    const VArraySpan<float> masses = evaluator.get_evaluated<float>(1);
    const VArraySpan<float> attractions = evaluator.get_evaluated<float>(2);
    const VArraySpan<float> ranges = evaluator.get_evaluated<float>(3);
    const VArraySpan<float> frictions = evaluator.get_evaluated<float>(4);
    vellum::ensure_mass(mesh);
    bke::SpanAttributeWriter<float> radius =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::radius_name, AttrDomain::Point);
    bke::SpanAttributeWriter<float> mass =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::mass_name, AttrDomain::Point);
    selection.foreach_index([&](const int i) {
      radius.span[i] = 0.5f * sizes[i];
      mass.span[i] = masses[i];
    });
    radius.finish();
    mass.finish();
    bke::SpanAttributeWriter<float> attraction =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(vellum::attraction_name,
                                                                        AttrDomain::Point);
    bke::SpanAttributeWriter<float> range =
        mesh.attributes_for_write().lookup_or_add_for_write_span<float>(
            vellum::attraction_range_name, AttrDomain::Point);
    selection.foreach_index([&](const int i) {
      attraction.span[i] = std::max(attractions[i], 0.0f);
      range.span[i] = std::max(ranges[i], 0.0f);
    });
    attraction.finish();
    range.finish();
    {
      /* Other points keep a friction scale of one. */
      bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
      const bool existed = attributes.contains(vellum::friction_name);
      bke::SpanAttributeWriter<float> friction = attributes.lookup_or_add_for_write_span<float>(
          vellum::friction_name, AttrDomain::Point);
      if (!existed) {
        friction.span.fill(1.0f);
      }
      selection.foreach_index([&](const int i) { friction.span[i] = std::max(frictions[i], 0.0f); });
      friction.finish();
    }
    /* Grains that start overlapping, for example from a jittered fill, collide with a smaller
     * radius until they separate, instead of exploding apart. */
    {
      const VArraySpan<float> radii = *mesh.attributes().lookup<float>(vellum::radius_name,
                                                                        AttrDomain::Point);
      float max_radius = 0.0f;
      for (const float r : radii) {
        max_radius = std::max(max_radius, r);
      }
      Array<bool> relax_selected(mesh.verts_num, false);
      selection.to_bools(relax_selected);
      if (relax && max_radius > 0.0f) {
        MutableSpan<float3> moving = mesh.vert_positions_for_write();
        Array<float3> pushed(moving.size());
        for ([[maybe_unused]] const int iteration : IndexRange(16)) {
          const PointHash relax_hash(moving, 2.0f * max_radius);
          threading::parallel_for(moving.index_range(), 1024, [&](const IndexRange range) {
            for (const int i : range) {
              pushed[i] = moving[i];
              if (!relax_selected[i]) {
                continue;
              }
              float3 push(0.0f);
              relax_hash.foreach_in_radius(
                  moving[i], radii[i] + max_radius, [&](const int j, const float distance_sq) {
                    const float rest = radii[i] + radii[j];
                    const float d = std::sqrt(distance_sq);
                    if (j == i || d >= rest) {
                      return;
                    }
                    const float3 n = d > 1.0e-9f ? (moving[i] - moving[j]) / d :
                                                   float3(i < j ? -1.0f : 1.0f, 0.0f, 0.0f);
                    push += n * ((rest - d) * 0.5f);
                  });
              pushed[i] = moving[i] + push * 0.5f;
            }
          });
          moving.copy_from(pushed);
        }
        mesh.tag_positions_changed();
      }
      if (max_radius > 0.0f) {
        const Span<float3> final_positions = mesh.vert_positions();
        const PointHash hash(final_positions, 2.0f * max_radius);
        bke::SpanAttributeWriter<float> overlap =
            mesh.attributes_for_write().lookup_or_add_for_write_span<float>(vellum::overlap_name,
                                                                            AttrDomain::Point);
        Array<bool> selected(mesh.verts_num, false);
        selection.to_bools(selected);
        threading::parallel_for(final_positions.index_range(), 1024, [&](const IndexRange range) {
          for (const int i : range) {
            if (!selected[i]) {
              continue;
            }
            float needed = 0.0f;
            hash.foreach_in_radius(
                final_positions[i], radii[i] + max_radius, [&](const int j, const float distance_sq) {
                  const float rest = radii[i] + radii[j];
                  if (j != i && rest > 0.0f) {
                    needed = std::max(needed, 1.0f - std::sqrt(distance_sq) / rest);
                  }
                });
            overlap.span[i] = std::clamp(needed, 0.0f, 1.0f);
          }
        });
        overlap.finish();
      }
    }
  });
  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeVellumConfigureGrain"_ustr);
  ntype.ui_name = "Vellum Configure Grain";
  ntype.ui_description = "Set up points as grains like sand that collide with each other, for the Vellum Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_vellum_configure_grain_cc
