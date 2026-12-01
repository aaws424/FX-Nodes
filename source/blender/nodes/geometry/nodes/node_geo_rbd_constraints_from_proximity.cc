/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * RBD Constraints From Proximity: glues rigid body pieces that touch, so a fractured object stays
 * together until something hits it hard enough.
 *
 * The constraints are a mesh next to the instances in the same geometry: one point per instance,
 * at its center, and one edge per glue constraint. Edge attributes:
 * - `rbd_anchor_a`, `rbd_anchor_b` (float3): The glue point in each piece's own space.
 * - `rbd_rest_rotation` (quaternion): Rotation of piece B relative to piece A.
 * - `rbd_strength` (float): Force in newtons that breaks the glue. Zero never breaks.
 * - `rbd_broken` (bool).
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"

#include "node_geo_point_hash.hh"
#include "node_geo_rbd.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rbd_constraints_from_proximity_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Instance)
      .description("Rigid body instances from RBD Configure");
  b.add_input<decl::Float>("Search Distance"_ustr)
      .default_value(0.02f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Pieces whose surfaces are closer than this are glued together");
  b.add_input<decl::Float>("Strength"_ustr)
      .default_value(5000.0f)
      .min(0.0f)
      .description("Force in newtons that breaks the glue. Twisting breaks it at the same force "
                   "at the glue's distance from the piece centers. 0 never breaks");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const float distance = std::max(params.extract_input<float>("Search Distance"_ustr), 1.0e-6f);
  const float strength = std::max(params.extract_input<float>("Strength"_ustr), 0.0f);

  const bke::Instances *instances = geometry_set.get_instances();
  if (instances == nullptr || instances->instances_num() < 2) {
    params.set_output("Geometry"_ustr, std::move(geometry_set));
    return;
  }
  const int bodies_num = instances->instances_num();
  const Span<float4x4> transforms = instances->transforms();
  const Span<int> handles = instances->reference_handles();
  const Span<bke::InstanceReference> references = instances->references();
  const VArraySpan<float> radii = *instances->attributes().lookup_or_default<float>(
      rbd::radius_name, AttrDomain::Instance, 0.025f);

  /* Samples on each piece's surface, in world space. */
  struct WorldSample {
    int body;
    float3 position;
  };
  Vector<WorldSample> samples;
  for (const int i : IndexRange(bodies_num)) {
    const bke::InstanceReference &reference = references[handles[i]];
    if (reference.type() != bke::InstanceReference::Type::GeometrySet) {
      continue;
    }
    const Mesh *mesh = reference.geometry_set().get_mesh();
    if (mesh == nullptr) {
      continue;
    }
    /* At most about a hundred samples across a piece, or a tiny search distance asked for
     * billions of them. */
    float extent = 0.0f;
    if (const std::optional<Bounds<float3>> bounds = mesh->bounds_min_max()) {
      extent = math::reduce_max(bounds->max - bounds->min);
    }
    const float spacing = std::max(std::min(radii[i] * 2.0f, distance * 4.0f),
                                   std::max(extent * 0.01f, 1.0e-4f));
    for (const float3 &local : rbd::sample_surface(*mesh, spacing, 0.0f)) {
      samples.append({i, math::transform_point(transforms[i], local)});
    }
  }
  Array<float3> positions(samples.size());
  for (const int i : samples.index_range()) {
    positions[i] = samples[i].position;
  }

  /* Glue points: the average of the close sample pairs of each pair of pieces. */
  struct Glue {
    float3 point_sum = float3(0.0f);
    int count = 0;
  };
  const PointHash hash(positions, distance);
  threading::EnumerableThreadSpecific<Map<std::pair<int, int>, Glue>> thread_glue;
  threading::parallel_for(samples.index_range(), 1024, [&](const IndexRange range) {
    Map<std::pair<int, int>, Glue> &local = thread_glue.local();
    for (const int i : range) {
      hash.foreach_in_radius(positions[i], distance, [&](const int j, const float /*d*/) {
        const int a = samples[i].body;
        const int b = samples[j].body;
        if (a >= b) {
          return;
        }
        Glue &glue = local.lookup_or_add_default({a, b});
        glue.point_sum += (positions[i] + positions[j]) * 0.5f;
        glue.count++;
      });
    }
  });
  Map<std::pair<int, int>, Glue> glue;
  for (Map<std::pair<int, int>, Glue> &local : thread_glue) {
    for (const auto item : local.items()) {
      Glue &total = glue.lookup_or_add_default(item.key);
      total.point_sum += item.value.point_sum;
      total.count += item.value.count;
    }
  }

  /* The constraint network: one point per piece and one edge per glue. */
  Mesh *network = bke::mesh_new_no_attributes(bodies_num, glue.size(), 0, 0);
  bke::MutableAttributeAccessor attributes = network->attributes_for_write();
  attributes.add(
      "position", AttrDomain::Point, bke::AttrType::Float3, bke::AttributeInitConstruct());
  attributes.add(
      ".edge_verts", AttrDomain::Edge, bke::AttrType::Int32_2D, bke::AttributeInitConstruct());
  MutableSpan<float3> centers = network->vert_positions_for_write();
  for (const int i : IndexRange(bodies_num)) {
    centers[i] = transforms[i].location();
  }
  MutableSpan<int2> edges = network->edges_for_write();
  bke::SpanAttributeWriter<float3> anchor_a = attributes.lookup_or_add_for_write_span<float3>(
      "rbd_anchor_a", AttrDomain::Edge);
  bke::SpanAttributeWriter<float3> anchor_b = attributes.lookup_or_add_for_write_span<float3>(
      "rbd_anchor_b", AttrDomain::Edge);
  bke::SpanAttributeWriter<math::Quaternion> rest_rotation =
      attributes.lookup_or_add_for_write_span<math::Quaternion>("rbd_rest_rotation",
                                                                AttrDomain::Edge);
  bke::SpanAttributeWriter<float> strengths = attributes.lookup_or_add_for_write_span<float>(
      "rbd_strength", AttrDomain::Edge);
  bke::SpanAttributeWriter<bool> broken = attributes.lookup_or_add_for_write_span<bool>(
      "rbd_broken", AttrDomain::Edge);
  int edge = 0;
  for (const auto item : glue.items()) {
    const int a = item.key.first;
    const int b = item.key.second;
    const float3 point = item.value.point_sum / float(item.value.count);
    edges[edge] = int2(a, b);
    anchor_a.span[edge] = math::transform_point(math::invert(transforms[a]), point);
    anchor_b.span[edge] = math::transform_point(math::invert(transforms[b]), point);
    const math::Quaternion qa = math::to_quaternion(math::normalize(transforms[a].view<3, 3>()));
    const math::Quaternion qb = math::to_quaternion(math::normalize(transforms[b].view<3, 3>()));
    rest_rotation.span[edge] = math::Quaternion(qa.w, -qa.x, -qa.y, -qa.z) * qb;
    strengths.span[edge] = strength;
    broken.span[edge] = false;
    edge++;
  }
  anchor_a.finish();
  anchor_b.finish();
  rest_rotation.finish();
  strengths.finish();
  broken.finish();

  geometry_set.replace_mesh(network);
  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRBDConstraintsFromProximity"_ustr);
  ntype.ui_name = "RBD Constraints From Proximity";
  ntype.ui_description =
      "Glue rigid body pieces that touch, with glue that breaks under force, for the RBD Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rbd_constraints_from_proximity_cc
