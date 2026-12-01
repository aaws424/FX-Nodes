/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Connect Points: creates edges between nearby points, like Houdini's Connect Adjacent Pieces.
 * The result is a mesh. The length of every edge is stored in the "rest_length" edge attribute,
 * which the Distance Constraint node uses.
 */

#include "BLI_array.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_sort.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_customdata.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_runtime.hh"

#include "GEO_foreach_geometry.hh"

#include "node_geo_point_hash.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_connect_points_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.use_custom_socket_order();
  b.allow_any_socket_order();
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Mesh})
      .description("Points to connect. Point clouds become meshes, meshes keep their edges");
  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all_geometry().align_with_previous();
  b.add_input<decl::Bool>("Selection"_ustr)
      .default_value(true)
      .hide_value()
      .evaluated_geometry_field();
  b.add_input<decl::Float>("Search Radius"_ustr)
      .default_value(0.1f)
      .min(0.0f)
      .subtype(PROP_DISTANCE)
      .description("Points closer than this are connected");
  b.add_input<decl::Int>("Max Connections"_ustr)
      .default_value(4)
      .min(0)
      .description(
          "Each point connects to at most this many of its closest points. 0 means no limit");
  b.add_input<decl::Int>("Group ID"_ustr)
      .hide_value()
      .evaluated_geometry_field()
      .description("Only points with the same ID are connected");
  b.add_input<decl::String>("Rest Length Name"_ustr)
      .default_value("rest_length")
      .description("Edge attribute that stores the length of each edge for constraints");
}

static Vector<int2> find_connections(const Span<float3> positions,
                                     const IndexMask &selection,
                                     const VArray<int> &groups,
                                     const float radius,
                                     const int max_connections,
                                     const Span<int2> existing_edges)
{
  const PointHash hash(positions, radius);
  Array<bool> selected(positions.size(), false);
  selection.to_bools(selected);

  threading::EnumerableThreadSpecific<Vector<int2>> thread_edges;
  threading::parallel_for(IndexRange(selection.size()), 512, [&](const IndexRange range) {
    Vector<int2> &edges = thread_edges.local();
    Vector<std::pair<float, int>, 32> candidates;
    selection.slice(range).foreach_index([&](const int i) {
      candidates.clear();
      const int group = groups[i];
      hash.foreach_in_radius(positions[i], radius, [&](const int j, const float distance_sq) {
        if (j != i && selected[j] && groups[j] == group) {
          candidates.append({distance_sq, j});
        }
      });
      int count = candidates.size();
      if (max_connections > 0 && count > max_connections) {
        std::partial_sort(
            candidates.begin(), candidates.begin() + max_connections, candidates.end());
        count = max_connections;
      }
      for (const int k : IndexRange(count)) {
        const int j = candidates[k].second;
        edges.append(int2(std::min(i, j), std::max(i, j)));
      }
    });
  });

  Vector<int2> edges;
  for (Vector<int2> &local : thread_edges) {
    edges.extend(local);
  }
  const auto less = [](const int2 &a, const int2 &b) {
    return a[0] < b[0] || (a[0] == b[0] && a[1] < b[1]);
  };
  parallel_sort(edges.begin(), edges.end(), less);
  edges.resize(std::unique(edges.begin(), edges.end()) - edges.begin());

  if (!existing_edges.is_empty()) {
    Set<int2> existing;
    for (const int2 &edge : existing_edges) {
      existing.add(int2(std::min(edge[0], edge[1]), std::max(edge[0], edge[1])));
    }
    edges.remove_if([&](const int2 &edge) { return existing.contains(edge); });
  }
  return edges;
}

static void store_rest_lengths(Mesh &mesh, const StringRef name, const IndexRange edges_to_set)
{
  const Span<float3> positions = mesh.vert_positions();
  const Span<int2> edges = mesh.edges();
  bke::MutableAttributeAccessor attributes = mesh.attributes_for_write();
  const bool existed = attributes.contains(name);
  bke::SpanAttributeWriter<float> rest = attributes.lookup_or_add_for_write_span<float>(
      name, bke::AttrDomain::Edge);
  if (!rest) {
    return;
  }
  /* A new attribute gets the current length of all edges, otherwise only new edges are set. */
  const IndexRange range = existed ? edges_to_set : edges.index_range();
  threading::parallel_for(range, 4096, [&](const IndexRange sub_range) {
    for (const int i : sub_range) {
      rest.span[i] = math::distance(positions[edges[i][0]], positions[edges[i][1]]);
    }
  });
  rest.finish();
}

static Mesh *pointcloud_to_mesh(const PointCloud &points,
                                const Span<int2> edges,
                                const AttributeFilter &attribute_filter)
{
  Mesh *mesh = bke::mesh_new_no_attributes(points.totpoint, edges.size(), 0, 0);
  bke::MutableAttributeAccessor dst_attributes = mesh->attributes_for_write();
  dst_attributes.add(
      ".edge_verts", AttrDomain::Edge, bke::AttrType::Int32_2D, bke::AttributeInitConstruct());
  mesh->edges_for_write().copy_from(edges);

  points.attributes().foreach_attribute([&](const bke::AttributeIter &iter) {
    if (iter.is_builtin && !dst_attributes.is_builtin(iter.name)) {
      return;
    }
    if (iter.name == ".selection" || attribute_filter.allow_skip(iter.name)) {
      return;
    }
    const bke::GAttributeReader src = iter.get();
    if (bke::GSpanAttributeWriter dst = dst_attributes.lookup_or_add_for_write_only_span(
            iter.name, AttrDomain::Point, iter.data_type))
    {
      src.varray.materialize(dst.span.data());
      dst.finish();
    }
  });
  return mesh;
}

static void add_edges_to_mesh(Mesh &mesh, const Span<int2> new_edges)
{
  const int old_edges_num = mesh.edges_num;
  if (old_edges_num == 0) {
    mesh.attributes_for_write().add(
        ".edge_verts", AttrDomain::Edge, bke::AttrType::Int32_2D, bke::AttributeInitConstruct());
  }
  mesh.edges_num += new_edges.size();
  CustomData_realloc(&mesh.edge_data, old_edges_num, mesh.edges_num);
  mesh.attribute_storage.wrap().resize(AttrDomain::Edge, mesh.edges_num);
  const IndexRange new_range(old_edges_num, new_edges.size());
  bke::fill_attribute_range_default(
      mesh.attributes_for_write(), AttrDomain::Edge, AttributeFilter::default_filter(), new_range);
  mesh.edges_for_write().slice(new_range).copy_from(new_edges);
  BKE_mesh_runtime_clear_cache(&mesh);
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> selection_field = params.extract_input<Field<bool>>("Selection"_ustr);
  const Field<int> group_field = params.extract_input<Field<int>>("Group ID"_ustr);
  const float radius = params.extract_input<float>("Search Radius"_ustr);
  const int max_connections = std::max(params.extract_input<int>("Max Connections"_ustr), 0);
  const std::string rest_name = params.extract_input<std::string>("Rest Length Name"_ustr);
  const AttributeFilter &attribute_filter = params.get_attribute_filter("Geometry"_ustr);

  const auto evaluate = [&](const fn::FieldContext &context,
                            const int size,
                            const Span<float3> positions,
                            const Span<int2> existing_edges) {
    fn::FieldEvaluator evaluator(context, size);
    evaluator.set_selection(selection_field);
    evaluator.add(group_field);
    evaluator.evaluate();
    const IndexMask selection = evaluator.get_evaluated_selection_as_mask();
    if (radius <= 0.0f || selection.is_empty()) {
      return Vector<int2>();
    }
    const VArraySpan<int> groups = evaluator.get_evaluated<int>(0);
    return find_connections(positions,
                            selection,
                            VArray<int>::from_span(groups),
                            radius,
                            max_connections,
                            existing_edges);
  };

  geometry::foreach_real_geometry(geometry_set, [&](GeometrySet &geometry_set) {
    if (const PointCloud *points = geometry_set.get_pointcloud()) {
      const bke::PointCloudFieldContext context(*points);
      const Vector<int2> edges = evaluate(context, points->totpoint, points->positions(), {});
      Mesh *mesh = pointcloud_to_mesh(*points, edges, attribute_filter);
      store_rest_lengths(*mesh, rest_name, mesh->edges().index_range());
      geometry_set.replace_pointcloud(nullptr);
      if (geometry_set.has_mesh()) {
        /* Keep it simple: the connected points replace an existing mesh. */
        geometry_set.replace_mesh(nullptr);
      }
      geometry_set.replace_mesh(mesh);
      return;
    }
    if (const Mesh *mesh = geometry_set.get_mesh()) {
      const bke::MeshFieldContext context(*mesh, AttrDomain::Point);
      const Vector<int2> edges = evaluate(
          context, mesh->verts_num, mesh->vert_positions(), mesh->edges());
      Mesh &result = *geometry_set.get_mesh_for_write();
      const IndexRange new_range(result.edges_num, edges.size());
      if (!edges.is_empty()) {
        add_edges_to_mesh(result, edges);
      }
      store_rest_lengths(result, rest_name, new_range);
    }
  });

  params.set_output("Geometry"_ustr, std::move(geometry_set));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeConnectPoints"_ustr);
  ntype.ui_name = "Connect Points";
  ntype.ui_description =
      "Create edges between nearby points and store their rest length, for use with the "
      "Distance Constraint node";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_connect_points_cc
