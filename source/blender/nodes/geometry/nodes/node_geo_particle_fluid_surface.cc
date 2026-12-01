/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * Particle Fluid Surface: turns liquid particles into a mesh.
 *
 * 1. A distance field on a grid around the particles, after Zhu and Bridson 2005: at each grid
 *    point the nearby particles' positions and radii are averaged with a smooth kernel, and the
 *    distance to that averaged sphere is the field value. This is smoother than a union of
 *    spheres, so flat water looks flat.
 * 2. The surface is extracted with surface nets: one vertex in every cell the surface passes
 *    through, at the average of its edge crossings, connected by a quad across every grid edge
 *    the surface crosses.
 * 3. A few smoothing steps, and the particle velocity on each vertex for motion blur.
 */

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_enumerable_thread_specific.hh"
#include "BLI_map.hh"
#include "BLI_math_vector.hh"
#include "BLI_set.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"

#include "node_geo_point_hash.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_particle_fluid_surface_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Points"_ustr)
      .supported_type({GeometryComponent::Type::PointCloud, GeometryComponent::Type::Mesh})
      .description("Fluid particles, for example from the FLIP Solver");
  b.add_input<decl::Float>("Particle Separation"_ustr)
      .default_value(0.05f)
      .min(0.001f)
      .subtype(PROP_DISTANCE)
      .description("Distance between particles, the same as in the FLIP Solver");
  b.add_output<decl::Geometry>("Mesh"_ustr).propagate_all_geometry();
  {
    auto &p = b.add_panel("Surface"_ustr).default_closed(true);
    p.add_input<decl::Float>("Voxel Scale"_ustr)
        .default_value(0.5f)
        .min(0.05f)
        .max(4.0f)
        .description("Grid cell size as a fraction of the particle separation. Smaller gives more "
                     "detail and is slower");
    p.add_input<decl::Float>("Influence Scale"_ustr)
        .default_value(3.0f)
        .min(1.0f)
        .max(10.0f)
        .description("How far, in particle radii, each particle affects the surface. Larger is "
                     "smoother and blobbier");
    p.add_input<decl::Float>("Radius Scale"_ustr)
        .default_value(1.0f)
        .min(0.1f)
        .max(4.0f)
        .description("Size of each particle in the surface, as a fraction of half the separation");
  }
  {
    auto &p = b.add_panel("Meshing"_ustr).default_closed(true);
    p.add_input<decl::Int>("Smoothing"_ustr)
        .default_value(2)
        .min(0)
        .max(50)
        .description("Number of smoothing steps on the mesh");
    p.add_input<decl::Bool>("Watertight"_ustr)
        .default_value(true)
        .description("Build a closed, manifold triangle mesh with marching tetrahedra, for "
                     "booleans, volume and 3D printing. When off, a lighter quad mesh from surface "
                     "nets, which can have a few non-manifold edges where thin parts touch");
  }
}

struct Field {
  int3 n;
  float voxel;
  float3 origin;
  Array<float> phi;

  int index(const int x, const int y, const int z) const
  {
    return (z * n.y + y) * n.x + x;
  }
  float3 position(const int x, const int y, const int z) const
  {
    return origin + float3(float(x), float(y), float(z)) * voxel;
  }
};

static Mesh *surface_nets(const Field &field)
{
  const int3 cells(field.n.x - 1, field.n.y - 1, field.n.z - 1);
  const auto cell_index = [&](const int x, const int y, const int z) {
    return (z * cells.y + y) * cells.x + x;
  };
  /* One vertex per cell the surface passes through, at the average of its edge crossings. */
  Array<int> cell_vertex(int64_t(cells.x) * cells.y * cells.z, -1);
  Array<Vector<std::pair<int, float3>>> slab_vertices(cells.z);
  threading::parallel_for(IndexRange(cells.z), 1, [&](const IndexRange range) {
    for (const int z : range) {
      for (const int y : IndexRange(cells.y)) {
        for (const int x : IndexRange(cells.x)) {
          float values[8];
          float3 corners[8];
          int inside = 0;
          for (const int c : IndexRange(8)) {
            const int3 o(c & 1, (c >> 1) & 1, (c >> 2) & 1);
            values[c] = field.phi[field.index(x + o.x, y + o.y, z + o.z)];
            corners[c] = field.position(x + o.x, y + o.y, z + o.z);
            inside += values[c] < 0.0f;
          }
          if (inside == 0 || inside == 8) {
            continue;
          }
          float3 sum(0.0f);
          int count = 0;
          static const int edges[12][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3},
                                           {4, 6}, {5, 7}, {0, 4}, {1, 5}, {2, 6}, {3, 7}};
          for (const auto &edge : edges) {
            const float a = values[edge[0]];
            const float b = values[edge[1]];
            if ((a < 0.0f) != (b < 0.0f)) {
              const float t = a / (a - b);
              sum += math::interpolate(corners[edge[0]], corners[edge[1]], t);
              count++;
            }
          }
          slab_vertices[z].append({cell_index(x, y, z), sum / float(count)});
        }
      }
    }
  });
  Vector<float3> vertices;
  for (const Vector<std::pair<int, float3>> &slab : slab_vertices) {
    for (const auto &[cell, position] : slab) {
      cell_vertex[cell] = vertices.size();
      vertices.append(position);
    }
  }

  /* A quad across every grid edge the surface crosses, from the four cells around the edge. */
  threading::EnumerableThreadSpecific<Vector<int4>> thread_quads;
  threading::parallel_for(IndexRange(field.n.z), 1, [&](const IndexRange range) {
    Vector<int4> &quads = thread_quads.local();
    for (const int z : range) {
      for (const int y : IndexRange(field.n.y)) {
        for (const int x : IndexRange(field.n.x)) {
          const int3 node(x, y, z);
          const float value = field.phi[field.index(x, y, z)];
          for (const int axis : IndexRange(3)) {
            int3 next = node;
            next[axis] += 1;
            if (next[axis] >= field.n[axis]) {
              continue;
            }
            const float next_value = field.phi[field.index(next.x, next.y, next.z)];
            if ((value < 0.0f) == (next_value < 0.0f)) {
              continue;
            }
            const int b = (axis + 1) % 3;
            const int c = (axis + 2) % 3;
            if (node[b] < 1 || node[c] < 1 || node[b] >= cells[b] || node[c] >= cells[c]) {
              continue;
            }
            /* Around the edge, counter-clockwise seen from the positive axis. */
            static const int2 around[4] = {{-1, -1}, {0, -1}, {0, 0}, {-1, 0}};
            int4 quad;
            bool valid = true;
            for (const int k : IndexRange(4)) {
              int3 cell = node;
              cell[b] += around[k][0];
              cell[c] += around[k][1];
              quad[k] = cell_vertex[cell_index(cell.x, cell.y, cell.z)];
              valid &= quad[k] != -1;
            }
            if (!valid) {
              continue;
            }
            /* The normal points from inside to outside. */
            if (value >= 0.0f) {
              std::swap(quad[1], quad[3]);
            }
            quads.append(quad);
          }
        }
      }
    }
  });
  Vector<int4> quads;
  for (Vector<int4> &local : thread_quads) {
    quads.extend(local);
  }

  Mesh *mesh = BKE_mesh_new_nomain(vertices.size(), 0, quads.size(), quads.size() * 4);
  mesh->vert_positions_for_write().copy_from(vertices);
  MutableSpan<int> offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  for (const int i : quads.index_range()) {
    offsets[i] = i * 4;
    for (const int k : IndexRange(4)) {
      corner_verts[i * 4 + k] = quads[i][k];
    }
  }
  if (!quads.is_empty()) {
    offsets.last() = quads.size() * 4;
  }
  bke::mesh_calc_edges(*mesh, false, false);
  return mesh;
}

/**
 * Marching tetrahedra: every cell is split into six tetrahedra around its main diagonal, the same
 * way in every cell, so neighboring cells share their face diagonals and the surface is closed and
 * manifold. A vertex on each crossed edge is shared by all tetrahedra around that edge.
 */
static Mesh *marching_tetrahedra(const Field &field)
{
  const int3 cells(field.n.x - 1, field.n.y - 1, field.n.z - 1);
  /* The six tetrahedra, by cube corner (bit 0: x, 1: y, 2: z), each from corner 0 to corner 7. */
  static const int tets[6][4] = {
      {0, 1, 3, 7}, {0, 3, 2, 7}, {0, 2, 6, 7}, {0, 6, 4, 7}, {0, 4, 5, 7}, {0, 5, 1, 7}};
  /* Every tetrahedron edge goes from a corner to one with more bits set, so it is a grid node and
   * one of seven directions. */
  const auto edge_key = [&](const int3 &cell, const int a, const int b) -> int64_t {
    const int3 node = cell + int3(a & 1, (a >> 1) & 1, (a >> 2) & 1);
    const int direction = (b ^ a) - 1;
    return (int64_t(field.index(node.x, node.y, node.z)) * 7) + direction;
  };
  struct Slab {
    Vector<std::pair<int64_t, float3>> vertices;
    Vector<std::array<int64_t, 3>> tris;
  };
  Array<Slab> slabs(cells.z);
  threading::parallel_for(IndexRange(cells.z), 1, [&](const IndexRange range) {
    for (const int z : range) {
      Slab &slab = slabs[z];
      Set<int64_t> seen;
      for (const int y : IndexRange(cells.y)) {
        for (const int x : IndexRange(cells.x)) {
          float values[8];
          float3 corners[8];
          int inside = 0;
          for (const int c : IndexRange(8)) {
            const int3 o(c & 1, (c >> 1) & 1, (c >> 2) & 1);
            values[c] = field.phi[field.index(x + o.x, y + o.y, z + o.z)];
            corners[c] = field.position(x + o.x, y + o.y, z + o.z);
            inside += values[c] < 0.0f;
          }
          if (inside == 0 || inside == 8) {
            continue;
          }
          const int3 cell(x, y, z);
          const auto crossing = [&](const int a, const int b) {
            const float t = values[a] / (values[a] - values[b]);
            return math::interpolate(corners[a], corners[b], t);
          };
          const auto vertex = [&](const int a, const int b) {
            const int lo = (a & b) == a ? a : b;
            const int hi = lo == a ? b : a;
            const int64_t key = edge_key(cell, lo, hi);
            if (seen.add(key)) {
              slab.vertices.append({key, crossing(lo, hi)});
            }
            return key;
          };
          for (const auto &tet : tets) {
            int in[4];
            int out[4];
            int in_num = 0;
            int out_num = 0;
            float3 in_center(0.0f);
            float3 out_center(0.0f);
            for (const int k : IndexRange(4)) {
              if (values[tet[k]] < 0.0f) {
                in[in_num++] = tet[k];
                in_center += corners[tet[k]];
              }
              else {
                out[out_num++] = tet[k];
                out_center += corners[tet[k]];
              }
            }
            if (in_num == 0 || out_num == 0) {
              continue;
            }
            /* The normal points from inside to outside. */
            const float3 outward = out_center / float(out_num) - in_center / float(in_num);
            const auto add_tri = [&](const int64_t a,
                                     const int64_t b,
                                     const int64_t c,
                                     const float3 &pa,
                                     const float3 &pb,
                                     const float3 &pc) {
              if (math::dot(math::cross(pb - pa, pc - pa), outward) < 0.0f) {
                slab.tris.append({a, c, b});
              }
              else {
                slab.tris.append({a, b, c});
              }
            };
            if (in_num == 1 || out_num == 1) {
              const bool one_in = in_num == 1;
              const int apex = one_in ? in[0] : out[0];
              const int *others = one_in ? out : in;
              add_tri(vertex(apex, others[0]),
                      vertex(apex, others[1]),
                      vertex(apex, others[2]),
                      crossing(apex, others[0]),
                      crossing(apex, others[1]),
                      crossing(apex, others[2]));
            }
            else {
              /* Two in, two out: a quad across the four crossed edges. */
              const int64_t k00 = vertex(in[0], out[0]);
              const int64_t k01 = vertex(in[0], out[1]);
              const int64_t k11 = vertex(in[1], out[1]);
              const int64_t k10 = vertex(in[1], out[0]);
              const float3 p00 = crossing(in[0], out[0]);
              const float3 p01 = crossing(in[0], out[1]);
              const float3 p11 = crossing(in[1], out[1]);
              const float3 p10 = crossing(in[1], out[0]);
              add_tri(k00, k01, k11, p00, p01, p11);
              add_tri(k00, k11, k10, p00, p11, p10);
            }
          }
        }
      }
    }
  });
  /* Vertices on the edges between two slabs are found by both; keep the first. */
  Map<int64_t, int> index_of_key;
  Vector<float3> vertices;
  for (const Slab &slab : slabs) {
    for (const auto &[key, position] : slab.vertices) {
      if (index_of_key.add(key, vertices.size())) {
        vertices.append(position);
      }
    }
  }
  int tris_num = 0;
  for (const Slab &slab : slabs) {
    tris_num += slab.tris.size();
  }
  Mesh *mesh = BKE_mesh_new_nomain(vertices.size(), 0, tris_num, tris_num * 3);
  mesh->vert_positions_for_write().copy_from(vertices);
  MutableSpan<int> offsets = mesh->face_offsets_for_write();
  MutableSpan<int> corner_verts = mesh->corner_verts_for_write();
  int face = 0;
  for (const Slab &slab : slabs) {
    for (const std::array<int64_t, 3> &tri : slab.tris) {
      offsets[face] = face * 3;
      for (const int k : IndexRange(3)) {
        corner_verts[face * 3 + k] = index_of_key.lookup(tri[k]);
      }
      face++;
    }
  }
  if (tris_num > 0) {
    offsets.last() = tris_num * 3;
  }
  bke::mesh_calc_edges(*mesh, false, false);
  return mesh;
}

static void smooth(Mesh &mesh, const int iterations)
{
  if (iterations == 0) {
    return;
  }
  MutableSpan<float3> positions = mesh.vert_positions_for_write();
  const Span<int2> edges = mesh.edges();
  Array<float3> sum(positions.size());
  Array<int> count(positions.size());
  for ([[maybe_unused]] const int iteration : IndexRange(iterations)) {
    sum.fill(float3(0.0f));
    count.fill(0);
    for (const int2 &edge : edges) {
      sum[edge[0]] += positions[edge[1]];
      sum[edge[1]] += positions[edge[0]];
      count[edge[0]]++;
      count[edge[1]]++;
    }
    threading::parallel_for(positions.index_range(), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        if (count[i] > 0) {
          positions[i] = math::interpolate(positions[i], sum[i] / float(count[i]), 0.5f);
        }
      }
    });
  }
  mesh.tag_positions_changed();
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet points_set = params.extract_input<GeometrySet>("Points"_ustr);
  const float separation = std::max(params.extract_input<float>("Particle Separation"_ustr),
                                    0.001f);
  const float voxel = separation * std::max(params.extract_input<float>("Voxel Scale"_ustr),
                                            0.05f);
  const float radius = separation * 0.5f *
                       std::max(params.extract_input<float>("Radius Scale"_ustr), 0.1f);
  const float influence = separation * 0.5f *
                          std::max(params.extract_input<float>("Influence Scale"_ustr), 1.0f);
  const int smoothing = std::max(params.extract_input<int>("Smoothing"_ustr), 0);
  const bool watertight = params.extract_input<bool>("Watertight"_ustr);

  Span<float3> positions;
  VArraySpan<float3> velocities;
  std::optional<bke::AttributeAccessor> attributes;
  if (const PointCloud *points = points_set.get_pointcloud()) {
    positions = points->positions();
    attributes = points->attributes();
  }
  else if (const Mesh *mesh = points_set.get_mesh()) {
    positions = mesh->vert_positions();
    attributes = mesh->attributes();
  }
  if (attributes) {
    if (const VArray<float3> velocity = *attributes->lookup<float3>("velocity",
                                                                    AttrDomain::Point))
    {
      velocities = VArraySpan<float3>(velocity);
    }
  }
  if (positions.is_empty()) {
    params.set_output("Mesh"_ustr, GeometrySet());
    return;
  }

  /* The grid covers the particles with room for the influence and a layer outside. */
  Bounds<float3> bounds = *bounds::min_max(positions);
  const float pad = influence + voxel * 2.0f;
  Field field;
  field.voxel = voxel;
  field.origin = bounds.min - float3(pad);
  field.n = int3(math::ceil((bounds.max - bounds.min + float3(pad * 2.0f)) / voxel)) + 1;
  if (double(field.n.x) * field.n.y * field.n.z > 128.0e6) {
    params.error_message_add(NodeWarningType::Error,
                             TIP_("The surface grid is too large, increase the voxel scale"));
    params.set_output("Mesh"_ustr, GeometrySet());
    return;
  }

  /* Distance to the kernel weighted average particle at every grid point. Each particle adds its
   * weight to the grid points around it, which is much less work than searching for particles
   * from every grid point. Every grid slice along z is filled by one thread, from the particles
   * that reach it, so no two threads write the same point. */
  const PointHash hash(positions, influence);
  const int64_t slice_size = int64_t(field.n.x) * field.n.y;
  field.phi.reinitialize(slice_size * field.n.z);
  const float inv_influence_sq = 1.0f / (influence * influence);
  Array<int> order(positions.size());
  for (const int i : order.index_range()) {
    order[i] = i;
  }
  std::sort(order.begin(), order.end(), [&](const int a, const int b) {
    return positions[a].z < positions[b].z;
  });
  Array<float> sorted_z(order.size());
  for (const int i : order.index_range()) {
    sorted_z[i] = positions[order[i]].z;
  }
  const int reach = int(std::ceil(influence / voxel));
  threading::parallel_for(IndexRange(field.n.z), 1, [&](const IndexRange range) {
    Array<float> weight(slice_size);
    Array<float3> center(slice_size);
    for (const int z : range) {
      weight.fill(0.0f);
      center.fill(float3(0.0f));
      const float slice_z = field.origin.z + float(z) * voxel;
      const int first = std::lower_bound(sorted_z.begin(), sorted_z.end(), slice_z - influence) -
                        sorted_z.begin();
      const int last = std::upper_bound(sorted_z.begin(), sorted_z.end(), slice_z + influence) -
                       sorted_z.begin();
      for (int k = first; k < last; k++) {
        const float3 &q = positions[order[k]];
        const float dz = q.z - slice_z;
        const float g_x = (q.x - field.origin.x) / voxel;
        const float g_y = (q.y - field.origin.y) / voxel;
        const int x0 = std::max(int(std::floor(g_x)) - reach, 0);
        const int x1 = std::min(int(std::ceil(g_x)) + reach, field.n.x - 1);
        const int y0 = std::max(int(std::floor(g_y)) - reach, 0);
        const int y1 = std::min(int(std::ceil(g_y)) + reach, field.n.y - 1);
        for (int y = y0; y <= y1; y++) {
          const float dy = q.y - (field.origin.y + float(y) * voxel);
          const float dyz = dy * dy + dz * dz;
          for (int x = x0; x <= x1; x++) {
            const float dx = q.x - (field.origin.x + float(x) * voxel);
            const float distance_sq = dx * dx + dyz;
            if (distance_sq >= influence * influence) {
              continue;
            }
            const float s = 1.0f - distance_sq * inv_influence_sq;
            const float w = s * s * s;
            const int64_t index = int64_t(y) * field.n.x + x;
            weight[index] += w;
            center[index] += q * w;
          }
        }
      }
      for (const int y : IndexRange(field.n.y)) {
        for (const int x : IndexRange(field.n.x)) {
          const int64_t index = int64_t(y) * field.n.x + x;
          field.phi[slice_size * z + index] =
              weight[index] > 0.0f ?
                  math::distance(field.position(x, y, z), center[index] / weight[index]) - radius :
                  influence;
        }
      }
    }
  });

  Mesh *mesh = watertight ? marching_tetrahedra(field) : surface_nets(field);
  smooth(*mesh, smoothing);

  /* Particle velocity on each vertex, for motion blur. */
  if (!velocities.is_empty() && mesh->verts_num > 0) {
    bke::SpanAttributeWriter<float3> vertex_velocity =
        mesh->attributes_for_write().lookup_or_add_for_write_only_span<float3>("velocity",
                                                                               AttrDomain::Point);
    const Span<float3> vertices = mesh->vert_positions();
    threading::parallel_for(vertices.index_range(), 1024, [&](const IndexRange range) {
      for (const int v : range) {
        float weight = 0.0f;
        float3 sum(0.0f);
        hash.foreach_in_radius(vertices[v], influence, [&](const int i, const float distance_sq) {
          const float s = 1.0f - distance_sq * inv_influence_sq;
          const float k = s * s * s;
          weight += k;
          sum += velocities[i] * k;
        });
        vertex_velocity.span[v] = weight > 0.0f ? sum / weight : float3(0.0f);
      }
    });
    vertex_velocity.finish();
  }
  params.set_output("Mesh"_ustr, GeometrySet::from_mesh(mesh));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeParticleFluidSurface"_ustr);
  ntype.ui_name = "Particle Fluid Surface";
  ntype.ui_description = "Turn liquid particles into a smooth mesh surface";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_particle_fluid_surface_cc
