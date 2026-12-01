/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * RBD Configure: turns the pieces of a mesh into rigid body instances for the RBD Solver. Pieces
 * come from the "rbd_piece" point attribute of Voronoi Fracture, or else from connectivity. Each
 * piece becomes an instance centered at its center of mass, with its mass and inertia stored.
 */

#include "BLI_array.hh"
#include "BLI_map.hh"
#include "BLI_math_matrix.hh"
#include "BLI_task.hh"

#include "DNA_mesh_types.h"

#include "BKE_attribute.hh"
#include "BKE_instances.hh"
#include "BKE_mesh.hh"

#include "GEO_mesh_copy_selection.hh"

#include "node_geo_rbd.hh"
#include "node_geo_vellum.hh"
#include "node_geometry_util.hh"

namespace blender::nodes::node_geo_rbd_configure_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Mesh with pieces, for example from Voronoi Fracture");
  b.add_input<decl::Bool>("Active"_ustr)
      .default_value(true)
      .evaluated_geometry_field()
      .description("Inactive pieces stay where they are, like walls or floors. A piece is active "
                   "when its first point is");
  b.add_input<decl::Vector>("Initial Velocity"_ustr)
      .subtype(PROP_VELOCITY)
      .evaluated_geometry_field()
      .description("Starting velocity of each piece, read at its first point");
  b.add_output<decl::Geometry>("Instances"_ustr).propagate_all_geometry();
  {
    auto &p = b.add_panel("Physical"_ustr);
    p.add_input<decl::Float>("Density"_ustr)
        .default_value(1000.0f)
        .min(0.001f)
        .description("Mass per volume. Heavier pieces push lighter pieces more. The result is the "
                     "`mass` attribute, which can be changed later; zero keeps a piece fixed");
    p.add_input<decl::Float>("Friction"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description("Scale of the solver's friction for each piece, read at its first point. "
                     "Stored as the `friction` attribute");
    p.add_input<decl::Float>("Bounce"_ustr)
        .default_value(1.0f)
        .min(0.0f)
        .evaluated_geometry_field()
        .description("Scale of the solver's bounce for each piece, read at its first point. "
                     "Stored as the `bounce` attribute");
  }
  {
    auto &p = b.add_panel("Collisions"_ustr).default_closed(true);
    p.add_input<decl::Float>("Collision Spacing"_ustr)
        .default_value(0.05f)
        .min(0.001f)
        .subtype(PROP_DISTANCE)
        .description("Distance between collision samples on the surface. Smaller is more accurate "
                     "and slower. Pieces should be thicker than this");
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  const GeometrySet geometry_set = params.extract_input<GeometrySet>("Geometry"_ustr);
  const Field<bool> active_field = params.extract_input<Field<bool>>("Active"_ustr);
  const Field<float3> velocity_field = params.extract_input<Field<float3>>("Initial Velocity"_ustr);
  const float density = std::max(params.extract_input<float>("Density"_ustr), 0.001f);
  const float spacing = std::max(params.extract_input<float>("Collision Spacing"_ustr), 0.001f);

  const Mesh *mesh = geometry_set.get_mesh();
  if (mesh == nullptr || mesh->verts_num == 0) {
    params.set_output("Instances"_ustr, GeometrySet());
    return;
  }

  /* Piece of every point, numbered from zero. */
  Array<int> piece_of_point(mesh->verts_num);
  int pieces_num = 0;
  if (const VArray<int> ids = *mesh->attributes().lookup<int>("rbd_piece", AttrDomain::Point)) {
    Map<int, int> compact;
    for (const int i : piece_of_point.index_range()) {
      piece_of_point[i] = compact.lookup_or_add(ids[i], compact.size());
    }
    pieces_num = compact.size();
  }
  else {
    pieces_num = vellum::find_pieces(*mesh, piece_of_point);
  }

  const bke::MeshFieldContext context(*mesh, AttrDomain::Point);
  fn::FieldEvaluator evaluator(context, mesh->verts_num);
  evaluator.add(active_field);
  evaluator.add(velocity_field);
  evaluator.add(params.extract_input<Field<float>>("Friction"_ustr));
  evaluator.add(params.extract_input<Field<float>>("Bounce"_ustr));
  evaluator.evaluate();
  const VArraySpan<bool> active_points = evaluator.get_evaluated<bool>(0);
  const VArraySpan<float3> velocity_points = evaluator.get_evaluated<float3>(1);
  const VArraySpan<float> friction_points = evaluator.get_evaluated<float>(2);
  const VArraySpan<float> bounce_points = evaluator.get_evaluated<float>(3);
  Array<int> first_point(pieces_num, -1);
  for (const int i : piece_of_point.index_range()) {
    if (first_point[piece_of_point[i]] == -1) {
      first_point[piece_of_point[i]] = i;
    }
  }

  struct Piece {
    Mesh *mesh = nullptr;
    float3 center;
    float mass;
    float4x4 inv_inertia;
  };
  Array<Piece> pieces(pieces_num);
  threading::parallel_for(IndexRange(pieces_num), 1, [&](const IndexRange range) {
    Array<bool> selection(mesh->verts_num);
    for (const int piece : range) {
      for (const int i : selection.index_range()) {
        selection[i] = piece_of_point[i] == piece;
      }
      const std::optional<Mesh *> piece_mesh = geometry::mesh_copy_selection(
          *mesh, VArray<bool>::from_span(selection), AttrDomain::Point);
      Piece &p = pieces[piece];
      if (!piece_mesh) {
        /* No result means nothing was removed: the whole mesh is this one piece. */
        p.mesh = BKE_mesh_copy_for_eval(*mesh);
      }
      else if (*piece_mesh == nullptr) {
        continue;
      }
      else {
        p.mesh = *piece_mesh;
      }

      /* Mass from the volume, center and inertia from evenly spaced surface samples. */
      const Vector<float3> samples = rbd::sample_surface(*p.mesh, spacing, 0.0f);
      float3 center(0.0f);
      for (const float3 &s : samples) {
        center += s;
      }
      center /= float(samples.size());
      const float volume = std::abs(rbd::mesh_volume(*p.mesh));
      p.mass = density * std::max(volume, float(samples.size()) * spacing * spacing * spacing);
      const float sample_mass = p.mass / float(samples.size());
      float3x3 inertia = float3x3::zero();
      for (const float3 &s : samples) {
        const float3 r = s - center;
        const float r_sq = math::length_squared(r);
        for (const int col : IndexRange(3)) {
          for (const int row : IndexRange(3)) {
            inertia[col][row] += sample_mass * ((col == row ? r_sq : 0.0f) - r[col] * r[row]);
          }
        }
      }
      /* Keep it invertible for flat or very small pieces. */
      const float minimum = p.mass * spacing * spacing * 0.1f;
      for (const int axis : IndexRange(3)) {
        inertia[axis][axis] += minimum;
      }
      p.inv_inertia = float4x4(math::invert(inertia));
      p.center = center;
      bke::mesh_translate(*p.mesh, -center, false);
    }
  });

  std::unique_ptr<bke::Instances> instances = std::make_unique<bke::Instances>();
  Vector<int> kept;
  for (const int piece : IndexRange(pieces_num)) {
    if (pieces[piece].mesh) {
      kept.append(piece);
    }
  }
  instances->resize(kept.size());
  MutableSpan<int> handles = instances->reference_handles_for_write();
  MutableSpan<float4x4> transforms = instances->transforms_for_write();
  for (const int i : kept.index_range()) {
    const Piece &p = pieces[kept[i]];
    handles[i] = instances->add_reference(
        bke::InstanceReference(GeometrySet::from_mesh(p.mesh)));
    transforms[i] = math::from_location<float4x4>(p.center);
  }
  bke::MutableAttributeAccessor attributes = instances->attributes_for_write();
  bke::SpanAttributeWriter<float3> velocity = attributes.lookup_or_add_for_write_span<float3>(
      rbd::velocity_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float3> angular = attributes.lookup_or_add_for_write_span<float3>(
      rbd::angular_velocity_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float> mass = attributes.lookup_or_add_for_write_span<float>(
      rbd::mass_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float4x4> inv_inertia =
      attributes.lookup_or_add_for_write_span<float4x4>(rbd::inv_inertia_name,
                                                         AttrDomain::Instance);
  bke::SpanAttributeWriter<bool> active = attributes.lookup_or_add_for_write_span<bool>(
      rbd::active_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float> radius = attributes.lookup_or_add_for_write_span<float>(
      rbd::radius_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float> friction = attributes.lookup_or_add_for_write_span<float>(
      rbd::friction_name, AttrDomain::Instance);
  bke::SpanAttributeWriter<float> bounce = attributes.lookup_or_add_for_write_span<float>(
      rbd::bounce_name, AttrDomain::Instance);
  for (const int i : kept.index_range()) {
    const int piece = kept[i];
    velocity.span[i] = velocity_points[first_point[piece]];
    angular.span[i] = float3(0.0f);
    mass.span[i] = pieces[piece].mass;
    /* Per kilogram, so the solver can follow changes of the mass attribute. */
    inv_inertia.span[i] = pieces[piece].inv_inertia * pieces[piece].mass;
    friction.span[i] = friction_points[first_point[piece]];
    bounce.span[i] = bounce_points[first_point[piece]];
    active.span[i] = active_points[first_point[piece]];
    radius.span[i] = spacing * 0.5f;
  }
  velocity.finish();
  angular.finish();
  mass.finish();
  inv_inertia.finish();
  active.finish();
  friction.finish();
  bounce.finish();
  radius.finish();

  params.set_output("Instances"_ustr, GeometrySet::from_instances(instances.release()));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeRBDConfigure"_ustr);
  ntype.ui_name = "RBD Configure";
  ntype.ui_description =
      "Turn the pieces of a mesh into rigid body instances with mass and inertia, for the RBD "
      "Solver";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.declare = node_declare;
  ntype.geometry_node_execute = node_geo_exec;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_rbd_configure_cc
