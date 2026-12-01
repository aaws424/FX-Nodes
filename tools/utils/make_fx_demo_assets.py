"""
Build the FX preset node group assets: complete, working simulation scenes for every FX solver,
shown in the Add menu under FX > Presets > <solver>. Each preset makes its own scene geometry,
so adding it to any object's Geometry Nodes modifier plays a simulation right away. The settings
are grouped in panels, and most presets can use the object's own mesh or another object as a
collider instead of the built-in shapes.

Run from the repository root:
  blender -b --factory-startup --python tools/utils/make_fx_demo_assets.py -- assets/nodes/geometry_nodes_fx_demos.blend
"""

import math
import sys

import bpy

CATALOGS = {
    "FX": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e60",
    "FX/Presets": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e70",
    "Vellum": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e71",
    "POP": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e72",
    "RBD": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e73",
    "FLIP": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e74",
    "MPM": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e75",
    "Pyro": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e76",
    "PBD": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e77",
    "MPM Tools": "4f7d3b1e-6a52-4c0e-9d7a-1c2b3a4d5e65",
}


# --------------------------------------------------------------------------------------------
# Building helpers.

class Group:
    def __init__(self, name, catalog, description):
        self.tree = bpy.data.node_groups.new(name, 'GeometryNodeTree')
        self.tree.is_modifier = True
        self.tree.description = description
        self.catalog = catalog
        self.description = description
        self.panels = {}
        self.tree.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        self.tree.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        self.group_in = self.tree.nodes.new('NodeGroupInput')
        self.group_out = self.tree.nodes.new('NodeGroupOutput')

    @property
    def own_geometry(self):
        """The geometry of the object the modifier is on."""
        return self.group_in.outputs[0]

    def node(self, idname, inputs=None, **props):
        n = self.tree.nodes.new(idname)
        for key, value in props.items():
            setattr(n, key, value)
        for key, value in (inputs or {}).items():
            self.put(n.inputs[key], value)
        return n

    def link(self, a, b):
        """Link two sockets; a constant instead of `a` is set as the value of `b`."""
        if isinstance(a, bpy.types.NodeSocket):
            self.tree.links.new(a, b)
        else:
            b.default_value = a

    def put(self, socket, value):
        """Link a socket, or set a constant."""
        if isinstance(value, bpy.types.NodeSocket):
            self.link(value, socket)
        else:
            socket.default_value = value

    def param(self, name, socket_type, default=None, min_value=None, max_value=None, description="",
              panel="Settings", subtype=None):
        """A group input exposed in the modifier, in a panel, returned as the socket to link."""
        if panel not in self.panels:
            self.panels[panel] = self.tree.interface.new_panel(panel, default_closed=len(self.panels) > 1)
        item = self.tree.interface.new_socket(name, in_out='INPUT', socket_type=socket_type,
                                              parent=self.panels[panel])
        if isinstance(min_value, str):
            description, min_value = min_value, None
        if default is not None:
            item.default_value = default
        if min_value is not None:
            item.min_value = min_value
        if max_value is not None:
            item.max_value = max_value
        if subtype is not None:
            item.subtype = subtype
        item.description = description
        return next(s for s in self.group_in.outputs if s.name == name)

    def math(self, operation, a, b=0.0, c=0.0):
        n = self.node('ShaderNodeMath', {}, operation=operation)
        self.put(n.inputs[0], a); self.put(n.inputs[1], b); self.put(n.inputs[2], c)
        return n.outputs[0]

    def vmath(self, operation, a, b=None, scale=None):
        n = self.node('ShaderNodeVectorMath', {}, operation=operation)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        if scale is not None:
            self.put(n.inputs['Scale'], scale)
        return n.outputs[0]

    def combine(self, x=0.0, y=0.0, z=0.0):
        n = self.node('ShaderNodeCombineXYZ')
        self.put(n.inputs['X'], x); self.put(n.inputs['Y'], y); self.put(n.inputs['Z'], z)
        return n.outputs[0]

    def separate(self, vector):
        n = self.node('ShaderNodeSeparateXYZ')
        self.put(n.inputs[0], vector)
        return n.outputs

    def compare(self, operation, a, b):
        n = self.node('FunctionNodeCompare', {}, data_type='FLOAT', operation=operation)
        self.put(n.inputs['A'], a); self.put(n.inputs['B'], b)
        return n.outputs['Result']

    def switch(self, condition, false, true, kind='GEOMETRY'):
        n = self.node('GeometryNodeSwitch', {}, input_type=kind)
        self.put(n.inputs['Switch'], condition)
        self.put(n.inputs['False'], false); self.put(n.inputs['True'], true)
        return n.outputs[0]

    def seconds(self):
        return self.node('GeometryNodeInputSceneTime').outputs['Seconds']

    def frame(self):
        return self.node('GeometryNodeInputSceneTime').outputs['Frame']

    def position(self):
        return self.node('GeometryNodeInputPosition').outputs[0]

    def zone(self, geometry=None, states=()):
        si = self.node('GeometryNodeSimulationInput')
        so = self.node('GeometryNodeSimulationOutput')
        si.pair_with_output(so)
        for name in states:
            so.state_items.new('GEOMETRY', name)
        if geometry is not None:
            self.link(geometry, si.inputs['Geometry'])
        return si, so

    def previous(self, si, so, name, current):
        """The value of `current` on the previous frame, kept in a simulation state."""
        self.link(current, si.inputs[name]); self.link(current, so.inputs[name])
        return si.outputs[name]

    def transform(self, geometry, translation=None, rotation=None, scale=None):
        t = self.node('GeometryNodeTransform')
        self.link(geometry, t.inputs['Geometry'])
        if translation is not None:
            self.put(t.inputs['Translation'], translation)
        if rotation is not None:
            if isinstance(rotation, bpy.types.NodeSocket) and rotation.type == 'VECTOR':
                e = self.node('FunctionNodeEulerToRotation')
                self.link(rotation, e.inputs[0])
                rotation = e.outputs[0]
            self.put(t.inputs['Rotation'], rotation)
        if scale is not None:
            self.put(t.inputs['Scale'], scale)
        return t.outputs[0]

    def _moving(self, start, velocity):
        """start + velocity * seconds."""
        m = self.node('ShaderNodeVectorMath', {}, operation='MULTIPLY_ADD')
        self.put(m.inputs[0], velocity)
        self.link(self.seconds(), m.inputs[1])
        self.put(m.inputs[2], start)
        return m.outputs[0]

    def join(self, *sockets):
        j = self.node('GeometryNodeJoinGeometry')
        for s in reversed(sockets):
            self.link(s, j.inputs[0])
        return j.outputs[0]

    def named(self, name, data_type='FLOAT'):
        n = self.node('GeometryNodeInputNamedAttribute', {'Name': name}, data_type=data_type)
        return n.outputs['Attribute']

    def object_geometry(self, obj):
        info = self.node('GeometryNodeObjectInfo', {}, transform_space='RELATIVE')
        self.link(obj, info.inputs['Object'])
        return info.outputs['Geometry']

    def own_or(self, default, label="Use Object Mesh", panel="Scene"):
        """The built-in shape, or the mesh of the object the modifier is on."""
        use = self.param(label, 'NodeSocketBool', False, panel=panel,
                         description="Use this object's own mesh instead of the built-in shape")
        return self.switch(use, default, self.own_geometry)

    def collider(self, builtin=None, panel="Collision"):
        """The built-in collider joined with an optional collider object."""
        obj = self.param("Collider Object", 'NodeSocketObject', panel=panel,
                         description="Another object the simulation collides with")
        extra = self.object_geometry(obj)
        self.builtin = builtin
        return self.join(builtin, extra) if builtin is not None else extra

    def output(self, socket):
        self.link(socket, self.group_out.inputs[0])

    def finish(self):
        self.tree.asset_mark()
        self.tree.asset_data.catalog_id = CATALOGS[self.catalog]
        self.tree.asset_data.description = self.description
        layout(self.tree)


def uv_sphere(g, radius, location, segments=32, rings=16):
    s = g.node('GeometryNodeMeshUVSphere', {'Segments': segments, 'Rings': rings, 'Radius': radius})
    return g.transform(s.outputs['Mesh'], translation=location)


def cube(g, size, location, vertices=2):
    c = g.node('GeometryNodeMeshCube', {'Size': size, 'Vertices X': vertices, 'Vertices Y': vertices,
                                        'Vertices Z': vertices})
    return g.transform(c.outputs['Mesh'], translation=location)


def smooth(g, geometry):
    s = g.node('GeometryNodeSetShadeSmooth')
    g.link(geometry, s.inputs['Geometry'])
    return s.outputs[0]


def material(name, color, roughness=0.5, metallic=0.0, transmission=0.0):
    """A simple surface material so the preset looks right in a render."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs['Base Color'].default_value = (*color, 1.0)
    bsdf.inputs['Roughness'].default_value = roughness
    bsdf.inputs['Metallic'].default_value = metallic
    bsdf.inputs['Transmission Weight'].default_value = transmission
    mat.diffuse_color = (*color, 1.0)
    return mat


def with_material(g, geometry, mat):
    n = g.node('GeometryNodeSetMaterial')
    g.link(geometry, n.inputs['Geometry'])
    n.inputs['Material'].default_value = mat
    return n.outputs[0]


# --------------------------------------------------------------------------------------------
# Layout: columns by the longest chain of links from the start, nodes in a column stacked
# without overlapping. Nodes outside a simulation or repeat zone that feed into it are placed
# before it.

def node_size(n):
    width = n.width
    height = 40.0
    for s in n.outputs:
        if s.enabled and not s.hide:
            height += 22.0
    for s in n.inputs:
        if not s.enabled or s.hide:
            continue
        if s.is_linked or s.hide_value or s.type in {'GEOMETRY', 'SHADER'}:
            height += 22.0
        elif s.type in {'VECTOR', 'ROTATION'}:
            height += 90.0
        else:
            height += 24.0
    # Properties drawn in the node header area (data types, operations).
    for prop in ("data_type", "operation", "domain", "mode", "transform_space", "input_type"):
        if hasattr(n, prop):
            height += 28.0
    return width, height


def layout(tree):
    nodes = list(tree.nodes)
    preds = {n: set() for n in nodes}
    succs = {n: set() for n in nodes}
    for l in tree.links:
        preds[l.to_node].add(l.from_node)
        succs[l.from_node].add(l.to_node)
    # Zone members: reachable forward from the input and backward from the output.
    for si in [n for n in nodes if n.bl_idname in {'GeometryNodeSimulationInput', 'GeometryNodeRepeatInput'}]:
        so = si.paired_output
        fwd, stack = set(), [si]
        while stack:
            x = stack.pop()
            for y in succs[x]:
                if y not in fwd:
                    fwd.add(y); stack.append(y)
        bwd, stack = set(), [so]
        while stack:
            x = stack.pop()
            for y in preds[x]:
                if y not in bwd:
                    bwd.add(y); stack.append(y)
        members = (fwd & bwd) | {si, so}
        for m in members:
            for p in list(preds[m]):
                if p not in members and m is not si:
                    preds[si].add(p); succs[p].add(si)
    rank = {}

    def depth(n, seen=()):
        if n in rank:
            return rank[n]
        if n in seen:
            return 0
        r = 0
        for p in preds[n]:
            r = max(r, depth(p, seen + (n,)) + 1)
        rank[n] = r
        return r

    for n in nodes:
        depth(n)
    # The group output goes last, the group input first.
    last = max(rank.values()) if rank else 0
    for n in nodes:
        if n.bl_idname == 'NodeGroupOutput':
            rank[n] = last + 1
        elif n.bl_idname == 'NodeGroupInput':
            rank[n] = 0
    columns = {}
    for n in nodes:
        columns.setdefault(rank[n], []).append(n)
    x = 0.0
    y_of = {}
    for r in sorted(columns):
        col = columns[r]
        # Order by the height of the linked nodes on the left, to keep links short.
        def key(n):
            ys = [y_of[p] for p in preds[n] if p in y_of]
            return sum(ys) / len(ys) if ys else 0.0
        col.sort(key=key, reverse=True)
        sizes = [node_size(n) for n in col]
        total = sum(h for _, h in sizes) + 40.0 * (len(col) - 1)
        y = total / 2.0
        for n, (w, h) in zip(col, sizes):
            n.location = (x, y)
            y_of[n] = y - h / 2.0
            y -= h + 40.0
        x += max(w for w, _ in sizes) + 80.0


def overlaps(tree):
    boxes = []
    for n in tree.nodes:
        w, h = node_size(n)
        boxes.append((n.location.x, n.location.y - h, n.location.x + w, n.location.y))
    count = 0
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                count += 1
    return count


# --------------------------------------------------------------------------------------------
# Shared pieces.

WATER = None
SAND = None
SNOW = None
CONCRETE = None
METAL = None
CLOTH = None
GROUND_GREY = None


def make_materials():
    global WATER, SAND, SNOW, CONCRETE, METAL, CLOTH, GROUND_GREY
    WATER = material("FX Water", (0.6, 0.8, 1.0), 0.05, transmission=1.0)
    SAND = material("FX Sand", (0.76, 0.6, 0.4), 0.9)
    SNOW = material("FX Snow", (0.95, 0.97, 1.0), 0.6)
    CONCRETE = material("FX Concrete", (0.55, 0.55, 0.52), 0.9)
    METAL = material("FX Metal", (0.8, 0.8, 0.82), 0.3, metallic=1.0)
    CLOTH = material("FX Cloth", (0.7, 0.15, 0.15), 0.8)
    GROUND_GREY = material("FX Collider", (0.4, 0.4, 0.4), 0.7)


def vellum_solve(g, geometry, collider, substeps, friction, states=("Collider",), self_collide=None,
                 forces=None):
    si, so = g.zone(geometry, states=states)
    prev = g.previous(si, so, "Collider", collider)
    geometry = si.outputs['Geometry']
    if forces:
        geometry = forces(si, geometry)
    solver = g.node('GeometryNodeVellumSolver', {'Ground Plane': True})
    g.link(geometry, solver.inputs['Geometry'])
    g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.put(solver.inputs['Substeps'], substeps)
    g.put(solver.inputs['Friction'], friction)
    g.link(collider, solver.inputs['Collision Geometry'])
    g.link(prev, solver.inputs['Previous Collision Geometry'])
    if self_collide is not None:
        g.put(solver.inputs['Self Collisions'], self_collide)
    g.link(solver.outputs['Geometry'], so.inputs['Geometry'])
    return so.outputs['Geometry']


def cloth_params(g, stretch=1.0e4, bend=1.0, density=0.1):
    return dict(
        thickness=g.param("Thickness", 'NodeSocketFloat', 0.02, 0.001, 1.0, panel="Cloth"),
        density=g.param("Density", 'NodeSocketFloat', density, 0.001, 100.0, panel="Cloth",
                        description="Mass per square meter"),
        stretch=g.param("Stretch Stiffness", 'NodeSocketFloat', stretch, 0.0, 1.0e10, panel="Cloth"),
        bend=g.param("Bend Stiffness", 'NodeSocketFloat', bend, 0.0, 1.0e10, panel="Cloth"),
    )


def configure_cloth(g, mesh, p, kind='GeometryNodeVellumConfigureCloth'):
    c = g.node(kind)
    g.link(mesh, c.inputs['Geometry'])
    g.link(p['thickness'], c.inputs['Thickness']); g.link(p['density'], c.inputs['Density'])
    g.link(p['stretch'], c.inputs['Stretch Stiffness']); g.link(p['bend'], c.inputs['Bend Stiffness'])
    return c


def unpack(g, geometry):
    u = g.node('GeometryNodeVellumUnpack')
    g.link(geometry, u.inputs['Geometry'])
    return smooth(g, u.outputs[0])


# --------------------------------------------------------------------------------------------
# Vellum.

def vellum_cloth_drape():
    g = Group("Cloth Drape", "Vellum", "A large cloth falls over a ball onto the ground and folds")
    size = g.param("Size", 'NodeSocketFloat', 3.0, 0.1, 100.0, panel="Scene")
    res = g.param("Resolution", 'NodeSocketInt', 60, 4, 400, "Vertices along each side", panel="Scene")
    height = g.param("Drop Height", 'NodeSocketFloat', 2.2, 0.0, 100.0, panel="Scene")
    p = cloth_params(g)
    radius = g.param("Ball Radius", 'NodeSocketFloat', 0.7, 0.0, 100.0, panel="Collision",
                     description="Size of the built-in ball, 0 removes it")
    friction = g.param("Friction", 'NodeSocketFloat', 0.5, 0.0, 1.0, panel="Collision")
    substeps = g.param("Substeps", 'NodeSocketInt', 5, 1, 100, panel="Solver")
    self_col = g.param("Self Collisions", 'NodeSocketBool', True, panel="Solver")
    grid = g.node('GeometryNodeMeshGrid', {'Size X': size, 'Size Y': size, 'Vertices X': res,
                                           'Vertices Y': res})
    sheet = g.transform(grid.outputs['Mesh'], translation=g.combine(0, 0, height))
    sheet = g.own_or(sheet)
    cloth = configure_cloth(g, sheet, p)
    sphere = g.node('GeometryNodeMeshUVSphere', {'Radius': radius})
    ball = g.transform(sphere.outputs['Mesh'], translation=g.combine(0, 0, radius))
    collider = g.collider(ball)
    result = vellum_solve(g, cloth.outputs[0], collider, substeps, friction, self_collide=self_col)
    g.output(g.join(with_material(g, unpack(g, result), CLOTH),
                    with_material(g, smooth(g, ball), GROUND_GREY)))
    g.finish()


def vellum_flag():
    g = Group("Flag in Wind", "Vellum", "A flag held at its pole flaps in gusty wind")
    width = g.param("Width", 'NodeSocketFloat', 3.0, 0.1, 100.0, panel="Scene")
    height = g.param("Height", 'NodeSocketFloat', 2.0, 0.1, 100.0, panel="Scene")
    res = g.param("Resolution", 'NodeSocketInt', 45, 4, 400, panel="Scene")
    pole = g.param("Pole Height", 'NodeSocketFloat', 4.0, 0.1, 100.0, panel="Scene")
    wind = g.param("Wind Velocity", 'NodeSocketVector', (8.0, 0.0, 0.0), panel="Wind", subtype='VELOCITY')
    resistance = g.param("Air Resistance", 'NodeSocketFloat', 2.0, 0.0, 10.0, panel="Wind")
    gusts = g.param("Gusts", 'NodeSocketFloat', 3.0, 0.0, 100.0, panel="Wind", description="Strength of the turbulence")
    gust_size = g.param("Gust Size", 'NodeSocketFloat', 1.0, 0.01, 100.0, panel="Wind")
    p = cloth_params(g, bend=0.5)
    substeps = g.param("Substeps", 'NodeSocketInt', 8, 1, 100, panel="Solver")
    grid = g.node('GeometryNodeMeshGrid', {'Size X': width, 'Size Y': height, 'Vertices Y': res})
    cols = g.math('ROUND', g.math('MULTIPLY', res, g.math('DIVIDE', width, height)))
    g.link(cols, grid.inputs['Vertices X'])
    # Upright, with the left edge on the pole at the origin and the top at the pole's top.
    up = g.transform(grid.outputs['Mesh'], rotation=(math.pi / 2, 0, 0))
    flag_mesh = g.transform(up, translation=g.combine(g.math('MULTIPLY', width, 0.5), 0,
                                                      g.math('SUBTRACT', pole, g.math('MULTIPLY', height, 0.5))))
    cloth = configure_cloth(g, flag_mesh, p)
    pin = g.node('GeometryNodeVellumPin')
    g.link(cloth.outputs[0], pin.inputs['Geometry'])
    x = g.separate(g.position())[0]
    g.link(g.compare('LESS_THAN', x, 0.01), pin.inputs['Selection'])
    cyl = g.node('GeometryNodeMeshCylinder', {'Radius': 0.04, 'Vertices': 16, 'Depth': pole})
    pole_mesh = g.transform(cyl.outputs['Mesh'], translation=g.combine(-0.05, 0, g.math('MULTIPLY', pole, 0.5)))

    def forces(si, geometry):
        # The velocity is pulled toward the wind plus noise gusts. POP Wind is not used: it divides by
        # the point mass, and cloth points weigh grams, which makes it overshoot.
        noise = g.node('ShaderNodeTexNoise', {'Detail': 1.0}, noise_dimensions='4D')
        g.link(g.vmath('DIVIDE', g.position(), g.combine(gust_size, gust_size, gust_size)), noise.inputs['Vector'])
        g.link(g.math('MULTIPLY', g.seconds(), 0.7), noise.inputs['W'])
        gust = g.vmath('SCALE', g.vmath('SUBTRACT', noise.outputs['Color'], (0.5, 0.5, 0.5)),
                       scale=g.math('MULTIPLY', gusts, 2.0))
        target = g.vmath('ADD', wind, gust)
        mix = g.node('ShaderNodeMix', {}, data_type='VECTOR')
        g.link(g.math('MINIMUM', g.math('MULTIPLY', resistance, si.outputs['Delta Time']), 1.0), mix.inputs['Factor'])
        g.link(g.named("velocity", 'FLOAT_VECTOR'), mix.inputs['A']); g.link(target, mix.inputs['B'])
        return with_velocity(g, geometry, mix.outputs['Result'])

    self_col = g.param("Self Collisions", 'NodeSocketBool', False, panel="Solver")
    result = vellum_solve(g, pin.outputs[0], g.collider(), substeps, 0.5, forces=forces, self_collide=self_col)
    g.output(g.join(with_material(g, unpack(g, result), CLOTH), with_material(g, smooth(g, pole_mesh), METAL)))
    g.finish()


def vellum_sand_castle():
    g = Group("Wet Sand Smash", "Vellum", "A wall of wet sand grains is smashed by a rolling ball")
    block = g.param("Block Size", 'NodeSocketVector', (1.4, 0.5, 0.8), panel="Scene", subtype='XYZ')
    size = g.param("Particle Size", 'NodeSocketFloat', 0.045, 0.005, 0.5, "Diameter of the grains", panel="Scene")
    attraction = g.param("Attraction", 'NodeSocketFloat', 3.0, 0.0, 10.0, "How much the grains stick together",
                         panel="Sand")
    grain_friction = g.param("Grain Friction", 'NodeSocketFloat', 1.0, 0.0, 1.0, panel="Sand")
    radius = g.param("Ball Radius", 'NodeSocketFloat', 0.35, 0.0, 10.0, panel="Ball")
    speed = g.param("Ball Speed", 'NodeSocketFloat', 2.0, 0.0, 100.0, panel="Ball")
    start = g.param("Ball Start", 'NodeSocketFloat', -2.0, -100.0, 100.0, panel="Ball",
                    description="Distance in front of the wall where the ball starts")
    substeps = g.param("Substeps", 'NodeSocketInt', 10, 1, 100, panel="Solver")
    friction = g.param("Friction", 'NodeSocketFloat', 1.0, 0.0, 1.0, panel="Solver")
    half = g.math('MULTIPLY', g.separate(block)[2], 0.5)
    shape = g.own_or(g.transform(g.node('GeometryNodeMeshCube', {'Size': block}).outputs['Mesh'],
                                 translation=g.combine(0, 0, half)))
    fill = g.node('GeometryNodeFLIPSource', {'Jitter': 0.0})
    g.link(shape, fill.inputs['Mesh']); g.link(size, fill.inputs['Particle Separation'])
    grain = g.node('GeometryNodeVellumConfigureGrain')
    g.link(fill.outputs[0], grain.inputs['Geometry'])
    g.link(size, grain.inputs['Particle Size']); g.link(attraction, grain.inputs['Attraction'])
    g.link(grain_friction, grain.inputs['Friction'])
    sphere = g.node('GeometryNodeMeshUVSphere', {'Radius': radius})
    ball = g.transform(sphere.outputs['Mesh'],
                       translation=g._moving(g.combine(0, start, radius), g.combine(0, speed, 0)))
    result = vellum_solve(g, grain.outputs[0], g.collider(ball), substeps, friction)
    show = g.node('GeometryNodeMeshToPoints')
    g.link(result, show.inputs['Mesh']); g.link(g.named("pscale"), show.inputs['Radius'])
    g.output(g.join(with_material(g, show.outputs[0], SAND), with_material(g, smooth(g, ball), GROUND_GREY)))
    g.finish()


def vellum_soft_body():
    g = Group("Soft Body Drop", "Vellum",
              "A solid soft body made of tetrahedra drops on a ramp, squashes and bounces. Use your "
              "own closed mesh with Use Object Mesh")
    radius = g.param("Size", 'NodeSocketFloat', 0.6, 0.01, 100.0, "Radius of the built-in ball", panel="Scene")
    height = g.param("Drop Height", 'NodeSocketFloat', 2.5, 0.0, 100.0, panel="Scene")
    ramp = g.param("Ramp", 'NodeSocketBool', True, "A tilted box to land on", panel="Scene")
    res = g.param("Resolution", 'NodeSocketInt', 12, 1, 200, "Cubes of tetrahedra along the longest side",
                  panel="Soft Body")
    shape = g.param("Shape Stiffness", 'NodeSocketFloat', 1.0e5, 0.0, 1.0e12,
                    "Pascals: 1e3 jelly, 1e5 soft rubber, 1e7 hard", panel="Soft Body")
    volume = g.param("Volume Stiffness", 'NodeSocketFloat', 1.0e6, 0.0, 1.0e12, panel="Soft Body")
    density = g.param("Density", 'NodeSocketFloat', 1000.0, 0.001, 1.0e5, panel="Soft Body")
    substeps = g.param("Substeps", 'NodeSocketInt', 5, 1, 100, panel="Solver")
    friction = g.param("Friction", 'NodeSocketFloat', 0.5, 0.0, 1.0, panel="Solver")
    damping = g.param("Velocity Damping", 'NodeSocketFloat', 0.0, 0.0, 1.0, panel="Solver")
    ico = g.node('GeometryNodeMeshIcoSphere', {'Radius': radius, 'Subdivisions': 4})
    body = g.own_or(g.transform(ico.outputs['Mesh'], translation=g.combine(0, 0, height)))
    cfg = g.node('GeometryNodeVellumConfigureTetSoftBody')
    g.link(body, cfg.inputs['Mesh']); g.link(res, cfg.inputs['Resolution'])
    g.link(shape, cfg.inputs['Shape Stiffness']); g.link(volume, cfg.inputs['Volume Stiffness'])
    g.link(density, cfg.inputs['Density'])
    box = g.transform(g.node('GeometryNodeMeshCube', {'Size': (3.0, 2.0, 0.3)}).outputs['Mesh'],
                      translation=(0.4, 0, 0.6), rotation=(0, 0.35, 0))
    builtin = g.switch(ramp, g.node('GeometryNodePoints', {'Count': 0}).outputs[0], box)
    collider = g.collider(builtin)
    si, so = g.zone(cfg.outputs['Geometry'], states=["Collider"])
    prev = g.previous(si, so, "Collider", collider)
    solver = g.node('GeometryNodeVellumSolver', {'Ground Plane': True})
    g.link(si.outputs['Geometry'], solver.inputs['Geometry']); g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.link(substeps, solver.inputs['Substeps']); g.link(friction, solver.inputs['Friction'])
    g.link(damping, solver.inputs['Velocity Damping'])
    g.link(collider, solver.inputs['Collision Geometry']); g.link(prev, solver.inputs['Previous Collision Geometry'])
    g.link(solver.outputs['Geometry'], so.inputs['Geometry'])
    deform = g.node('GeometryNodeVellumTetDeform')
    g.link(cfg.outputs['Embedded Mesh'], deform.inputs['Mesh']); g.link(so.outputs['Geometry'], deform.inputs['Tetrahedra'])
    g.output(g.join(with_material(g, smooth(g, deform.outputs[0]), CLOTH), with_material(g, builtin, GROUND_GREY)))
    g.finish()


def vellum_balloon():
    g = Group("Balloon Drop", "Vellum", "Inflated balloons fall, squash on the ground and bounce")
    radius = g.param("Radius", 'NodeSocketFloat', 0.5, 0.01, 100.0, panel="Scene")
    height = g.param("Drop Height", 'NodeSocketFloat', 2.0, 0.0, 100.0, panel="Scene")
    count = g.param("Count", 'NodeSocketInt', 3, 1, 50, "Balloons stacked above each other", panel="Scene")
    subdiv = g.param("Subdivisions", 'NodeSocketInt', 3, 1, 6, panel="Scene")
    pressure = g.param("Pressure Stiffness", 'NodeSocketFloat', 1.0, 0.0, 10.0, panel="Balloon")
    volume = g.param("Rest Volume Scale", 'NodeSocketFloat', 1.0, 0.1, 5.0, panel="Balloon",
                     description="Above 1 inflates the balloons more")
    p = cloth_params(g, stretch=1.0e4, bend=0.5)
    substeps = g.param("Substeps", 'NodeSocketInt', 6, 1, 100, panel="Solver")
    ico = g.node('GeometryNodeMeshIcoSphere', {'Radius': radius, 'Subdivisions': subdiv})
    line = g.node('GeometryNodeMeshLine', {'Count': count})
    g.link(g.combine(0, 0, height), line.inputs['Start Location'])
    g.link(g.combine(0.15, 0, g.math('MULTIPLY', radius, 2.3)), line.inputs['Offset'])
    inst = g.node('GeometryNodeInstanceOnPoints')
    g.link(line.outputs[0], inst.inputs['Points']); g.link(ico.outputs['Mesh'], inst.inputs['Instance'])
    real = g.node('GeometryNodeRealizeInstances')
    g.link(inst.outputs[0], real.inputs['Geometry'])
    balloon = configure_cloth(g, g.own_or(real.outputs[0]), p, 'GeometryNodeVellumConfigureBalloon')
    g.link(pressure, balloon.inputs['Pressure Stiffness']); g.link(volume, balloon.inputs['Rest Volume Scale'])
    result = vellum_solve(g, balloon.outputs[0], g.collider(), substeps, 0.5, self_collide=True)
    g.output(with_material(g, unpack(g, result), CLOTH))
    g.finish()


# --------------------------------------------------------------------------------------------
# POP.

def pop_integrate(g, geometry, dt, gravity=None):
    """velocity += gravity * dt, then position += velocity * dt."""
    if gravity is not None:
        add = g.vmath('ADD', g.named("velocity", 'FLOAT_VECTOR'), g.vmath('SCALE', gravity, scale=dt))
        store = g.node('GeometryNodeStoreNamedAttribute', {'Name': "velocity"}, data_type='FLOAT_VECTOR')
        g.link(geometry, store.inputs['Geometry']); g.link(add, store.inputs['Value'])
        geometry = store.outputs[0]
    move = g.node('GeometryNodeSetPosition')
    g.link(geometry, move.inputs['Geometry'])
    g.link(g.vmath('SCALE', g.named("velocity", 'FLOAT_VECTOR'), scale=dt), move.inputs['Offset'])
    return move.outputs[0]


def with_velocity(g, points, velocity):
    store = g.node('GeometryNodeStoreNamedAttribute', {'Name': "velocity"}, data_type='FLOAT_VECTOR')
    g.link(points, store.inputs['Geometry']); g.put(store.inputs['Value'], velocity)
    return store.outputs[0]


def delete_below(g, geometry, z):
    d = g.node('GeometryNodeDeleteGeometry')
    g.link(geometry, d.inputs['Geometry'])
    g.link(g.compare('LESS_THAN', g.separate(g.position())[2], z), d.inputs['Selection'])
    return d.outputs[0]


def drag_and_noise(g, si, geometry, drag, amplitude, swirl):
    d = g.node('GeometryNodePOPDrag')
    g.link(geometry, d.inputs['Geometry']); g.link(si.outputs['Delta Time'], d.inputs['Delta Time'])
    g.link(drag, d.inputs['Air Resistance'])
    c = g.node('GeometryNodePOPCurlNoise')
    g.link(d.outputs[0], c.inputs['Geometry']); g.link(si.outputs['Delta Time'], c.inputs['Delta Time'])
    g.link(amplitude, c.inputs['Amplitude']); g.link(swirl, c.inputs['Swirl Size'])
    return c.outputs[0]


def points_out(g, geometry, radius, mat=None):
    r = g.node('GeometryNodeSetPointRadius')
    g.link(geometry, r.inputs['Points']); g.put(r.inputs['Radius'], radius)
    return with_material(g, r.outputs[0], mat) if mat else r.outputs[0]


def gravity_param(g, panel="Forces"):
    return g.param("Gravity", 'NodeSocketVector', (0, 0, -9.81), panel=panel, subtype='ACCELERATION')


def pop_fountain():
    g = Group("Fountain", "POP", "Water drops shoot up from a nozzle, spread, swirl and fall")
    rate = g.param("Rate", 'NodeSocketFloat', 3000.0, 0.0, 1.0e6, "New particles per square meter per frame",
                   panel="Emission")
    nozzle = g.param("Nozzle Radius", 'NodeSocketFloat', 0.2, 0.001, 100.0, panel="Emission")
    speed = g.param("Speed", 'NodeSocketFloat', 7.0, 0.0, 100.0, panel="Emission")
    spread = g.param("Spread", 'NodeSocketFloat', 0.15, 0.0, 2.0, "Sideways part of the speed", panel="Emission")
    gravity = gravity_param(g)
    drag = g.param("Air Resistance", 'NodeSocketFloat', 0.3, 0.0, 10.0, panel="Forces")
    noise = g.param("Noise", 'NodeSocketFloat', 1.0, 0.0, 100.0, panel="Forces")
    swirl = g.param("Noise Size", 'NodeSocketFloat', 0.5, 0.01, 100.0, panel="Forces")
    size = g.param("Particle Radius", 'NodeSocketFloat', 0.015, 0.0001, 1.0, panel="Output")
    si, so = g.zone(g.node('GeometryNodePoints', {'Count': 0}).outputs[0])
    disc = g.node('GeometryNodeMeshCircle', {'Radius': nozzle}, fill_type='NGON')
    seed = g.node('FunctionNodeFloatToInt'); g.link(g.frame(), seed.inputs[0])
    emit = g.node('GeometryNodeDistributePointsOnFaces')
    g.link(g.own_or(disc.outputs[0], "Emit From Object", "Emission"), emit.inputs['Mesh'])
    g.link(rate, emit.inputs['Density']); g.link(seed.outputs[0], emit.inputs['Seed'])
    rnd = g.node('FunctionNodeRandomValue', {}, data_type='FLOAT_VECTOR')
    g.link(g.combine(g.math('MULTIPLY', spread, -1.0), g.math('MULTIPLY', spread, -1.0), 0.85), rnd.inputs['Min'])
    g.link(g.combine(spread, spread, 1.0), rnd.inputs['Max'])
    g.link(seed.outputs[0], rnd.inputs['Seed'])
    new = with_velocity(g, emit.outputs['Points'], g.vmath('SCALE', rnd.outputs['Value'], scale=speed))
    moved = pop_integrate(g, drag_and_noise(g, si, g.join(si.outputs['Geometry'], new), drag, noise, swirl),
                          si.outputs['Delta Time'], gravity)
    g.link(delete_below(g, moved, 0.0), so.inputs['Geometry'])
    g.output(points_out(g, so.outputs['Geometry'], size, WATER))
    g.finish()


def pop_swarm():
    g = Group("Swarm", "POP", "A swarm chases a goal circling overhead, or an object you pick")
    count_sep = g.param("Spacing", 'NodeSocketFloat', 0.06, 0.005, 10.0, "Distance between particles at the start",
                        panel="Scene")
    circle = g.param("Circle Radius", 'NodeSocketFloat', 2.5, 0.0, 100.0, panel="Goal")
    goal_height = g.param("Goal Height", 'NodeSocketFloat', 2.0, -100.0, 100.0, panel="Goal")
    goal_speed = g.param("Goal Speed", 'NodeSocketFloat', 1.0, 0.0, 100.0, "Turns per 2 pi seconds", panel="Goal")
    goal_obj = g.param("Goal Object", 'NodeSocketObject', panel="Goal", description="Follow this object instead")
    use_obj = g.param("Follow Object", 'NodeSocketBool', False, panel="Goal")
    strength = g.param("Force Strength", 'NodeSocketFloat', 5.0, 0.0, 1000.0, panel="Forces")
    noise = g.param("Noise", 'NodeSocketFloat', 3.0, 0.0, 100.0, panel="Forces")
    swirl = g.param("Noise Size", 'NodeSocketFloat', 0.6, 0.01, 100.0, panel="Forces")
    drag = g.param("Air Resistance", 'NodeSocketFloat', 1.0, 0.0, 100.0, panel="Forces")
    size = g.param("Particle Radius", 'NodeSocketFloat', 0.015, 0.0001, 1.0, panel="Output")
    box = g.own_or(cube(g, (1.5, 1.5, 1.5), (0, 0, 1.0)))
    fill = g.node('GeometryNodeFLIPSource', {'Jitter': 1.0})
    g.link(box, fill.inputs['Mesh']); g.link(count_sep, fill.inputs['Particle Separation'])
    si, so = g.zone(fill.outputs[0])
    t = g.math('MULTIPLY', g.seconds(), goal_speed)
    circling = g.combine(g.math('MULTIPLY', g.math('COSINE', t), circle),
                         g.math('MULTIPLY', g.math('SINE', t), circle), goal_height)
    info = g.node('GeometryNodeObjectInfo', {}, transform_space='RELATIVE')
    g.link(goal_obj, info.inputs['Object'])
    goal = g.switch(use_obj, circling, info.outputs['Location'], 'VECTOR')
    attract = g.node('GeometryNodePOPAttract', {'Radius': 0.0})
    g.link(si.outputs['Geometry'], attract.inputs['Geometry']); g.link(si.outputs['Delta Time'], attract.inputs['Delta Time'])
    g.link(goal, attract.inputs['Goal']); g.link(strength, attract.inputs['Force Strength'])
    moved = pop_integrate(g, drag_and_noise(g, si, attract.outputs[0], drag, noise, swirl), si.outputs['Delta Time'])
    g.link(moved, so.inputs['Geometry'])
    g.output(points_out(g, so.outputs['Geometry'], size))
    g.finish()


def pop_snowfall():
    g = Group("Snowfall", "POP", "Snowflakes fall over a large area, blown by gusty wind")
    area = g.param("Area Size", 'NodeSocketFloat', 10.0, 0.1, 1000.0, panel="Emission")
    height = g.param("Height", 'NodeSocketFloat', 6.0, 0.0, 1000.0, panel="Emission")
    rate = g.param("Rate", 'NodeSocketFloat', 20.0, 0.0, 1.0e5, "New flakes per square meter per frame",
                   panel="Emission")
    wind = g.param("Wind Velocity", 'NodeSocketVector', (1.0, 0.3, 0.0), panel="Forces", subtype='VELOCITY')
    drag = g.param("Air Resistance", 'NodeSocketFloat', 6.0, 0.0, 100.0, "High values make flakes fall slowly",
                   panel="Forces")
    noise = g.param("Turbulence", 'NodeSocketFloat', 4.0, 0.0, 100.0, panel="Forces")
    swirl = g.param("Turbulence Size", 'NodeSocketFloat', 1.5, 0.01, 100.0, panel="Forces")
    size = g.param("Flake Radius", 'NodeSocketFloat', 0.01, 0.0001, 1.0, panel="Output")
    si, so = g.zone(g.node('GeometryNodePoints', {'Count': 0}).outputs[0])
    plane = g.node('GeometryNodeMeshGrid', {'Size X': area, 'Size Y': area, 'Vertices X': 2, 'Vertices Y': 2})
    sky = g.transform(plane.outputs['Mesh'], translation=g.combine(0, 0, height))
    seed = g.node('FunctionNodeFloatToInt'); g.link(g.frame(), seed.inputs[0])
    emit = g.node('GeometryNodeDistributePointsOnFaces')
    g.link(sky, emit.inputs['Mesh']); g.link(rate, emit.inputs['Density']); g.link(seed.outputs[0], emit.inputs['Seed'])
    new = with_velocity(g, emit.outputs['Points'], (0, 0, -1.0))
    w = g.node('GeometryNodePOPWind')
    g.link(g.join(si.outputs['Geometry'], new), w.inputs['Geometry']); g.link(si.outputs['Delta Time'], w.inputs['Delta Time'])
    g.link(wind, w.inputs['Wind Velocity']); g.link(drag, w.inputs['Air Resistance'])
    c = g.node('GeometryNodePOPCurlNoise')
    g.link(w.outputs[0], c.inputs['Geometry']); g.link(si.outputs['Delta Time'], c.inputs['Delta Time'])
    g.link(noise, c.inputs['Amplitude']); g.link(swirl, c.inputs['Swirl Size'])
    moved = pop_integrate(g, c.outputs[0], si.outputs['Delta Time'], (0, 0, -9.81))
    g.link(delete_below(g, moved, 0.0), so.inputs['Geometry'])
    g.output(points_out(g, so.outputs['Geometry'], size, SNOW))
    g.finish()


def pop_sparks():
    g = Group("Sparks Burst", "POP", "A burst of sparks flies out, arcs down and dies on the ground")
    count = g.param("Count", 'NodeSocketInt', 3000, 0, 1000000, panel="Emission")
    center = g.param("Center", 'NodeSocketVector', (0, 0, 1.5), panel="Emission", subtype='TRANSLATION')
    speed = g.param("Speed", 'NodeSocketFloat', 6.0, 0.0, 100.0, panel="Emission")
    frame = g.param("Burst Frame", 'NodeSocketInt', 2, 0, 100000, panel="Emission")
    repeat = g.param("Repeat Every", 'NodeSocketInt', 48, 0, 100000, "Frames between bursts, 0 for one burst",
                     panel="Emission")
    gravity = gravity_param(g)
    drag = g.param("Air Resistance", 'NodeSocketFloat', 0.8, 0.0, 100.0, panel="Forces")
    size = g.param("Spark Radius", 'NodeSocketFloat', 0.008, 0.0001, 1.0, panel="Output")
    si, so = g.zone(g.node('GeometryNodePoints', {'Count': 0}).outputs[0])
    # Burst when (frame - burst frame) is 0, or a multiple of the repeat interval.
    since = g.math('SUBTRACT', g.frame(), frame)
    period = g.math('MAXIMUM', repeat, 1.0)
    phase = g.math('FLOORED_MODULO', since, period)
    once = g.compare('EQUAL', since, 0.0)
    again = g.node('FunctionNodeBooleanMath', {}, operation='AND')
    g.link(g.compare('EQUAL', phase, 0.0), again.inputs[0])
    both = g.node('FunctionNodeBooleanMath', {}, operation='AND')
    g.link(g.compare('GREATER_THAN', repeat, 0.0), both.inputs[0])
    g.link(g.compare('GREATER_EQUAL', since, 0.0), both.inputs[1])
    g.link(both.outputs[0], again.inputs[1])
    burst = g.node('FunctionNodeBooleanMath', {}, operation='OR')
    g.link(once, burst.inputs[0]); g.link(again.outputs[0], burst.inputs[1])
    pts = g.node('GeometryNodePoints')
    g.link(count, pts.inputs['Count']); g.link(center, pts.inputs['Position'])
    seed = g.node('FunctionNodeFloatToInt'); g.link(g.frame(), seed.inputs[0])
    rnd = g.node('FunctionNodeRandomValue', {'Min': (-1, -1, -0.3), 'Max': (1, 1, 1)}, data_type='FLOAT_VECTOR')
    g.link(seed.outputs[0], rnd.inputs['Seed'])
    speeds = g.node('FunctionNodeRandomValue', {'Min': 0.3, 'Max': 1.0}, data_type='FLOAT')
    g.link(seed.outputs[0], speeds.inputs['Seed'])
    vel = g.vmath('SCALE', g.vmath('NORMALIZE', rnd.outputs['Value']),
                  scale=g.math('MULTIPLY', speeds.outputs[0], speed))
    new = g.switch(burst.outputs[0], g.node('GeometryNodePoints', {'Count': 0}).outputs[0], with_velocity(g, pts.outputs[0], vel))
    moved = pop_integrate(g, drag_and_noise(g, si, g.join(si.outputs['Geometry'], new), drag, 0.2, 0.5),
                          si.outputs['Delta Time'], gravity)
    g.link(delete_below(g, moved, 0.0), so.inputs['Geometry'])
    g.output(points_out(g, so.outputs['Geometry'], size))
    g.finish()


# --------------------------------------------------------------------------------------------
# RBD.

def fracture(g, mesh, density, seed):
    volume = g.node('GeometryNodeMeshToVolume', {'Voxel Amount': 48.0})
    g.link(mesh, volume.inputs['Mesh'])
    seeds = g.node('GeometryNodeDistributePointsInVolume')
    g.link(volume.outputs[0], seeds.inputs['Volume'])
    g.link(density, seeds.inputs['Density']); g.link(seed, seeds.inputs['Seed'])
    pieces = g.node('GeometryNodeVoronoiFracture')
    g.link(mesh, pieces.inputs['Mesh']); g.link(seeds.outputs[0], pieces.inputs['Points'])
    return pieces.outputs[0]


def rbd_params(g, density=1000.0, friction=0.6, bounce=0.2):
    return dict(density=g.param("Density", 'NodeSocketFloat', density, 0.1, 1.0e5, "Kilograms per cubic meter",
                                panel="Pieces"),
                friction=g.param("Friction", 'NodeSocketFloat', friction, 0.0, 2.0, panel="Pieces"),
                bounce=g.param("Bounce", 'NodeSocketFloat', bounce, 0.0, 1.0, panel="Pieces"))


def rbd_configure(g, mesh, p):
    c = g.node('GeometryNodeRBDConfigure', {'Collision Spacing': 0.05})
    g.link(mesh, c.inputs['Geometry'])
    g.link(p['density'], c.inputs['Density']); g.link(p['friction'], c.inputs['Friction'])
    g.link(p['bounce'], c.inputs['Bounce'])
    return c.outputs[0]


def rbd_solve(g, pieces, collider, glue=None):
    substeps = g.param("Substeps", 'NodeSocketInt', 10, 1, 200, panel="Solver")
    sleep = g.param("Sleep", 'NodeSocketBool', True, "Resting pieces stop being simulated", panel="Solver")
    if glue is not None:
        c = g.node('GeometryNodeRBDConstraintsFromProximity', {'Search Distance': 0.05})
        g.link(pieces, c.inputs['Geometry']); g.link(glue, c.inputs['Strength'])
        pieces = c.outputs[0]
    si, so = g.zone(pieces, states=["Collider"])
    prev = g.previous(si, so, "Collider", collider)
    solver = g.node('GeometryNodeRBDSolver', {'Ground Plane': True})
    g.link(si.outputs['Geometry'], solver.inputs['Geometry']); g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.link(substeps, solver.inputs['Substeps']); g.link(sleep, solver.inputs['Sleep'])
    g.link(collider, solver.inputs['Collision Geometry']); g.link(prev, solver.inputs['Previous Collision Geometry'])
    g.link(solver.outputs[0], so.inputs['Geometry'])
    real = g.node('GeometryNodeRealizeInstances')
    g.link(so.outputs['Geometry'], real.inputs['Geometry'])
    return real.outputs[0]


def rbd_fracture_drop():
    g = Group("Fracture Drop", "RBD", "A block breaks into Voronoi pieces that hit the ground and scatter")
    size = g.param("Size", 'NodeSocketVector', (1.5, 1.5, 1.5), panel="Scene", subtype='XYZ')
    height = g.param("Drop Height", 'NodeSocketFloat', 1.5, 0.0, 100.0, "Height of the bottom", panel="Scene")
    tilt = g.param("Tilt", 'NodeSocketVector', (0.4, 0.3, 0.2), panel="Scene", subtype='EULER')
    pieces = g.param("Piece Density", 'NodeSocketFloat', 20.0, 0.1, 5000.0, "Pieces per cubic meter", panel="Fracture")
    seed = g.param("Seed", 'NodeSocketInt', 0, panel="Fracture")
    p = rbd_params(g, 2400.0)
    block = g.node('GeometryNodeMeshCube', {'Size': size}).outputs['Mesh']
    lift = g.math('ADD', height, g.math('MULTIPLY', g.vmath('LENGTH', size).node.outputs['Value'], 0.5))
    block = g.own_or(g.transform(block, translation=g.combine(0, 0, lift), rotation=tilt))
    result = rbd_solve(g, rbd_configure(g, fracture(g, block, pieces, seed), p), g.collider())
    g.output(with_material(g, result, CONCRETE))
    g.finish()


def rbd_smash(name, description, wall_size, density, glue, ball_radius, ball_speed, ball_height):
    g = Group(name, "RBD", description)
    size = g.param("Wall Size", 'NodeSocketVector', wall_size, panel="Scene", subtype='XYZ')
    pieces = g.param("Piece Density", 'NodeSocketFloat', density, 0.1, 5000.0, "Pieces per cubic meter", panel="Fracture")
    seed = g.param("Seed", 'NodeSocketInt', 0, panel="Fracture")
    strength = g.param("Glue Strength", 'NodeSocketFloat', glue, 0.0, 1.0e6, "Force that breaks the glue between pieces",
                       panel="Fracture")
    p = rbd_params(g, 2000.0)
    radius = g.param("Ball Radius", 'NodeSocketFloat', ball_radius, 0.0, 100.0, panel="Wrecking Ball")
    speed = g.param("Ball Speed", 'NodeSocketFloat', ball_speed, 0.0, 1000.0, panel="Wrecking Ball")
    height = g.param("Ball Height", 'NodeSocketFloat', ball_height, -100.0, 100.0, panel="Wrecking Ball")
    start = g.param("Ball Start", 'NodeSocketFloat', -3.0, -1000.0, 1000.0, panel="Wrecking Ball")
    half = g.math('MULTIPLY', g.separate(size)[2], 0.5)
    wall = g.transform(g.node('GeometryNodeMeshCube', {'Size': size}).outputs['Mesh'], translation=g.combine(0, 0, half))
    wall = g.own_or(wall)
    sphere = g.node('GeometryNodeMeshUVSphere', {'Radius': radius})
    ball = g.transform(sphere.outputs['Mesh'], translation=g._moving(g.combine(0, start, height), g.combine(0, speed, 0)))
    result = rbd_solve(g, rbd_configure(g, fracture(g, wall, pieces, seed), p), g.collider(ball), glue=strength)
    g.output(g.join(with_material(g, result, CONCRETE), with_material(g, smooth(g, ball), METAL)))
    g.finish()


def rbd_dominoes():
    g = Group("Domino Run", "RBD", "A long row of dominoes topples one after another")
    count = g.param("Count", 'NodeSocketInt', 30, 1, 10000, panel="Scene")
    spacing = g.param("Spacing", 'NodeSocketFloat', 0.35, 0.01, 100.0, panel="Scene")
    size = g.param("Domino Size", 'NodeSocketVector', (0.08, 0.4, 0.7), panel="Scene", subtype='XYZ')
    curve = g.param("Curve", 'NodeSocketFloat', 0.5, -10.0, 10.0, "Bends the row to the side", panel="Scene")
    p = rbd_params(g, 700.0, 0.5, 0.05)
    push = g.param("Push Speed", 'NodeSocketFloat', 1.5, 0.0, 100.0, "Speed of the ball that starts the run",
                   panel="Push")
    line = g.node('GeometryNodeMeshLine', {'Start Location': (0, 0, 0)})
    g.link(count, line.inputs['Count']); g.link(g.combine(spacing, 0, 0), line.inputs['Offset'])
    # Bend: y += curve * x^2 / length.
    x = g.separate(g.position())[0]
    bend = g.node('GeometryNodeSetPosition')
    g.link(line.outputs[0], bend.inputs['Geometry'])
    length = g.math('MAXIMUM', g.math('MULTIPLY', count, spacing), 0.01)
    g.link(g.combine(0, g.math('DIVIDE', g.math('MULTIPLY', curve, g.math('MULTIPLY', x, x)), length), 0),
           bend.inputs['Offset'])
    half = g.math('MULTIPLY', g.separate(size)[2], 0.5)
    domino = g.transform(g.node('GeometryNodeMeshCube', {'Size': size}).outputs['Mesh'], translation=g.combine(0, 0, half))
    inst = g.node('GeometryNodeInstanceOnPoints')
    g.link(bend.outputs[0], inst.inputs['Points']); g.link(domino, inst.inputs['Instance'])
    real = g.node('GeometryNodeRealizeInstances')
    g.link(inst.outputs[0], real.inputs['Geometry'])
    ball = g.transform(g.node('GeometryNodeMeshUVSphere', {'Radius': 0.12}).outputs['Mesh'],
                       translation=g._moving(g.combine(-0.6, 0, g.math('MULTIPLY', half, 1.6)), g.combine(push, 0, 0)))
    # The ball stops after a second, once the first domino is falling.
    stop = g.compare('LESS_THAN', g.seconds(), 1.0)
    pusher = g.switch(stop, g.node('GeometryNodePoints', {'Count': 0}).outputs[0], ball)
    result = rbd_solve(g, rbd_configure(g, real.outputs[0], p), g.collider(pusher))
    g.output(g.join(with_material(g, result, CLOTH), with_material(g, smooth(g, pusher), METAL)))
    g.finish()


# --------------------------------------------------------------------------------------------
# FLIP.

def fluid_output(g, points, separation, mat=None):
    surface = g.param("Mesh Surface", 'NodeSocketBool', True, panel="Output",
                      description="Output a surface mesh instead of the particles")
    smoothing = g.param("Smoothing", 'NodeSocketInt', 2, 0, 20, panel="Output")
    mesh = g.node('GeometryNodeParticleFluidSurface')
    g.link(points, mesh.inputs['Points']); g.link(separation, mesh.inputs['Particle Separation'])
    g.link(smoothing, mesh.inputs['Smoothing'])
    result = g.switch(surface, points, smooth(g, mesh.outputs[0]))
    return with_material(g, result, mat) if mat else result


def tank_params(g, size, sep=0.05):
    return dict(size=g.param("Tank Size", 'NodeSocketVector', size, panel="Tank", subtype='XYZ'),
                sep=g.param("Particle Separation", 'NodeSocketFloat', sep, 0.002, 1.0, panel="Tank",
                            description="Smaller is more detailed and slower"))


def tank_domain(g, size):
    half = g.vmath('SCALE', size, scale=0.5)
    sx, sy, sz = g.separate(half)
    return g.combine(g.math('MULTIPLY', sx, -1.0), g.math('MULTIPLY', sy, -1.0), 0), \
        g.combine(sx, sy, g.math('MULTIPLY', sz, 2.0))


def flip_settings(g):
    return dict(visc=g.param("Viscosity", 'NodeSocketFloat', 0.0, 0.0, 1.0e6, panel="Liquid"),
                tension=g.param("Surface Tension", 'NodeSocketFloat', 0.0, 0.0, 100.0, panel="Liquid"),
                substeps=g.param("Max Substeps", 'NodeSocketInt', 8, 1, 100, panel="Solver"))


def flip_solve(g, start, tp, fs, dmin, dmax, collider, source=None, source_velocity=None, emit=None):
    si, so = g.zone(start, states=["Collider"])
    prev = g.previous(si, so, "Collider", collider)
    solver = g.node('GeometryNodeFLIPSolver')
    g.link(si.outputs['Geometry'], solver.inputs['Points']); g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.link(tp['sep'], solver.inputs['Particle Separation'])
    g.link(dmin, solver.inputs['Domain Min']); g.link(dmax, solver.inputs['Domain Max'])
    g.link(collider, solver.inputs['Collision Geometry']); g.link(prev, solver.inputs['Previous Collision Geometry'])
    g.link(fs['visc'], solver.inputs['Viscosity']); g.link(fs['tension'], solver.inputs['Surface Tension'])
    g.link(fs['substeps'], solver.inputs['Max Substeps'])
    if source is not None:
        g.link(source, solver.inputs['Source'])
        g.put(solver.inputs['Source Velocity'], source_velocity)
        g.put(solver.inputs['Emit'], emit)
    g.link(solver.outputs['Points'], so.inputs['Geometry'])
    return so.outputs['Geometry']


def water_block(g, tp, fraction, offset):
    """A block of water filling `fraction` of the tank, moved by `offset` (in tank sizes)."""
    size = g.vmath('MULTIPLY', tp['size'], fraction)
    center = g.vmath('ADD', g.vmath('MULTIPLY', tp['size'], offset), g.combine(0, 0, g.math('MULTIPLY', g.separate(size)[2], 0.5)))
    block = g.transform(g.node('GeometryNodeMeshCube', {'Size': size}).outputs['Mesh'], translation=center)
    src = g.node('GeometryNodeFLIPSource')
    g.link(block, src.inputs['Mesh']); g.link(tp['sep'], src.inputs['Particle Separation'])
    return src.outputs[0]


def flip_dam_break():
    g = Group("Dam Break", "FLIP", "A column of water collapses, runs into a pillar and sloshes in a tank")
    tp = tank_params(g, (4.0, 1.5, 1.5))
    width = g.param("Water Width", 'NodeSocketFloat', 0.3, 0.01, 1.0, "Fraction of the tank length", panel="Scene")
    depth = g.param("Water Height", 'NodeSocketFloat', 0.6, 0.01, 1.0, "Fraction of the tank height", panel="Scene")
    pillar = g.param("Pillar", 'NodeSocketBool', True, "A pillar in the middle of the tank", panel="Scene")
    fs = flip_settings(g)
    dmin, dmax = tank_domain(g, tp['size'])
    frac = g.combine(width, 1.0, depth)
    offset = g.combine(g.math('MULTIPLY', g.math('SUBTRACT', 1.0, width), -0.5), 0, 0)
    start = water_block(g, tp, frac, offset)
    post = cube(g, (0.3, 0.3, 1.2), (0.4, 0, 0.6))
    obstacle = g.collider(g.switch(pillar, g.node('GeometryNodePoints', {'Count': 0}).outputs[0], post))
    points = flip_solve(g, start, tp, fs, dmin, dmax, obstacle)
    g.output(g.join(fluid_output(g, points, tp['sep'], WATER), with_material(g, g.builtin, GROUND_GREY)))
    g.finish()


def flip_pour():
    g = Group("Pour", "FLIP", "Water pours from a nozzle onto a step and fills a tank")
    tp = tank_params(g, (3.0, 1.5, 1.5))
    nozzle_pos = g.param("Nozzle Position", 'NodeSocketVector', (-1.2, 0, 1.3), panel="Emission", subtype='TRANSLATION')
    nozzle_r = g.param("Nozzle Radius", 'NodeSocketFloat', 0.12, 0.005, 10.0, panel="Emission")
    velocity = g.param("Velocity", 'NodeSocketVector', (2.5, 0, 0), panel="Emission", subtype='VELOCITY')
    stop = g.param("Stop Frame", 'NodeSocketInt', 120, 0, 100000, panel="Emission")
    fs = flip_settings(g)
    dmin, dmax = tank_domain(g, tp['size'])
    nozzle = g.own_or(uv_sphere(g, nozzle_r, nozzle_pos, 16, 8), "Emit From Object", "Emission")
    step = cube(g, (0.5, 1.5, 0.5), (0.3, 0, 0.25))
    emit = g.compare('LESS_THAN', g.frame(), stop)
    obstacle = g.collider(step)
    points = flip_solve(g, g.node('GeometryNodePoints', {'Count': 0}).outputs[0], tp, fs, dmin, dmax, obstacle,
                        nozzle, velocity, emit)
    g.output(g.join(fluid_output(g, points, tp['sep'], WATER), with_material(g, g.builtin, GROUND_GREY)))
    g.finish()


def flip_wave_tank():
    g = Group("Wave Tank", "FLIP", "A paddle pushes back and forth and makes waves that break on a beach")
    tp = tank_params(g, (6.0, 1.0, 1.2), 0.06)
    depth = g.param("Water Depth", 'NodeSocketFloat', 0.4, 0.01, 1.0, "Fraction of the tank height", panel="Scene")
    beach = g.param("Beach", 'NodeSocketBool', True, "A slope at the far end", panel="Scene")
    amplitude = g.param("Paddle Stroke", 'NodeSocketFloat', 0.4, 0.0, 10.0, panel="Paddle")
    period = g.param("Paddle Period", 'NodeSocketFloat', 1.6, 0.05, 100.0, "Seconds per stroke", panel="Paddle")
    fs = flip_settings(g)
    dmin, dmax = tank_domain(g, tp['size'])
    start = water_block(g, tp, g.combine(0.85, 1.0, depth), (0.07, 0, 0))
    sx = g.separate(tp['size'])
    phase = g.math('MULTIPLY', g.math('DIVIDE', g.seconds(), period), 2.0 * math.pi)
    x = g.math('ADD', g.math('MULTIPLY', sx[0], -0.45), g.math('MULTIPLY', g.math('SINE', phase), amplitude))
    paddle = g.transform(g.node('GeometryNodeMeshCube', {'Size': (0.1, 1.2, 1.5)}).outputs['Mesh'],
                         translation=g.combine(x, 0, 0.7))
    slope = g.transform(g.node('GeometryNodeMeshCube', {'Size': (2.0, 1.2, 0.1)}).outputs['Mesh'],
                        translation=g.combine(g.math('MULTIPLY', sx[0], 0.38), 0, 0.3), rotation=(0, -0.3, 0))
    obstacle = g.collider(g.join(paddle, g.switch(beach, g.node('GeometryNodePoints', {'Count': 0}).outputs[0], slope)))
    points = flip_solve(g, start, tp, fs, dmin, dmax, obstacle)
    g.output(g.join(fluid_output(g, points, tp['sep'], WATER), with_material(g, g.builtin, GROUND_GREY)))
    g.finish()


def flip_splash():
    g = Group("Ball Splash", "FLIP", "A heavy ball drops into a pool and throws up a splash")
    tp = tank_params(g, (3.0, 3.0, 1.2), 0.05)
    depth = g.param("Water Depth", 'NodeSocketFloat', 0.4, 0.01, 1.0, "Fraction of the tank height", panel="Scene")
    radius = g.param("Ball Radius", 'NodeSocketFloat', 0.35, 0.01, 10.0, panel="Ball")
    height = g.param("Drop Height", 'NodeSocketFloat', 2.5, 0.0, 100.0, panel="Ball")
    speed = g.param("Ball Speed", 'NodeSocketFloat', 6.0, 0.0, 100.0, panel="Ball")
    fs = flip_settings(g)
    dmin, dmax = tank_domain(g, tp['size'])
    start = water_block(g, tp, g.combine(1.0, 1.0, depth), (0, 0, 0))
    z = g.math('MAXIMUM', g.math('MULTIPLY_ADD', g.seconds(), g.math('MULTIPLY', speed, -1.0), height),
               g.math('ADD', radius, 0.02))
    ball = g.transform(g.node('GeometryNodeMeshUVSphere', {'Radius': radius}).outputs['Mesh'], translation=g.combine(0, 0, z))
    obstacle = g.collider(ball)
    points = flip_solve(g, start, tp, fs, dmin, dmax, obstacle)
    g.output(g.join(fluid_output(g, points, tp['sep'], WATER), with_material(g, smooth(g, ball), METAL)))
    g.finish()


# --------------------------------------------------------------------------------------------
# MPM.

def mpm_settings(g, sep=0.04, dmin=(-2, -2, 0), dmax=(2, 2, 3)):
    return dict(sep=g.param("Particle Separation", 'NodeSocketFloat', sep, 0.002, 1.0, panel="Solver",
                            description="Smaller is more detailed and slower"),
                dmin=g.param("Domain Min", 'NodeSocketVector', dmin, panel="Solver", subtype='TRANSLATION'),
                dmax=g.param("Domain Max", 'NodeSocketVector', dmax, panel="Solver", subtype='TRANSLATION'),
                friction=g.param("Collider Friction", 'NodeSocketFloat', 0.5, 0.0, 10.0, panel="Solver"),
                maxsub=g.param("Max Substeps", 'NodeSocketInt', 200, 1, 5000, panel="Solver"))


def mpm_source(g, mesh, mat, ms, velocity=(0, 0, 0)):
    s = g.node('GeometryNodeMPMSource')
    g.link(mesh, s.inputs['Geometry']); g.link(ms['sep'], s.inputs['Particle Separation'])
    g.put(s.inputs['Material'], mat); g.put(s.inputs['Velocity'], velocity)
    return s.outputs[0]


def material_param(g, name, default, panel="Material"):
    """A material menu exposed in the modifier, linked to the given MPM Source later."""
    item = g.param(name, 'NodeSocketMenu', panel=panel)
    return item, default


def mpm_link_material(g, source_socket, menu, default):
    g.link(menu, source_socket.node.inputs['Material'])
    for item in g.tree.interface.items_tree:
        if item.item_type == 'SOCKET' and item.name == menu.name:
            try:
                item.default_value = default
            except Exception:
                pass


def mpm_solve(g, sources, ms, collider, debris=None):
    si, so = g.zone(g.join(*sources), states=["Collider"] + (["Debris"] if debris else []))
    prev = g.previous(si, so, "Collider", collider)
    solver = g.node('GeometryNodeMPMSolver')
    g.link(si.outputs['Geometry'], solver.inputs['Points']); g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.link(ms['sep'], solver.inputs['Particle Separation'])
    g.link(ms['dmin'], solver.inputs['Domain Min']); g.link(ms['dmax'], solver.inputs['Domain Max'])
    g.link(ms['friction'], solver.inputs['Collider Friction']); g.link(ms['maxsub'], solver.inputs['Max Substeps'])
    g.link(collider, solver.inputs['Collision Geometry']); g.link(prev, solver.inputs['Previous Collision Geometry'])
    g.link(solver.outputs['Points'], so.inputs['Geometry'])
    if debris:
        new = debris_source(g, solver.outputs['Points'], debris['threshold'], debris['probability'], 1.0,
                            debris['spread'], debris['size'])
        new = g.switch(debris['enabled'], g.node('GeometryNodePoints', {'Count': 0}).outputs[0], new)
        # Dust that hits the collider sticks to it, with Attach to Surface.
        before = g.node('GeometryNodeStoreNamedAttribute', {'Name': "previous"}, data_type='FLOAT_VECTOR')
        g.link(g.join(si.outputs['Debris'], new), before.inputs['Geometry'])
        g.link(g.position(), before.inputs['Value'])
        flying = pop_integrate(g, before.outputs[0], si.outputs['Delta Time'], (0, 0, -9.81))
        attach = g.node('GeometryNodeStick', {'Stick Distance': 0.0})
        g.link(flying, attach.inputs['Points']); g.link(collider, attach.inputs['Surface'])
        g.link(g.named("previous", 'FLOAT_VECTOR'), attach.inputs['Previous Position'])
        g.link(delete_below(g, attach.outputs[0], 0.0), so.inputs['Debris'])
        return so.outputs['Geometry'], so.outputs['Debris']
    return so.outputs['Geometry']


def debris_source(g, points, threshold, probability, speed_scale, spread, size, seed=None):
    """New debris points where the MPM material yields fast: copies of a random part of those
    points, with their velocity scaled and scattered."""
    rate = g.named("mpm_strain_rate")
    frame_seed = g.node('FunctionNodeFloatToInt')
    g.link(g.frame(), frame_seed.inputs[0])
    seed_int = g.node('FunctionNodeFloatToInt')
    g.link(g.math('ADD', frame_seed.outputs[0], seed if seed is not None else 0), seed_int.inputs[0])
    chance = g.node('FunctionNodeRandomValue', {}, data_type='BOOLEAN')
    g.link(probability, chance.inputs['Probability'])
    g.link(seed_int.outputs[0], chance.inputs['Seed'])
    keep = g.node('FunctionNodeBooleanMath', {}, operation='AND')
    g.link(g.compare('GREATER_THAN', rate, threshold), keep.inputs[0])
    g.link(next(o for o in chance.outputs if o.enabled), keep.inputs[1])
    drop = g.node('FunctionNodeBooleanMath', {}, operation='NOT')
    g.link(keep.outputs[0], drop.inputs[0])
    pick = g.node('GeometryNodeDeleteGeometry')
    g.link(points, pick.inputs['Geometry'])
    g.link(drop.outputs[0], pick.inputs['Selection'])
    jitter = g.node('FunctionNodeRandomValue', {'Min': (-1, -1, -1), 'Max': (1, 1, 1)}, data_type='FLOAT_VECTOR')
    g.link(seed_int.outputs[0], jitter.inputs['Seed'])
    vel = g.vmath('ADD', g.vmath('SCALE', g.named("velocity", 'FLOAT_VECTOR'), scale=speed_scale),
                  g.vmath('SCALE', jitter.outputs['Value'], scale=spread))
    stored = with_velocity(g, pick.outputs[0], vel)
    radius = g.node('GeometryNodeSetPointRadius')
    g.link(stored, radius.inputs['Points'])
    g.put(radius.inputs['Radius'], size)
    return radius.outputs[0]


def mpm_debris_tool():
    g = Group("MPM Debris Source", "MPM Tools",
              "Emit debris points where MPM material cracks or yields fast. Use it in the simulation "
              "zone after the MPM Solver and move the debris with POP forces")
    threshold = g.param("Strain Rate Threshold", 'NodeSocketFloat', 0.5, 0.0, 1000.0,
                        "How fast a point has to crack or yield to emit", panel="Emission")
    probability = g.param("Probability", 'NodeSocketFloat', 0.2, 0.0, 1.0, panel="Emission")
    seed = g.param("Seed", 'NodeSocketInt', 0, panel="Emission")
    speed = g.param("Speed Scale", 'NodeSocketFloat', 1.0, 0.0, 10.0, panel="Motion")
    spread = g.param("Spread", 'NodeSocketFloat', 0.5, 0.0, 100.0, "Random speed added", panel="Motion")
    size = g.param("Debris Radius", 'NodeSocketFloat', 0.008, 0.0001, 1.0, panel="Motion")
    g.output(debris_source(g, g.own_geometry, threshold, probability, speed, spread, size, seed))
    g.finish()


def mpm_surface_tool():
    g = Group("MPM Surface", "MPM Tools",
              "A mesh around MPM points, with their velocity, damage and packing on its vertices for "
              "shading and motion blur")
    sep = g.param("Particle Separation", 'NodeSocketFloat', 0.04, 0.001, 1.0, panel="Surface")
    smoothing = g.param("Smoothing", 'NodeSocketInt', 2, 0, 20, panel="Surface")
    voxel = g.param("Voxel Scale", 'NodeSocketFloat', 0.5, 0.1, 4.0, "Voxel size relative to the separation",
                    panel="Surface")
    mesh = g.node('GeometryNodeParticleFluidSurface')
    g.link(g.own_geometry, mesh.inputs['Points'])
    g.link(sep, mesh.inputs['Particle Separation'])
    g.link(smoothing, mesh.inputs['Smoothing'])
    g.link(voxel, mesh.inputs['Voxel Scale'])
    nearest = g.node('GeometryNodeSampleNearest', {}, domain='POINT')
    g.link(g.own_geometry, nearest.inputs['Geometry'])
    result = mesh.outputs[0]
    for name, kind in (("velocity", 'FLOAT_VECTOR'), ("mpm_plastic_strain", 'FLOAT'), ("mpm_Jp", 'FLOAT'),
                       ("mpm_strain_rate", 'FLOAT')):
        sample = g.node('GeometryNodeSampleIndex', {}, data_type=kind, domain='POINT')
        g.link(g.own_geometry, sample.inputs['Geometry'])
        g.link(g.named(name, kind), sample.inputs['Value'])
        g.link(nearest.outputs[0], sample.inputs['Index'])
        store = g.node('GeometryNodeStoreNamedAttribute', {'Name': name}, data_type=kind)
        g.link(result, store.inputs['Geometry'])
        g.link(sample.outputs[0], store.inputs['Value'])
        result = store.outputs[0]
    g.output(smooth(g, result))
    g.finish()


def mpm_snowball():
    g = Group("Snowball Smash", "MPM", "A snowball is thrown at a wall, breaks into chunks and packs where it hits")
    radius = g.param("Ball Radius", 'NodeSocketFloat', 0.35, 0.01, 10.0, panel="Scene")
    velocity = g.param("Throw Velocity", 'NodeSocketVector', (8.0, 0, 2.0), panel="Scene", subtype='VELOCITY')
    menu, default = material_param(g, "Material", 'Snow')
    ms = mpm_settings(g, 0.03, (-2, -1.2, 0), (2, 1.2, 2.5))
    ball = g.own_or(uv_sphere(g, radius, (-1.2, 0, 1.0)))
    src = mpm_source(g, ball, 'Snow', ms, velocity)
    mpm_link_material(g, src, menu, default)
    wall = cube(g, (0.3, 2.0, 2.0), (1.3, 0, 1.0))
    collider = g.collider(wall)
    debris = dict(enabled=g.param("Debris", 'NodeSocketBool', True, "Snow dust flying off where it breaks",
                                  panel="Debris"),
                  threshold=g.param("Strain Rate Threshold", 'NodeSocketFloat', 0.5, 0.0, 1000.0, panel="Debris"),
                  probability=g.param("Probability", 'NodeSocketFloat', 0.3, 0.0, 1.0, panel="Debris"),
                  spread=g.param("Spread", 'NodeSocketFloat', 1.0, 0.0, 100.0, panel="Debris"),
                  size=g.param("Debris Radius", 'NodeSocketFloat', 0.006, 0.0001, 1.0, panel="Debris"))
    points, dust = mpm_solve(g, [src], ms, collider, debris)
    g.output(g.join(fluid_output(g, points, ms['sep'], SNOW), with_material(g, dust, SNOW),
                    with_material(g, g.builtin, GROUND_GREY)))
    g.finish()


def mpm_column():
    g = Group("Column Collapse", "MPM", "A column of sand collapses into a pile. Pick soil, snow or mud to compare")
    radius = g.param("Radius", 'NodeSocketFloat', 0.35, 0.01, 10.0, panel="Scene")
    height = g.param("Height", 'NodeSocketFloat', 1.2, 0.01, 20.0, panel="Scene")
    menu, default = material_param(g, "Material", 'Sand')
    ms = mpm_settings(g, 0.03, (-2, -2, 0), (2, 2, 1.6))
    cyl = g.node('GeometryNodeMeshCylinder', {'Vertices': 48, 'Radius': radius, 'Depth': height})
    column = g.own_or(g.transform(cyl.outputs['Mesh'], translation=g.combine(0, 0, g.math('MULTIPLY', height, 0.5))))
    src = mpm_source(g, column, 'Sand', ms)
    mpm_link_material(g, src, menu, default)
    points = mpm_solve(g, [src], ms, g.collider())
    g.output(fluid_output(g, points, ms['sep'], SAND))
    g.finish()


def mpm_slope(name, description, material_name, angle, mat):
    g = Group(name, "MPM", description)
    slope_angle = g.param("Slope Angle", 'NodeSocketFloat', angle, 0.0, 80.0, "Degrees", panel="Scene")
    length = g.param("Slope Length", 'NodeSocketFloat', 5.0, 0.5, 100.0, panel="Scene")
    slab = g.param("Slab Size", 'NodeSocketVector', (1.2, 1.4, 0.35), panel="Scene", subtype='XYZ')
    menu, default = material_param(g, "Material", material_name)
    ms = mpm_settings(g, 0.04, (-3.5, -1.2, 0), (3.5, 1.2, 3.5))
    rot = g.combine(0, g.math('MULTIPLY', g.math('RADIANS', slope_angle), -1.0), 0)
    # The slope rises to the left; its middle is at 1.2 m height.
    pivot = g.combine(0, 0, 1.2)
    board = g.node('GeometryNodeMeshCube', {})
    g.link(g.combine(length, 2.4, 0.2), board.inputs['Size'])
    slope = g.transform(g.transform(board.outputs['Mesh'], rotation=rot), translation=pivot)
    sz = g.separate(slab)[2]
    local = g.combine(g.math('MULTIPLY', length, -0.3), 0, g.math('ADD', g.math('MULTIPLY', sz, 0.5), 0.12))
    block = g.transform(g.node('GeometryNodeMeshCube', {'Size': slab}).outputs['Mesh'], translation=local)
    block = g.transform(g.transform(block, rotation=rot), translation=pivot)
    src = mpm_source(g, g.own_or(block), material_name, ms)
    mpm_link_material(g, src, menu, default)
    collider = g.collider(slope)
    points = mpm_solve(g, [src], ms, collider)
    g.output(g.join(fluid_output(g, points, ms['sep'], mat), with_material(g, g.builtin, GROUND_GREY)))
    g.finish()


def mpm_cannonball():
    g = Group("Cannonball Impact", "MPM", "A metal ball smashes through a concrete wall that cracks and crumbles")
    wall_size = g.param("Wall Size", 'NodeSocketVector', (0.3, 1.6, 1.4), panel="Scene", subtype='XYZ')
    radius = g.param("Ball Radius", 'NodeSocketFloat', 0.2, 0.01, 10.0, panel="Scene")
    speed = g.param("Ball Speed", 'NodeSocketFloat', 12.0, 0.0, 200.0, panel="Scene")
    wall_menu, wall_default = material_param(g, "Wall Material", 'Concrete')
    ball_menu, ball_default = material_param(g, "Ball Material", 'Metal')
    ms = mpm_settings(g, 0.035, (-1.5, -1.2, 0), (1.5, 1.2, 2.0))
    half = g.math('MULTIPLY', g.separate(wall_size)[2], 0.5)
    wall = g.transform(g.node('GeometryNodeMeshCube', {'Size': wall_size}).outputs['Mesh'], translation=g.combine(0, 0, half))
    wall_src = mpm_source(g, g.own_or(wall), 'Concrete', ms)
    mpm_link_material(g, wall_src, wall_menu, wall_default)
    ball_src = mpm_source(g, uv_sphere(g, radius, (-0.8, 0, 0.6)), 'Metal', ms, g.combine(speed, 0, 0))
    mpm_link_material(g, ball_src, ball_menu, ball_default)
    points = mpm_solve(g, [wall_src, ball_src], ms, g.collider())
    g.output(fluid_output(g, points, ms['sep'], CONCRETE))
    g.finish()


def mpm_mixed():
    g = Group("Mixed Materials", "MPM", "Jelly, metal, snow and water fall together and interact in one solve")
    ms = mpm_settings(g, 0.03, (-1.5, -0.8, 0), (1.5, 0.8, 2.0))
    sources = [mpm_source(g, cube(g, (0.6, 0.6, 0.6), (0, 0, 0.4)), 'Jelly', ms),
               mpm_source(g, cube(g, (0.3, 0.3, 0.3), (0, 0, 1.4)), 'Metal', ms),
               mpm_source(g, uv_sphere(g, 0.3, (1.0, 0, 0.8)), 'Snow', ms, (-2.5, 0, 0)),
               mpm_source(g, cube(g, (0.5, 1.4, 0.8), (-1.1, 0, 0.45)), 'Water', ms)]
    g.output(mpm_solve(g, sources, ms, g.collider()))
    g.finish()


# --------------------------------------------------------------------------------------------
# Pyro.

def pyro_material(name, glow):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); out.location = (400, 0)
    vol = nt.nodes.new('ShaderNodeVolumePrincipled'); vol.location = (100, 0)
    vol.inputs['Density'].default_value = 2.0
    vol.inputs['Density Attribute'].default_value = "density"
    vol.inputs['Temperature Attribute'].default_value = "temperature"
    vol.inputs['Blackbody Intensity'].default_value = 1.0 if glow else 0.0
    vol.inputs['Temperature'].default_value = 2500.0
    if glow:
        flame = nt.nodes.new('ShaderNodeAttribute'); flame.location = (-400, -300)
        flame.attribute_name = "flame"
        strength = nt.nodes.new('ShaderNodeMath'); strength.location = (-150, -300)
        strength.operation = 'MULTIPLY'; strength.inputs[1].default_value = 15.0
        nt.links.new(flame.outputs['Fac'], strength.inputs[0])
        nt.links.new(strength.outputs[0], vol.inputs['Emission Strength'])
        vol.inputs['Emission Color'].default_value = (1.0, 0.35, 0.05, 1.0)
    nt.links.new(vol.outputs[0], out.inputs['Volume'])
    return mat


def pyro_demo(name, description, initialize, combustion, glow, defaults, emitter_fn=None, burst=False,
              surface=False):
    g = Group(name, "Pyro", description)
    voxel = g.param("Voxel Size", 'NodeSocketFloat', defaults.get('voxel', 0.05), 0.002, 1.0, "Smaller is more detailed and slower",
                    panel="Container")
    dmin = g.param("Domain Min", 'NodeSocketVector', (-2, -2, 0), panel="Container", subtype='TRANSLATION')
    dmax = g.param("Domain Max", 'NodeSocketVector', (2, 2, 5), panel="Container", subtype='TRANSLATION')
    radius = g.param("Emitter Radius", 'NodeSocketFloat', defaults.get('radius', 0.3), 0.01, 100.0, panel="Source")
    temp = g.param("Temperature", 'NodeSocketFloat', defaults.get('temperature', 1.0), 0.0, 100.0, panel="Source")
    density = g.param("Smoke Density", 'NodeSocketFloat', defaults.get('density', 1.0), 0.0, 100.0, panel="Source")
    controls = {}
    for key, label, panel, lo, hi in (("Buoyancy Lift", "Buoyancy Lift", "Shape", 0.0, 100.0),
                                      ("Dissipation", "Dissipation", "Shape", 0.0, 1.0),
                                      ("Cooling Rate", "Cooling Rate", "Shape", 0.0, 10.0),
                                      ("Disturbance", "Disturbance", "Shape", 0.0, 100.0),
                                      ("Turbulence", "Turbulence", "Shape", 0.0, 100.0),
                                      ("Shredding", "Shredding", "Shape", 0.0, 100.0)):
        controls[key] = g.param(label, 'NodeSocketFloat', defaults.get(key, None), lo, hi, panel=panel)
    if combustion:
        for key, lo, hi in (("Burn Rate", 0.0, 10.0), ("Flame Lifespan", 0.0, 10.0),
                            ("Gas Release", 0.0, 1000.0), ("Temperature Output", 0.0, 100.0)):
            controls[key] = g.param(key, 'NodeSocketFloat', defaults.get(key, None), lo, hi, panel="Combustion")
    substeps = g.param("Max Substeps", 'NodeSocketInt', 4, 1, 100, panel="Solver")
    emitter = emitter_fn(g, radius) if emitter_fn else uv_sphere(g, radius, g.combine(0, 0, g.math('ADD', radius, 0.05)), 24, 12)
    emitter = g.own_or(emitter, "Emit From Object", "Source")
    src = g.node('GeometryNodePyroSource', {'Initialize': initialize})
    if surface:
        src.inputs['Mode'].default_value = 'Surface Scatter'
    g.link(emitter, src.inputs['Geometry']); g.link(voxel, src.inputs['Particle Separation'])
    g.link(temp, src.inputs['Temperature']); g.link(density, src.inputs['Density'])
    source = src.outputs[0]
    if burst:
        frames = g.param("Burst Frames", 'NodeSocketInt', 4, 1, 1000, "Frames the source emits", panel="Source")
        source = g.switch(g.compare('LESS_EQUAL', g.frame(), frames), g.node('GeometryNodePoints', {'Count': 0}).outputs[0], source)
    si, so = g.zone()
    solver = g.node('GeometryNodePyroSolver', {'Enable Combustion': combustion, 'Ground Plane': True})
    g.link(si.outputs['Geometry'], solver.inputs['Volume']); g.link(si.outputs['Delta Time'], solver.inputs['Delta Time'])
    g.link(source, solver.inputs['Source']); g.link(voxel, solver.inputs['Voxel Size'])
    g.link(dmin, solver.inputs['Domain Min']); g.link(dmax, solver.inputs['Domain Max'])
    g.link(substeps, solver.inputs['Max Substeps'])
    for key, sock in controls.items():
        g.link(sock, solver.inputs[key])
    collider = g.collider()
    g.link(collider, solver.inputs['Collision Geometry'])
    g.link(solver.outputs[0], so.inputs['Geometry'])
    mat = g.node('GeometryNodeSetMaterial')
    mat.inputs['Material'].default_value = pyro_material(name + " Material", glow)
    g.link(so.outputs['Geometry'], mat.inputs['Geometry'])
    g.output(mat.outputs[0])
    # Defaults the solver node does not have as group defaults: copy them from the node.
    for item in g.tree.interface.items_tree:
        if item.item_type == 'SOCKET' and item.in_out == 'INPUT' and item.name in controls and item.name not in defaults:
            item.default_value = solver.inputs[item.name].default_value
    g.finish()


def logs(g, radius):
    """A small pile of logs for the campfire."""
    cyl = g.node('GeometryNodeMeshCylinder', {'Vertices': 12, 'Depth': g.math('MULTIPLY', radius, 3.0)})
    g.link(g.math('MULTIPLY', radius, 0.25), cyl.inputs['Radius'])
    pts = g.node('GeometryNodeMeshCircle', {'Vertices': 5})
    g.link(radius, pts.inputs['Radius'])
    inst = g.node('GeometryNodeInstanceOnPoints')
    g.link(pts.outputs[0], inst.inputs['Points']); g.link(cyl.outputs['Mesh'], inst.inputs['Instance'])
    rot = g.node('FunctionNodeAlignRotationToVector', {}, axis='Z')
    g.link(g.vmath('ADD', g.vmath('SCALE', g.position(), scale=-1.0), (0, 0, 0.8)), rot.inputs['Vector'])
    g.link(rot.outputs[0], inst.inputs['Rotation'])
    real = g.node('GeometryNodeRealizeInstances')
    g.link(inst.outputs[0], real.inputs['Geometry'])
    return g.transform(real.outputs[0], translation=g.combine(0, 0, g.math('MULTIPLY', radius, 0.5)))


# --------------------------------------------------------------------------------------------
# PBD.

def ground_clamp(g, geometry, radius, friction):
    """Points below their radius are put on the ground, and friction removes part of how far they
    slid along it this step."""
    position = g.position()
    sx = g.separate(position)
    below = g.compare('LESS_THAN', sx[2], radius)
    slide = g.node('ShaderNodeMix', {}, data_type='VECTOR')
    g.link(g.math('SUBTRACT', 1.0, friction), slide.inputs['Factor'])
    g.link(g.named("previous", 'FLOAT_VECTOR'), slide.inputs['A']); g.link(position, slide.inputs['B'])
    slid = g.separate(slide.outputs['Result'])
    ground = g.node('GeometryNodeSetPosition')
    g.link(geometry, ground.inputs['Geometry']); g.link(below, ground.inputs['Selection'])
    g.link(g.combine(slid[0], slid[1], radius), ground.inputs['Position'])
    return ground.outputs[0]


def pbd_params(g, substeps=8, friction=0.5):
    return dict(substeps=g.param("Substeps", 'NodeSocketInt', substeps, 1, 100, panel="Solver"),
                friction=g.param("Friction", 'NodeSocketFloat', friction, 0.0, 1.0, panel="Solver"),
                gravity=gravity_param(g, "Solver"))


def pbd_substeps(g, si, geometry, radius, pp, **kwargs):
    """The step below in a Repeat zone with a fraction of the time step, so falling points move less
    than their radius per step and cannot pass through each other."""
    ri = g.node('GeometryNodeRepeatInput')
    ro = g.node('GeometryNodeRepeatOutput')
    ri.pair_with_output(ro)
    g.link(pp['substeps'], ri.inputs['Iterations'])
    g.link(geometry, ri.inputs['Geometry'])
    dt = g.math('DIVIDE', si.outputs['Delta Time'], pp['substeps'])
    g.link(pbd_step(g, dt, ri.outputs['Geometry'], radius, pp, **kwargs), ro.inputs['Geometry'])
    return ro.outputs['Geometry']


def pbd_step(g, dt, geometry, radius, pp, pin=None, constraint=None):
    """Gravity, move, constraints, ground, collisions, then velocity from the change of position."""
    start = g.node('GeometryNodeStoreNamedAttribute', {'Name': "previous"}, data_type='FLOAT_VECTOR')
    g.link(geometry, start.inputs['Geometry']); g.link(g.position(), start.inputs['Value'])
    moved = pop_integrate(g, start.outputs[0], dt, pp['gravity'])
    if pin is not None:
        free = g.node('FunctionNodeBooleanMath', {}, operation='NOT')
        g.link(pin, free.inputs[0]); g.link(free.outputs[0], moved.node.inputs['Selection'])
    geometry = moved
    if constraint is not None:
        c = g.node('GeometryNodeDistanceConstraint', {'Iterations': 20})
        g.link(geometry, c.inputs['Mesh'])
        for key, value in constraint.items():
            g.put(c.inputs[key], value)
        if pin is not None:
            g.link(pin, c.inputs['Pin'])
        geometry = c.outputs[0]
    geometry = ground_clamp(g, geometry, radius, pp['friction'])
    collide = g.node('GeometryNodePointSelfCollision', {'Iterations': 10})
    g.link(geometry, collide.inputs['Geometry']); g.link(radius, collide.inputs['Radius'])
    g.link(pp['friction'], collide.inputs['Friction'])
    g.link(g.named("previous", 'FLOAT_VECTOR'), collide.inputs['Previous Position'])
    if pin is not None:
        g.link(pin, collide.inputs['Pin'])
    ground = ground_clamp(g, collide.outputs[0], radius, pp['friction'])
    vel = g.vmath('SCALE', g.vmath('SUBTRACT', g.position(), g.named("previous", 'FLOAT_VECTOR')),
                  scale=g.math('DIVIDE', 1.0, dt))
    store = g.node('GeometryNodeStoreNamedAttribute', {'Name': "velocity"}, data_type='FLOAT_VECTOR')
    g.link(ground, store.inputs['Geometry']); g.link(vel, store.inputs['Value'])
    return store.outputs[0]


def pin_attribute(g, geometry, selection):
    s = g.node('GeometryNodeStoreNamedAttribute', {'Name': "pin"}, data_type='BOOLEAN')
    g.link(geometry, s.inputs['Geometry']); g.link(selection, s.inputs['Value'])
    return s.outputs[0]


def pbd_hanging_cloth():
    g = Group("Tearing Cloth", "PBD", "A curtain of points held at the top swings and tears where it stretches")
    size = g.param("Size", 'NodeSocketFloat', 2.0, 0.1, 100.0, panel="Scene")
    res = g.param("Resolution", 'NodeSocketInt', 31, 3, 200, "Points along each side", panel="Scene")
    height = g.param("Top Height", 'NodeSocketFloat', 2.6, 0.0, 100.0, panel="Scene")
    stretch = g.param("Stretch Stiffness", 'NodeSocketFloat', 1.0, 0.0, 1.0, panel="Cloth")
    tear = g.param("Tear Threshold", 'NodeSocketFloat', 1.3, 0.0, 100.0,
                   "Links break when stretched this much, 0 never tears", panel="Cloth")
    wind = g.param("Wind", 'NodeSocketVector', (0, 4.0, 0), panel="Cloth", subtype='VELOCITY')
    pp = pbd_params(g)
    grid = g.node('GeometryNodeMeshGrid', {'Size X': size, 'Size Y': size, 'Vertices X': res, 'Vertices Y': res})
    up = g.transform(grid.outputs['Mesh'], rotation=(math.pi / 2, 0, 0))
    sheet = g.transform(up, translation=g.combine(0, 0, g.math('SUBTRACT', height, g.math('MULTIPLY', size, 0.5))))
    pts = g.node('GeometryNodeMeshToPoints')
    g.link(sheet, pts.inputs['Mesh'])
    spacing = g.math('DIVIDE', size, g.math('SUBTRACT', res, 1.0))
    connect = g.node('GeometryNodeConnectPoints', {'Max Connections': 8})
    g.link(pts.outputs[0], connect.inputs['Geometry'])
    g.link(g.math('MULTIPLY', spacing, 1.5), connect.inputs['Search Radius'])
    top = g.compare('GREATER_THAN', g.separate(g.position())[2], g.math('SUBTRACT', height, g.math('MULTIPLY', spacing, 0.5)))
    si, so = g.zone(pin_attribute(g, connect.outputs[0], top))
    w = g.node('GeometryNodePOPWind', {'Air Resistance': 0.3})
    g.link(si.outputs['Geometry'], w.inputs['Geometry']); g.link(si.outputs['Delta Time'], w.inputs['Delta Time'])
    g.link(wind, w.inputs['Wind Velocity'])
    radius = g.math('MULTIPLY', spacing, 0.3)
    result = pbd_substeps(g, si, w.outputs[0], radius, pp, pin=g.named("pin", 'BOOLEAN'),
                          constraint={'Stretch Stiffness': stretch, 'Break Threshold': tear})
    g.link(result, so.inputs['Geometry'])
    g.output(with_material(g, so.outputs['Geometry'], CLOTH))
    g.finish()


def pbd_bead_pile():
    g = Group("Bead Pile", "PBD", "A block of beads pours onto the ground and piles up")
    block = g.param("Block Size", 'NodeSocketVector', (0.8, 0.8, 1.2), panel="Scene", subtype='XYZ')
    height = g.param("Drop Height", 'NodeSocketFloat', 0.5, 0.0, 100.0, panel="Scene")
    radius = g.param("Radius", 'NodeSocketFloat', 0.03, 0.002, 0.5, panel="Beads")
    pp = pbd_params(g, 8, 0.8)
    center = g.math('ADD', height, g.math('MULTIPLY', g.separate(block)[2], 0.5))
    shape = g.own_or(g.transform(g.node('GeometryNodeMeshCube', {'Size': block}).outputs['Mesh'],
                                 translation=g.combine(0, 0, center)))
    fill = g.node('GeometryNodeFLIPSource', {'Jitter': 0.0})
    g.link(shape, fill.inputs['Mesh']); g.link(g.math('MULTIPLY', radius, 2.1), fill.inputs['Particle Separation'])
    si, so = g.zone(fill.outputs[0])
    result = pbd_substeps(g, si, si.outputs['Geometry'], radius, pp)
    g.link(result, so.inputs['Geometry'])
    g.output(points_out(g, so.outputs['Geometry'], radius, METAL))
    g.finish()


def pbd_rope_bridge():
    g = Group("Rope Bridge", "PBD", "A slack rope bridge between two posts sags and swings, and beads drop onto it")
    length = g.param("Length", 'NodeSocketFloat', 4.0, 0.1, 100.0, panel="Scene")
    height = g.param("Height", 'NodeSocketFloat', 2.0, 0.0, 100.0, panel="Scene")
    count = g.param("Points", 'NodeSocketInt', 60, 3, 2000, panel="Rope")
    slack = g.param("Slack", 'NodeSocketFloat', 1.15, 0.5, 3.0, "Rest length relative to the start, above 1 sags",
                    panel="Rope")
    beads = g.param("Drop Beads", 'NodeSocketBool', True, panel="Scene")
    pp = pbd_params(g, 10, 0.5)
    line = g.node('GeometryNodeMeshLine')
    g.link(count, line.inputs['Count'])
    g.link(g.combine(g.math('MULTIPLY', length, -0.5), 0, height), line.inputs['Start Location'])
    step = g.math('DIVIDE', length, g.math('SUBTRACT', count, 1.0))
    g.link(g.combine(step, 0, 0), line.inputs['Offset'])
    pts = g.node('GeometryNodeMeshToPoints')
    g.link(line.outputs[0], pts.inputs['Mesh'])
    connect = g.node('GeometryNodeConnectPoints', {'Max Connections': 2})
    g.link(pts.outputs[0], connect.inputs['Geometry']); g.link(g.math('MULTIPLY', step, 1.1), connect.inputs['Search Radius'])
    ends = g.compare('GREATER_THAN', g.math('ABSOLUTE', g.separate(g.position())[0]),
                     g.math('SUBTRACT', g.math('MULTIPLY', length, 0.5), g.math('MULTIPLY', step, 0.5)))
    rope = pin_attribute(g, connect.outputs[0], ends)
    ball = g.node('GeometryNodeMeshIcoSphere', {'Radius': 0.25, 'Subdivisions': 2})
    drop = g.transform(ball.outputs['Mesh'], translation=g.combine(0.3, 0, g.math('ADD', height, 1.2)))
    bead_fill = g.node('GeometryNodeFLIPSource', {'Jitter': 0.0, 'Particle Separation': 0.07})
    g.link(drop, bead_fill.inputs['Mesh'])
    bead_mesh = g.node('GeometryNodePointsToVertices')
    g.link(bead_fill.outputs[0], bead_mesh.inputs['Points'])
    start = g.join(rope, g.switch(beads, g.node('GeometryNodePoints', {'Count': 0}).outputs[0],
                                  pin_attribute(g, bead_mesh.outputs[0], False)))
    si, so = g.zone(start)
    radius = 0.034
    result = pbd_substeps(g, si, si.outputs['Geometry'], radius, pp, pin=g.named("pin", 'BOOLEAN'),
                          constraint={'Rest Length Scale': slack})
    g.link(result, so.inputs['Geometry'])
    posts = g.node('GeometryNodeMeshCylinder', {'Radius': 0.06, 'Vertices': 12})
    g.link(height, posts.inputs['Depth'])
    two = g.node('GeometryNodeMeshLine', {'Count': 2})
    g.link(g.combine(g.math('MULTIPLY', length, -0.5), 0, g.math('MULTIPLY', height, 0.5)), two.inputs['Start Location'])
    g.link(g.combine(length, 0, 0), two.inputs['Offset'])
    inst = g.node('GeometryNodeInstanceOnPoints')
    g.link(two.outputs[0], inst.inputs['Points']); g.link(posts.outputs['Mesh'], inst.inputs['Instance'])
    show = g.node('GeometryNodeMeshToPoints', {'Radius': radius})
    g.link(so.outputs['Geometry'], show.inputs['Mesh'])
    g.output(g.join(so.outputs['Geometry'], with_material(g, show.outputs[0], SAND),
                    with_material(g, inst.outputs[0], METAL)))
    g.finish()


def build_all():
    make_materials()
    vellum_cloth_drape()
    vellum_flag()
    vellum_sand_castle()
    vellum_balloon()
    vellum_soft_body()
    pop_fountain()
    pop_swarm()
    pop_snowfall()
    pop_sparks()
    rbd_fracture_drop()
    rbd_smash("Wall Smash", "A wrecking ball smashes through a glued brick-like wall",
              (3.0, 0.4, 2.0), 25.0, 40.0, 0.45, 4.0, 1.0)
    rbd_smash("Tower Demolition", "A wrecking ball knocks a tall glued tower down",
              (1.4, 1.4, 5.0), 6.0, 80.0, 0.6, 6.0, 1.2)
    rbd_dominoes()
    flip_dam_break()
    flip_pour()
    flip_wave_tank()
    flip_splash()
    mpm_snowball()
    mpm_column()
    mpm_slope("Avalanche", "A slab of snow breaks loose and slides down a steep slope", 'Snow', 35.0, SNOW)
    mpm_slope("Mudslide", "Mud flows slowly down a slope and spreads at the bottom", 'Mud', 30.0, SAND)
    mpm_cannonball()
    mpm_mixed()
    mpm_surface_tool()
    mpm_debris_tool()
    pyro_demo("Campfire", "Fuel burns above a pile of logs into fire and rising smoke", 'Source Fuel', True, True,
              {'radius': 0.3, 'Disturbance': 0.5, 'Turbulence': 0.3}, emitter_fn=logs, surface=True)
    pyro_demo("Smoke Plume", "A thick plume of smoke rises and spreads", 'Source Smoke', False, False,
              {'radius': 0.4, 'Turbulence': 0.2})
    pyro_demo("Explosion", "A short burst of fuel ignites into a fireball that rolls up into smoke",
              'Source Fuel', True, True,
              {'radius': 0.6, 'voxel': 0.08, 'temperature': 3.0, 'Gas Release': 40.0, 'Turbulence': 1.0,
               'Shredding': 1.0},
              burst=True)
    pyro_demo("Burning Object", "Fire on the surface of a shape. Turn on Emit From Object to set the object on fire",
              'Source Fire', True, True, {'radius': 0.5, 'Turbulence': 0.4},
              emitter_fn=lambda g, r: g.transform(
                  g.node('GeometryNodeMeshIcoSphere', {'Radius': r, 'Subdivisions': 3}).outputs['Mesh'],
                  translation=g.combine(0, 0, g.math('ADD', r, 0.05))),
              surface=True)
    pbd_hanging_cloth()
    pbd_bead_pile()
    pbd_rope_bridge()


if __name__ == "__main__":
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for g in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(g)
    build_all()
    total = sum(overlaps(t) for t in bpy.data.node_groups)
    print(f"FX PRESETS: {len(bpy.data.node_groups)} groups, overlapping node pairs {total}")
    if "--" in sys.argv:
        path = sys.argv[sys.argv.index("--") + 1]
        bpy.ops.wm.save_as_mainfile(filepath=path, compress=True)
        print("FX PRESETS saved", path)
