import bpy, bmesh, math, os
import numpy as np
from scipy import ndimage
from mathutils import Vector, Matrix, Quaternion

SAMPLES = int(os.environ.get("SAMPLES", "96"))
RES = int(os.environ.get("RES", "1200"))
OUT = os.environ.get("OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "market.png"))
CAM = os.environ.get("CAM", "hero")
SAVE_BLEND = os.environ.get("SAVE_BLEND", "0") == "1"
SAG = float(os.environ.get("SAG", "0.12"))
SIG = float(os.environ.get("SIG", "0.6"))
PCT = float(os.environ.get("PCT", "30"))
FILM_OPEN = int(os.environ.get("FILM_OPEN", "9"))
FILM_OFF = float(os.environ.get("FILM_OFF", "-0.0005"))

rng = np.random.default_rng(11)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
coll = scene.collection
MC = np.array([-0.006, 0.0])


def link(ob):
    coll.objects.link(ob)
    return ob


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


_ph = rng.uniform(0, 2 * np.pi, (6, 2))
_fr = rng.uniform(18, 70, (6, 2))


def noise2(x, y):
    v = 0
    for i in range(6):
        v = v + np.sin(x * _fr[i, 0] + _ph[i, 0]) * np.sin(y * _fr[i, 1] + _ph[i, 1])
    return v / 6


def plate_top(r):
    u = np.clip((r - 0.097) / 0.041, 0, 1)
    return 0.023 * (u * u * (3 - 2 * u)) ** 0.9


def core_h(x, y):
    return np.zeros_like(np.asarray(x, float))


def _core_h_unused(x, y):
    d = np.hypot(x - MC[0], y - MC[1])
    return 0.008 * np.clip(1 - (d / 0.078) ** 2, 0, 1) ** 0.9 * (1 + 0.25 * noise2(x, y))


class HF:
    def __init__(s, L=0.17, c=0.0004):
        s.L, s.c = L, c
        s.n = int(2 * L / c)
        a = (np.arange(s.n) + 0.5) * c - L
        X, Y = np.meshgrid(a, a, indexing="ij")
        s.h = plate_top(np.hypot(X, Y)) + core_h(X, Y)
        s.cache = {}
        s.s = s.h.copy()

    def _win(s, x, y, r):
        k = max(1, int(math.ceil(r / s.c)))
        i = min(max(int((x + s.L) / s.c), k), s.n - k - 1)
        j = min(max(int((y + s.L) / s.c), k), s.n - k - 1)
        if k not in s.cache:
            a = np.arange(-k, k + 1) * s.c
            s.cache[k] = a[:, None] ** 2 + a[None, :] ** 2
        return (slice(i - k, i + k + 1), slice(j - k, j + k + 1)), s.cache[k]

    def need(s, x, y, r):
        w, d2 = s._win(x, y, r)
        m = d2 <= r * r
        return float(np.percentile(s.h[w][m] + np.sqrt(r * r - d2[m]), PCT))

    def stamp(s, x, y, r, zc):
        w, d2 = s._win(x, y, r)
        m = d2 <= r * r
        sub = s.h[w]
        sub[m] = np.maximum(sub[m], zc + np.sqrt(r * r - d2[m]))

    def stamp_flat(s, x, y, r, ztop):
        w, d2 = s._win(x, y, r)
        m = d2 <= r * r
        sub = s.h[w]
        sub[m] = np.maximum(sub[m], ztop)

    def pct(s, x, y, r, p):
        w, d2 = s._win(x, y, r)
        return float(np.percentile(s.h[w][d2 <= r * r], p))

    def mean(s, x, y, r):
        w, d2 = s._win(x, y, r)
        return float(np.mean(s.h[w][d2 <= r * r]))

    def normal(s, x, y, rho):
        hx = s.mean(x + rho, y, rho * 0.6) - s.mean(x - rho, y, rho * 0.6)
        hy = s.mean(x, y + rho, rho * 0.6) - s.mean(x, y - rho, rho * 0.6)
        return Vector((-hx / (2 * rho), -hy / (2 * rho), 1)).normalized()


hf = HF()


def gsmooth(z, sigma):
    k = max(1, int(3 * sigma))
    x = np.arange(-k, k + 1)
    w = np.exp(-x * x / (2 * sigma * sigma))
    w /= w.sum()
    return np.convolve(np.pad(z, k, mode="edge"), w, "valid")


def walk(length, ds, start, heading, ksig, kdecay, R, rho_min=0.007):
    n = int(length / ds)
    pts = np.zeros((n, 2))
    p = np.array(start, float)
    phi, k = heading, 0.0
    turning, off = False, 0.0
    maxturn = ds / rho_min
    for i in range(n):
        pts[i] = p
        k = k * (1 - kdecay) + rng.normal(0, ksig)
        d = p - MC
        r = np.hypot(*d)
        if r > R and not turning:
            turning, off = True, rng.uniform(-0.8, 0.8)
        if turning:
            to_c = math.atan2(-d[1], -d[0]) + off
            diff = (to_c - phi + math.pi) % (2 * math.pi) - math.pi
            phi += float(np.clip(diff, -maxturn, maxturn))
            if abs(diff) < 0.4:
                turning = False
        phi += k * ds
        p = p + ds * np.array([math.cos(phi), math.sin(phi)])
    return pts


def deposit(pts, r, sigma, radii=None):
    rr = radii if radii is not None else np.full(len(pts), r)
    req = np.array([hf.need(x, y, rr[i]) for i, (x, y) in enumerate(pts)])
    z = req.copy()
    for _ in range(4):
        z = np.maximum(req, gsmooth(z, sigma))
    z = req + (z - req) * SAG
    z = np.maximum(gsmooth(z, max(1.0, sigma * 0.8)), rr)
    for i, (x, y) in enumerate(pts):
        hf.stamp(x, y, rr[i], z[i])
        w, d2 = hf._win(x, y, rr[i])
        m = d2 <= rr[i] ** 2
        sub = hf.s[w]
        sub[m] = np.maximum(sub[m], z[i] + np.sqrt(rr[i] ** 2 - d2[m]))
    return np.column_stack([pts, z])


def rand_start(R):
    a = rng.uniform(0, 2 * np.pi)
    r = R * math.sqrt(rng.uniform(0, 1))
    return MC + r * np.array([math.cos(a), math.sin(a)])


# ---------------------------------------------------------------- materials
def principled(name, **kw):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    for k, v in kw.items():
        b.inputs[k].default_value = v
    return m, nt, b


def N(nt, kind, **props):
    n = nt.nodes.new(kind)
    for k, v in props.items():
        setattr(n, k, v)
    return n


def rgba(c):
    return (c[0], c[1], c[2], 1.0)


def strand_material(name, col_a, col_b, stain, stain_amt, **kw):
    m, nt, b = principled(name, **kw)
    L = nt.links
    info = N(nt, "ShaderNodeObjectInfo")
    mix = N(nt, "ShaderNodeMix", data_type="RGBA")
    mix.inputs["A"].default_value = rgba(col_a)
    mix.inputs["B"].default_value = rgba(col_b)
    L.new(info.outputs["Random"], mix.inputs["Factor"])
    tc = N(nt, "ShaderNodeTexCoord")
    noise = N(nt, "ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 55
    noise.inputs["Detail"].default_value = 4
    L.new(tc.outputs["Object"], noise.inputs["Vector"])
    ramp = N(nt, "ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = 0.4
    ramp.inputs["From Max"].default_value = 0.75
    ramp.inputs["To Max"].default_value = stain_amt
    L.new(noise.outputs["Fac"], ramp.inputs["Value"])
    mix2 = N(nt, "ShaderNodeMix", data_type="RGBA")
    mix2.inputs["B"].default_value = rgba(stain)
    L.new(mix.outputs["Result"], mix2.inputs["A"])
    L.new(ramp.outputs["Result"], mix2.inputs["Factor"])
    L.new(mix2.outputs["Result"], b.inputs["Base Color"])
    fine = N(nt, "ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 530
    fine.inputs["Detail"].default_value = 3
    L.new(tc.outputs["Object"], fine.inputs["Vector"])
    bump = N(nt, "ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.36
    bump.inputs["Distance"].default_value = 0.00085
    L.new(fine.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs["Normal"], b.inputs["Normal"])
    rr = N(nt, "ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = kw.get("Roughness", 0.3) * 0.7
    rr.inputs["To Max"].default_value = kw.get("Roughness", 0.3) * 1.6
    L.new(noise.outputs["Fac"], rr.inputs["Value"])
    L.new(rr.outputs["Result"], b.inputs["Roughness"])
    if name in ("YellowNoodle", "BeeHoon", "Egg", "Lard"):
        # Scattered browning under the wet surface.
        toast=N(nt,"ShaderNodeMapRange")
        toast.inputs["From Min"].default_value=.59 if name in ("Egg","Lard") else .655
        toast.inputs["From Max"].default_value=.78
        toast.inputs["To Max"].default_value=.87
        L.new(fine.outputs["Fac"],toast.inputs[0])
        browned=N(nt,"ShaderNodeMixRGB")
        browned.inputs[2].default_value=(.19,.052,.006,1)
        L.new(toast.outputs[0],browned.inputs[0])
        L.new(mix2.outputs["Result"],browned.inputs[1])
        L.new(browned.outputs[0],b.inputs["Base Color"])
    if name in ("YellowNoodle", "BeeHoon"):
        # A thin stock film with a less glossy surface on exposed starch.
        b.inputs["Coat Weight"].default_value = .52
        b.inputs["Coat IOR"].default_value = 1.46
        gloss = N(nt,"ShaderNodeMapRange")
        gloss.inputs["From Min"].default_value = .28
        gloss.inputs["From Max"].default_value = .72
        gloss.inputs["To Min"].default_value = .036
        gloss.inputs["To Max"].default_value = .103
        L.new(noise.outputs["Fac"],gloss.inputs["Value"])
        L.new(gloss.outputs[0],b.inputs["Coat Roughness"])
        rr.inputs["To Min"].default_value = .11
        rr.inputs["To Max"].default_value = .24
        film = N(nt,"ShaderNodeTexNoise")
        film.inputs["Scale"].default_value = 285
        film.inputs["Detail"].default_value = 3
        L.new(tc.outputs["Object"],film.inputs["Vector"])
        ripple = N(nt,"ShaderNodeBump")
        ripple.inputs["Distance"].default_value = .00042
        ripple.inputs["Strength"].default_value = .40
        L.new(film.outputs["Fac"],ripple.inputs["Height"])
        L.new(ripple.outputs[0],b.inputs["Coat Normal"])
    return m


WET = {"Coat Weight": 0.54, "Coat Roughness": 0.14}

mat_yellow = strand_material(
    "YellowNoodle", (0.89, 0.68, 0.105), (0.945, 0.77, 0.155), (0.64, 0.476, 0.069), 0.61,
    **{"Roughness": 0.3, "Subsurface Weight": 0.2, "Subsurface Radius": (1.0, 0.5, 0.2),
       "Subsurface Scale": 0.0018, **WET})
mat_beehoon = strand_material(
    "BeeHoon", (0.80, 0.66, 0.425), (0.89, 0.78, 0.54), (0.58, 0.37, 0.145), 0.54,
    **{"Roughness": 0.2, "Subsurface Weight": 0.6, "Subsurface Radius": (1.0, 0.7, 0.4),
       "Subsurface Scale": 0.0015, "Coat Weight": 0.195, "Coat Roughness": 0.06, "Transmission Weight": 0.12})
mat_sprout = strand_material(
    "Sprout", (0.90, 0.87, 0.74), (0.95, 0.93, 0.84), (0.70, 0.50, 0.25), 0.35,
    **{"Roughness": 0.2, "Subsurface Weight": 0.8, "Subsurface Radius": (1.0, 0.9, 0.7),
       "Subsurface Scale": 0.004, "Transmission Weight": 0.15, **WET})
mat_chive = strand_material(
    "Chive", (0.018, 0.09, 0.01), (0.04, 0.15, 0.018), (0.08, 0.10, 0.015), 0.5,
    **{"Roughness": 0.3, "Subsurface Weight": 0.2, "Subsurface Radius": (0.3, 1.0, 0.2),
       "Subsurface Scale": 0.002, **WET})
mat_core = strand_material(
    "Core", (0.55, 0.36, 0.13), (0.55, 0.36, 0.13), (0.40, 0.24, 0.07), 0.8,
    **{"Roughness": 0.35, **WET})


def attr_material(name, **kw):
    m, nt, b = principled(name, **kw)
    a = N(nt, "ShaderNodeAttribute", attribute_name="Col")
    nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    return m


mat_prawn = attr_material("Prawn", **{"Roughness": 0.28, "Subsurface Weight": 0.39,
                                      "Subsurface Radius": (1.0, 0.45, 0.3), "Subsurface Scale": 0.0016, **WET})
mat_pork = attr_material("Pork", **{"Roughness": 0.4, "Subsurface Weight": 0.4,
                                    "Subsurface Radius": (1.0, 0.5, 0.35), "Subsurface Scale": 0.004,
                                    "Coat Weight": 0.5, "Coat Roughness": 0.1})
mat_squid, _, _ = principled("Squid", **{"Base Color": (0.78, 0.65, 0.48, 1), "Roughness": 0.22,
                                         "Subsurface Weight": 0.8, "Subsurface Radius": (1.0, 0.8, 0.7),
                                         "Subsurface Scale": 0.0016, **WET})
mat_egg = strand_material("Egg", (0.88, 0.62, 0.14), (0.92, 0.78, 0.40), (0.78, 0.50, 0.12), 0.4,
                          **{"Roughness": 0.45, "Subsurface Weight": 0.4, "Subsurface Radius": (1.0, 0.7, 0.3),
                             "Subsurface Scale": 0.0015, "Coat Weight": 0.19, "Coat Roughness": 0.1})
mat_lard = strand_material("Lard", (0.48, 0.192, 0.022), (0.69, 0.35, 0.06), (0.27, 0.086, 0.012), 0.6,
                           **{"Roughness": 0.45, "Subsurface Weight": 0.12, "Subsurface Radius": (1.0, 0.5, 0.2),
                              "Subsurface Scale": 0.0012, "Coat Weight": 0.19, "Coat Roughness": 0.15})


def add_bump(nt, b, tex_out, strength, distance=0.001):
    bump = N(nt, "ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = distance
    nt.links.new(tex_out, bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return bump


for _m, _s in ((mat_pork, 600), (mat_prawn, 900)):
    _nt = _m.node_tree
    _n = N(_nt, "ShaderNodeTexNoise")
    _n.inputs["Scale"].default_value = _s
    _n.inputs["Detail"].default_value = 3
    _tc = N(_nt, "ShaderNodeTexCoord")
    _nt.links.new(_tc.outputs["Object"], _n.inputs["Vector"])
    add_bump(_nt, _nt.nodes["Principled BSDF"], _n.outputs["Fac"], 0.35 if _m is not mat_prawn else 0.34)


# ---------------------------------------------------------------- geometry helpers
def mesh_obj(name, verts, faces, mat, colors=None, smooth=True, mesh=None):
    if mesh is None:
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(np.asarray(verts).tolist(), [], faces)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        if colors is not None:
            attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
            attr.data.foreach_set("color", np.c_[colors, np.ones(len(colors))].ravel())
        if smooth:
            mesh.shade_smooth()
        mesh.materials.append(mat)
    return link(bpy.data.objects.new(name, mesh))


def sweep(C, Nn, Bn, ring_fn, m, closed=False):
    n = len(C)
    verts = []
    for i in range(n):
        o = ring_fn(i)
        verts.append(C[i] + np.outer(o[:, 0], Nn[i]) + np.outer(o[:, 1], Bn[i]))
    verts = np.vstack(verts)
    faces = []
    for i in range(n if closed else n - 1):
        i2 = (i + 1) % n
        for j in range(m):
            j2 = (j + 1) % m
            faces.append((i * m + j, i2 * m + j, i2 * m + j2, i * m + j2))
    if not closed:
        faces.append(tuple(range(m)))
        faces.append(tuple((n - 1) * m + j for j in range(m)))
    return verts, faces


def uv_sphere(rings=8, segs=14):
    verts = [(0, 0, 1)]
    for i in range(1, rings):
        th = math.pi * i / rings
        for j in range(segs):
            ph = 2 * math.pi * j / segs
            verts.append((math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)))
    verts.append((0, 0, -1))
    faces = []
    for j in range(segs):
        faces.append((0, 1 + j, 1 + (j + 1) % segs))
    for i in range(rings - 2):
        for j in range(segs):
            a = 1 + i * segs + j
            b = 1 + i * segs + (j + 1) % segs
            faces.append((a, a + segs, b + segs, b))
    last = len(verts) - 1
    base = 1 + (rings - 2) * segs
    for j in range(segs):
        faces.append((last, base + (j + 1) % segs, base + j))
    return np.array(verts), faces


def lathe(prof, segs=128):
    prof = np.asarray(prof)
    n = len(prof)
    verts = []
    for j in range(segs):
        a = 2 * math.pi * j / segs
        verts.append(np.column_stack([prof[:, 0] * math.cos(a), prof[:, 0] * math.sin(a), prof[:, 1]]))
    verts = np.vstack(verts)
    faces = []
    for j in range(segs):
        j2 = (j + 1) % segs
        for i in range(n - 1):
            faces.append((j * n + i, j2 * n + i, j2 * n + i + 1, j * n + i + 1))
    return verts, faces


def curve_obj(name, strands, radius, mat, bevel_res=3, order=4):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = bevel_res
    cu.use_fill_caps = True
    cu.resolution_u = 2
    for pts, rad in strands:
        sp = cu.splines.new("NURBS")
        sp.points.add(len(pts) - 1)
        sp.points.foreach_set("co", np.c_[pts, np.ones(len(pts))].ravel())
        if rad is not None:
            sp.points.foreach_set("radius", rad)
        sp.use_endpoint_u = True
        sp.order_u = order
    cu.materials.append(mat)
    return link(bpy.data.objects.new(name, cu))


# ---------------------------------------------------------------- plate, table, gravy
r_top = np.linspace(0, 0.138, 220)
z_top = plate_top(r_top)
r_bot = np.linspace(0.138, 0, 220)
z_bot = np.maximum(plate_top(r_bot) - 0.0045, -0.0045)
prof = np.vstack([np.column_stack([r_top, z_top]),
                  [[0.1395, z_top[-1] - 0.0012], [0.139, z_top[-1] - 0.0035]],
                  np.column_stack([r_bot, z_bot])[1:]])
prof[0, 0] = 1e-5
prof[-1, 0] = 1e-5
mat_plate, nt, b = principled("Plate", **{"Base Color": (0.46, 0.69, 0.165, 1), "Roughness": 0.12,
                                          "Coat Weight": 0.29, "Coat Roughness": 0.11,
                                          "Subsurface Weight": 0.1, "Subsurface Scale": 0.002})
v, f = lathe(prof, 320)
plate = mesh_obj("Plate", v, f, mat_plate)

mat_gravy, nt, b = principled("Gravy", **{"Base Color": (0.54, 0.32, 0.13, 1), "Roughness": 0.095, "Coat Weight": .85, "Coat Roughness": .066, "Coat IOR": 1.36,
                                          "Transmission Weight": 0.46, "IOR": 1.345, "Subsurface Weight": 0.23,
                                          "Subsurface Radius": (1.0, 0.6, 0.3), "Subsurface Scale": 0.004})


# ---------------------------------------------------------------- toppings
PALE = np.array([0.93, 0.80, 0.70])
ORANGE = np.array([1.0, 0.145, 0.012])


def prawn_data(curl=1.25):
    n, m = 80, 22
    t = np.linspace(0, 1, n)
    ang = t * curl * np.pi
    Rc = 0.012 * (1 + 0.55 * t)
    C = np.column_stack([Rc * np.cos(ang), Rc * np.sin(ang), 0.0011*np.sin(t*10)])
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    Bn = np.tile([0, 0, 1.0], (n, 1))
    Nn = np.cross(T, Bn)
    rad = 0.0088 * (1 - 0.62 * t ** 1.4)
    capf = np.sqrt(1 - (1 - np.clip(t / 0.07, 0, 1)) ** 2) * 0.98 + 0.02
    seg = t * 6.5 + .115*np.sin(t*16)
    frac = seg % 1
    psi = np.linspace(0, 2 * np.pi, m, endpoint=False)
    dors = np.cos(psi)

    def ring(i):
        a = rad[i] * capf[i] * np.where(dors > 0, 1 + 0.24 * frac[i] * dors, 0.78)
        w = rad[i] * capf[i] * 0.86 * (1 - .13*np.exp(-((frac[i]-.05)/.12)**2))
        return np.column_stack([a * dors, w * np.sin(psi)])

    verts, faces = sweep(C, Nn, Bn, ring, m)
    dw = np.clip(dors, 0, 1) ** 0.6
    cols = []
    for i in range(n):
        band = (0.5 + 0.5 * np.cos(2 * math.pi * (frac[i] - 0.9 + .145*np.sin(psi*2+t[i]*11)))) ** 3
        s = dw * (0.22 + 0.78 * band) + (0.27 + 0.78 * band) * (1 - dw)
        s = np.maximum(s, smoothstep(0.84, 0.95, t[i]))
        s = np.clip(s * 1.28 + rng.normal(0, 0.20, m), 0, 1)
        cols.append(PALE[None, :] * (1 - s[:, None]) + ORANGE[None, :] * s[:, None])
    cols = np.vstack(cols)
    sv, sf = uv_sphere()
    allv, allf, allc = [verts], list(faces), [cols]
    off = len(verts)
    Te, Ne, Be = T[-1], Nn[-1], Bn[-1]
    for al in (-24, 0, 24):
        a = math.radians(al)
        d = Te * math.cos(a) + Be * math.sin(a)
        sd = -Te * math.sin(a) + Be * math.cos(a)
        Lb, Wb, Tb = 0.014, 0.0062, 0.0016
        p = (C[-1] - d * 0.002 + np.outer((sv[:, 0] + 1) * Lb / 2, d)
             + np.outer(sv[:, 1] * Wb / 2 * (0.5 + 0.5 * (sv[:, 0] + 1) / 2), sd) + np.outer(sv[:, 2] * Tb / 2, Ne))
        allv.append(p)
        allf += [tuple(i + off for i in fc) for fc in sf]
        allc.append(np.tile(ORANGE * np.array([1.0, 0.9, 0.8]), (len(sv), 1)))
        off += len(sv)
    return np.vstack(allv), allf, np.vstack(allc), C, rad


def squid_data():
    n, m = 64, 16
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    R = 0.0125 * (1 + 0.10 * np.sin(2 * a + rng.uniform(0, 6)) + 0.05 * np.sin(3 * a + rng.uniform(0, 6)))
    C = np.column_stack([R * np.cos(a), R * np.sin(a), 0.0008 * np.sin(2 * a + rng.uniform(0, 6))])
    Nn = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    Bn = np.tile([0, 0, 1.0], (n, 1))
    psi = np.linspace(0, 2 * np.pi, m, endpoint=False)
    cx = np.sign(np.cos(psi)) * np.abs(np.cos(psi)) ** 0.6 * 0.0019
    cy = np.sign(np.sin(psi)) * np.abs(np.sin(psi)) ** 0.5 * 0.0045

    def ring(i):
        return np.column_stack([cx*(1+.18*np.sin(5*a[i])), cy*(.85+.19*np.sin(3*a[i]))+.0012*np.sin(4*a[i])])

    v, f = sweep(C, Nn, Bn, ring, m, closed=True)
    return v, f, C


def pork_mesh():
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=7, use_grid_fill=True)
    me = bpy.data.meshes.new("Pork")
    k = rng.uniform(-18, 18)
    tw = rng.uniform(-6, 6)
    cols = {}
    for vtx in bm.verts:
        u, w, h = vtx.co.x, vtx.co.y, vtx.co.z
        yb = w + 0.06 * math.sin(u * 7)
        fat = max(smoothstep(0.24, 0.32, yb), 1 - smoothstep(-0.12, -0.04, yb) - (1 - smoothstep(-0.26, -0.18, yb)))
        fat = float(np.clip(fat, 0, 1))
        cols[vtx.index] = np.array([0.62, 0.42, 0.30]) * (1 - fat) + np.array([0.90, 0.82, 0.70]) * fat
        x, y, z = u * 0.034, w * 0.017, h * 0.0042
        z += k * x * x + tw * x * y
        vtx.co = (x, y, z)
    bm.to_mesh(me)
    bm.free()
    attr = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    attr.data.foreach_set("color", np.array([list(cols[i]) + [1] for i in range(len(me.vertices))]).ravel())
    me.shade_smooth()
    me.materials.append(mat_pork)
    return me


def blob_mesh(name, mat, size, jitter, cube=False):
    bm = bmesh.new()
    if cube:
        bmesh.ops.create_cube(bm, size=2.0)
        bmesh.ops.subdivide_edges(bm, edges=bm.edges, cuts=2, use_grid_fill=True)
    else:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
    for vtx in bm.verts:
        vtx.co = Vector([c * s * (1 + rng.normal(0, jitter)) for c, s in zip(vtx.co, size)])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.materials.append(mat)
    return me


def place(ob, x, y, yaw, rho, half_th, sink=0.0, align=0.9, pctl=75, tilt=None):
    n = Vector((0, 0, 1)).lerp(hf.normal(x, y, rho), align).normalized()
    z = hf.pct(x, y, rho * 0.7, pctl) + half_th - sink
    q = Vector((0, 0, 1)).rotation_difference(n) @ Quaternion((0, 0, 1), yaw)
    if tilt is not None:
        q = q @ Quaternion((1, 0, 0), tilt)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = q
    ob.location = (x, y, z)
    return Matrix.Translation((x, y, z)) @ q.to_matrix().to_4x4()


def stamp_pts(M, pts, r, scale=1.0):
    for i, p in enumerate(pts):
        w = M @ Vector(p * scale)
        rr = (r[i] if hasattr(r, "__len__") else r) * scale
        hf.stamp(w.x, w.y, rr, w.z)


def subsurf(ob, lv=1):
    md = ob.modifiers.new("ss", "SUBSURF")
    md.levels = md.render_levels = lv


_dtex = bpy.data.textures.new("curd", "CLOUDS")
_dtex.noise_scale = 0.0022
_dtex.noise_depth = 2


def rough_mods(ob, lv=2, strength=0.0012):
    subsurf(ob, lv)
    md = ob.modifiers.new("d", "DISPLACE")
    md.texture = _dtex
    md.strength = strength
    md.texture_coords = "GLOBAL"


yellow, beehoon, sprouts, chives = [], [], [], []


D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_cache.npz"))
SIMX, SIMR = D["X"], D["rad"]
(K_YELLOW, K_BEEHOON, K_SPROUT, K_CHIVE, K_PRAWN, K_SQUID, K_PORK, K_EGG, K_LARD, K_CURD, K_CRUMB) = range(11)
strand_rng = np.random.default_rng(542)
for kd, s0, ln in zip(D["strand_kind"], D["strand_start"], D["strand_len"]):
    pts = SIMX[s0:s0 + ln]
    if kd == K_YELLOW:
        yellow.append((pts, 1 + 0.15 * gsmooth(rng.normal(0, 1, ln), 1.35)))
    elif kd == K_BEEHOON:
        beehoon.append((pts, 1 + strand_rng.normal(0,.035) + .13 * gsmooth(strand_rng.normal(size=ln),1.25)))
    elif kd == K_SPROUT:
        sprouts.append((pts, SIMR[s0:s0 + ln] / 0.0018))
    else:
        chives.append(pts)

pv, pf, pc, pC, prad = prawn_data(1.38)
prawn_me = None
for kd, R, c, c0, sc in zip(D["body_kind"], D["body_R"], D["body_c"], D["body_c0"], D["body_scale"]):
    if kd == K_PRAWN:
        ob = mesh_obj("Prawn", pv, pf, mat_prawn, pc, mesh=prawn_me)
        prawn_me = ob.data
    elif kd == K_SQUID:
        v, f, _ = squid_data()
        ob = mesh_obj("Squid", v, f, mat_squid)
    else:
        ob = link(bpy.data.objects.new("Pork", pork_mesh()))
        subsurf(ob, 1)
    R4 = Matrix(R.tolist()).to_4x4()
    ob.matrix_world = (Matrix.Translation(c.tolist()) @ R4 @ Matrix.Translation((-c0).tolist())
                       @ Matrix.Diagonal((sc, sc, sc, 1.0)))


def rand_quat(flat=0.0):
    q = Quaternion(rng.normal(size=4).tolist())
    q.normalize()
    if flat > 0:
        yaw = Quaternion((0, 0, 1), rng.uniform(0, 6.28))
        q = yaw.slerp(q, 1 - flat)
    return q


crumb_me = [blob_mesh("Crumb", mat_lard, (0.0011, 0.0008, 0.0006), 0.35) for _ in range(6)]
for n_, (kd, idx) in enumerate(zip(D["single_kind"], D["single_idx"])):
    r = float(SIMR[idx])
    if kd in (K_EGG, K_CURD):
        ob = link(bpy.data.objects.new("Egg", blob_mesh("Egg", mat_egg, (1.45 * r, 1.15 * r, 0.42 * r), 0.62)))
        rough_mods(ob, 2 if kd == K_EGG else 1, 0.002 if kd == K_EGG else 0.0008)
        q = rand_quat(0.6)
    elif kd == K_LARD:
        ob = link(bpy.data.objects.new("Lard", blob_mesh("Lard", mat_lard, (0.8 * r, 0.72 * r, 0.64 * r), 0.2, cube=True)))
        rough_mods(ob, 2, 0.0016)
        q = rand_quat()
    else:
        ob = link(bpy.data.objects.new("Crumb", crumb_me[n_ % 6]))
        sc = r / 0.0009
        ob.scale = (sc, sc, sc)
        q = rand_quat()
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = q
    ob.location = SIMX[idx].tolist()

FH, fdx, fL = D["fluid_h"], float(D["fluid_dx"]), float(D["fluid_L"])
fax = (np.arange(FH.shape[0]) + 0.5) * fdx - fL
up = 2
fine_ax = np.linspace(fax[0], fax[-1], len(fax) * up)
sm = ndimage.zoom(ndimage.gaussian_filter(FH, 1.1), up, order=3)
sm = ndimage.gaussian_filter(sm, 1.0)
fine_ax = np.linspace(fax[0], fax[-1], sm.shape[0])
GX, GY = np.meshgrid(fine_ax, fine_ax, indexing="ij")
gz = plate_top(np.hypot(GX, GY)) + sm - 0.00035 + .00022*noise2(GX*7,GY*7)
pitch=fine_ax[1]-fine_ax[0]
ok = ndimage.binary_dilation(sm > 0.0002, iterations=6)
idx = -np.ones(gz.shape, int)
idx[ok] = np.arange(ok.sum())
gvv = np.column_stack([GX[ok], GY[ok], gz[ok]])
q = ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]
gff = np.column_stack([idx[:-1, :-1][q], idx[1:, :-1][q], idx[1:, 1:][q], idx[:-1, 1:][q]]).tolist()
mesh_obj("Gravy", gvv, [tuple(f) for f in gff], mat_gravy)

# Surface of stock adhering to the clamped cubic noodle splines.
# Cache only the mesh. The .blend is independent of the cache and skimage.
def stock_surface():
    import hashlib
    from scipy.interpolate import BSpline
    digest=hashlib.sha256()
    paths=[]
    for strands,r in [(yellow,.00137),(beehoon,.0011)]:
        samples=[]
        for pts,width in strands:
            n=len(pts)
            knots=np.r_[np.zeros(3),np.arange(n-2),np.full(3,n-3)]
            spline=BSpline(knots,np.c_[pts,width*r],3)
            samples.append(spline(np.linspace(0,n-3,n*12)))
        samples=np.vstack(samples)
        paths.append(samples)
        digest.update(samples.tobytes())
    file=os.path.join(os.path.dirname(os.path.abspath(__file__)),'light_stock_skin.npz')
    if os.path.exists(file):
        with np.load(file) as data:
            if str(data['hash'])==digest.hexdigest():
                return data['verts'],data['faces']
    from skimage.measure import marching_cubes
    # Millimetres. The offset includes the smoothing loss on narrow strands.
    step=.32
    origin=np.array([-112.,-106.,-5.])
    shape=(666,662,145)
    field=np.full(shape,-2.,np.float32)
    for xyzr in paths:
        xyzr=xyzr*1000
        xyz=(xyzr[:,:3]-origin)/step
        ijk=np.rint(xyz).astype(int)
        assert (ijk>=0).all() and (ijk<shape).all()
        mask=np.ones(shape,bool)
        mask[tuple(ijk.T)]=False
        near=ndimage.distance_transform_edt(mask,return_distances=False,return_indices=True)
        # Keep subvoxel centres and individual strand radii.
        lookup=np.zeros(shape,np.int32)
        lookup[tuple(ijk.T)]=np.arange(len(xyz))
        for i in range(0,shape[0],12):
            sl=slice(i,i+12)
            ids=lookup[tuple(near[:,sl])]
            x,y,z=np.ogrid[i:min(i+12,shape[0]),:shape[1],:shape[2]]
            d=step*np.sqrt((xyz[ids,0]-x)**2+(xyz[ids,1]-y)**2+(xyz[ids,2]-z)**2)
            field[sl]=np.maximum(field[sl],xyzr[ids,3]-d)
        del near,lookup,mask
    # Surface tension rounds the grooves between touching strands. Local
    # thickness varies smoothly over several mm, with extra liquid underneath.
    noise=ndimage.zoom(np.random.default_rng(264).normal(size=(111,  110,29)).astype('f'),
                       np.array(shape)/[111,110,29],order=1)
    field=ndimage.gaussian_filter(field,1.24)
    field+=.252+.105*noise+np.linspace(.082,-.012,shape[-1],dtype='f')
    v,f,_,_=marching_cubes(field,0,gradient_direction='ascent',allow_degenerate=False)
    v=((v*step+origin)*.001).astype('f')
    f=np.ascontiguousarray(f,dtype=np.int32)
    np.savez_compressed(file,verts=v,faces=f,hash=digest.hexdigest())
    return v,f

vstock,fstock=stock_surface()
print('stock mesh',vstock.shape,fstock.shape,flush=True)
stockmesh=bpy.data.meshes.new('Stock film')
stockmesh.vertices.add(len(vstock))
stockmesh.vertices.foreach_set('co',vstock.ravel())
stockmesh.loops.add(fstock.size)
stockmesh.loops.foreach_set('vertex_index',fstock.ravel())
stockmesh.polygons.add(len(fstock))
stockmesh.polygons.foreach_set('loop_start',np.arange(0,fstock.size,3,dtype=np.int32))
stockmesh.update()
stockmesh.shade_smooth()
skin=link(bpy.data.objects.new('Stock coating on noodles',stockmesh))
del vstock,fstock
stock,nt,b=principled('Starchy glaze',**{'Base Color':(.80,.574,.267,1),'Roughness':.105,
    'IOR':1.39,'Coat Weight':.8,'Coat Roughness':.075})
tc=N(nt,'ShaderNodeTexCoord')
noise=N(nt,'ShaderNodeTexNoise')
noise.inputs['Scale'].default_value=375
noise.inputs['Detail'].default_value=3.
nt.links.new(tc.outputs['Object'],noise.inputs['Vector'])
bump=add_bump(nt,b,noise.outputs['Fac'],.32,.00046)
nt.links.new(bump.outputs[0],b.inputs['Coat Normal'])
clear=N(nt,'ShaderNodeBsdfTransparent')
clear.inputs[0].default_value=(1,.992,.956,1)
mix=N(nt,'ShaderNodeMixShader')
amt=N(nt,'ShaderNodeMapRange')
amt.inputs['From Min'].default_value=.28
amt.inputs['From Max'].default_value=.72
amt.inputs['To Min'].default_value=.045
amt.inputs['To Max'].default_value=.195
nt.links.new(noise.outputs['Fac'],amt.inputs[0])
nt.links.new(amt.outputs[0],mix.inputs[0])
nt.links.new(clear.outputs[0],mix.inputs[1])
nt.links.new(b.outputs[0],mix.inputs[2])
nt.links.new(mix.outputs[0],nt.nodes['Material Output'].inputs[0])
# The interface reflects the room even where the stock itself is clear.
shine=N(nt,'ShaderNodeBsdfAnisotropic')
shine.inputs['Roughness'].default_value=.117
nt.links.new(bump.outputs[0],shine.inputs['Normal'])
interface=N(nt,'ShaderNodeFresnel')
interface.inputs['IOR'].default_value=1.34
nt.links.new(bump.outputs[0],interface.inputs['Normal'])
reflect=N(nt,'ShaderNodeMixShader')
nt.links.new(interface.outputs[0],reflect.inputs[0])
nt.links.new(mix.outputs[0],reflect.inputs[1])
nt.links.new(shine.outputs[0],reflect.inputs[2])
nt.links.new(reflect.outputs[0],nt.nodes['Material Output'].inputs[0])
stockmesh.materials.append(stock)


K = 6
for i in range(K):
    curve_obj(f"Yellow{i}", yellow[i::K], 0.00137, mat_yellow, 4)
    curve_obj(f"BeeHoon{i}", beehoon[i::K], 0.0011, mat_beehoon, 3)
for i in range(4):
    curve_obj(f"Sprout{i}", sprouts[i::4], 0.0018, mat_sprout, 3)

for i in range(4):
    cvs, cfs = [], []
    for s in chives[i::4]:
        T = np.gradient(s[:, :2], axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
        perp = np.column_stack([-T[:, 1], T[:, 0]])
        w = 0.0028
        base = len(cvs)
        for j in range(len(s)):
            for sgn in (-1, 1):
                x, y = s[j, :2] + sgn * w * perp[j]
                cvs.append((x, y, s[j, 2] + sgn * 0.0003))
        for j in range(len(s) - 1):
            a = base + 2 * j
            cfs.append((a, a + 1, a + 3, a + 2))
    if cvs:
        ob = mesh_obj(f"Chives{i}", np.array(cvs), cfs, mat_chive)
        md = ob.modifiers.new("sol", "SOLIDIFY")
        md.thickness = 0.0006
        subsurf(ob, 1)

# ---------------------------------------------------------------- sambal
SX, SY = 0.068, -0.044
mat_sambal, nt, b = principled("Sambal", **{"Roughness": 0.42, "Coat Weight": 0.45, "Coat Roughness": 0.08,
                                            "Subsurface Weight": 0.2, "Subsurface Radius": (1.0, 0.2, 0.1),
                                            "Subsurface Scale": 0.002})
tc = N(nt, "ShaderNodeTexCoord")
nz = N(nt, "ShaderNodeTexNoise")
nz.inputs["Scale"].default_value = 260
nz.inputs["Detail"].default_value = 5
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
vor = N(nt, "ShaderNodeTexVoronoi")
vor.inputs["Scale"].default_value = 420
nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
cr = N(nt, "ShaderNodeValToRGB")
cr.color_ramp.elements[0].position = 0.35
cr.color_ramp.elements[0].color = (0.046, 0.004, 0.001, 1)
cr.color_ramp.elements[1].position = 0.7
cr.color_ramp.elements[1].color = (0.255, 0.026, 0.005, 1)
nt.links.new(nz.outputs["Fac"], cr.inputs["Fac"])
seed = N(nt, "ShaderNodeMapRange")
seed.inputs["From Min"].default_value = 0.06
seed.inputs["From Max"].default_value = 0.03
nt.links.new(vor.outputs["Distance"], seed.inputs["Value"])
smix = N(nt, "ShaderNodeMix", data_type="RGBA")
smix.inputs["B"].default_value = (0.42, 0.12, 0.03, 1)
nt.links.new(cr.outputs["Color"], smix.inputs["A"])
nt.links.new(seed.outputs["Result"], smix.inputs["Factor"])
nt.links.new(smix.outputs["Result"], b.inputs["Base Color"])
add_bump(nt, b, nz.outputs["Fac"], 0.9, 0.0012)
sv, sf = uv_sphere(24, 40)
sv = sv * np.array([0.019, 0.016, 0.0085])
sv[:, 2] = np.maximum(sv[:, 2], -0.003)
sv *= (1 + 0.16 * noise2(sv[:, 0] * 4 + 3, sv[:, 1] * 4))[:, None]
samb = mesh_obj("Sambal", sv, sf, mat_sambal)
SZ = 0.0
samb.location = (SX, SY, 0.0032 + SZ)
samb.rotation_euler = (0, 0, 0.5)
tex = bpy.data.textures.new("sambalnoise", "CLOUDS")
tex.noise_scale = 0.004
subsurf(samb, 2)
md = samb.modifiers.new("d", "DISPLACE")
md.texture = tex
md.strength = 0.0025
md.texture_coords = "OBJECT"


# sambal oil and chopsticks
mat_oil, nt, b = principled("ChiliOil", **{"Base Color": (0.75, 0.16, 0.02, 1), "Roughness": 0.03,
                                           "Transmission Weight": 0.6, "IOR": 1.45})
ov, of = uv_sphere(8, 48)
aa = np.arctan2(ov[:, 1], ov[:, 0])
ov = ov * np.array([0.022, 0.019, 0.0007]) * (1 + 0.10 * np.sin(3 * aa + 1) + 0.06 * np.sin(7 * aa))[:, None]
oil = mesh_obj("ChiliOil", ov, of, mat_oil)
oil.location = (SX + 0.002, SY - 0.001, 0.0005)
oil.rotation_euler = (0, 0, 0.5)

mat_stick, nt, b = principled("Chopstick", **{"Base Color": (0.84, 0.11, 0.16, 1), "Roughness": 0.25,
                                              "Subsurface Weight": 0.2, "Subsurface Scale": 0.002,
                                              "Coat Weight": 0.4, "Coat Roughness": 0.08})
for dd, sh in ((0.108, 0.0), (0.117, 0.012)):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=24, radius1=0.0032, radius2=0.002, depth=0.24)
    me = bpy.data.meshes.new("Chopstick")
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(50))
    me.materials.append(mat_stick)
    ob = link(bpy.data.objects.new("Chopstick", me))
    pa = math.radians(118)
    nrm = Vector((math.cos(pa), math.sin(pa), 0))
    along = Vector((-math.sin(pa), math.cos(pa), 0))
    ob.location = nrm * dd + along * (0.02 + sh) + Vector((0, 0, 0.0258))
    ob.rotation_euler = along.to_track_quat("Z", "Y").to_euler()

# ---------------------------------------------------------------- calamansi
LR = 0.0155
th = np.linspace(0, np.pi / 2, 20)
prof = np.column_stack([LR * np.sin(th), -LR * np.cos(th)])
rr = np.linspace(LR, 0, 14)[1:]
prof = np.vstack([prof, np.column_stack([rr, 0.0007 * (1 - (rr / LR) ** 2)])])
prof[0, 0] = 1e-6
prof[-1, 0] = 1e-6
lv, lf = lathe(prof, 64)
mat_skin, nt, b = principled("LimeSkin", **{"Roughness": 0.3, "Coat Weight": 0.3, "Coat Roughness": 0.15,
                                            "Subsurface Weight": 0.2, "Subsurface Scale": 0.002})
tc = N(nt, "ShaderNodeTexCoord")
nz = N(nt, "ShaderNodeTexNoise")
nz.inputs["Scale"].default_value = 90
nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
cr = N(nt, "ShaderNodeValToRGB")
cr.color_ramp.elements[0].color = (0.015, 0.07, 0.006, 1)
cr.color_ramp.elements[1].color = (0.05, 0.15, 0.012, 1)
nt.links.new(nz.outputs["Fac"], cr.inputs["Fac"])
nt.links.new(cr.outputs["Color"], b.inputs["Base Color"])
vor = N(nt, "ShaderNodeTexVoronoi")
vor.inputs["Scale"].default_value = 1100
nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
add_bump(nt, b, vor.outputs["Distance"], 0.4, 0.0004)

mat_flesh, nt, b = principled("LimeFlesh", **{"Roughness": 0.12, "Subsurface Weight": 0.7,
                                              "Subsurface Radius": (1.0, 0.8, 0.2), "Subsurface Scale": 0.004,
                                              "Coat Weight": 0.5, "Coat Roughness": 0.05})
L = nt.links
tc = N(nt, "ShaderNodeTexCoord")
sep = N(nt, "ShaderNodeSeparateXYZ")
L.new(tc.outputs["Object"], sep.inputs[0])


def M2(op, a, bv):
    n = N(nt, "ShaderNodeMath", operation=op)
    for i, val in enumerate((a, bv)):
        if val is None:
            continue
        if isinstance(val, (int, float)):
            n.inputs[i].default_value = val
        else:
            L.new(val, n.inputs[i])
    return n.outputs[0]


def MR(val, a, bv):
    n = N(nt, "ShaderNodeMapRange")
    n.inputs["From Min"].default_value = a
    n.inputs["From Max"].default_value = bv
    L.new(val, n.inputs["Value"])
    return n.outputs["Result"]


angv = M2("ARCTAN2", sep.outputs["Y"], sep.outputs["X"])
wobble = N(nt, "ShaderNodeTexNoise")
wobble.inputs["Scale"].default_value = 120
L.new(tc.outputs["Object"], wobble.inputs["Vector"])
angw = M2("ADD", angv, M2("MULTIPLY", wobble.outputs["Fac"], 0.80))
frc = M2("FRACT", M2("MULTIPLY", angw, 9 / (2 * math.pi)), None)
dseg = M2("MULTIPLY", M2("ABSOLUTE", M2("SUBTRACT", frc, 0.5), None), 2.0)
rad = M2("DIVIDE", M2("SQRT", M2("ADD", M2("MULTIPLY", sep.outputs["X"], sep.outputs["X"]),
                                 M2("MULTIPLY", sep.outputs["Y"], sep.outputs["Y"])), None), LR)
memb = MR(dseg, 0.86, 0.96)
rind = MR(rad, 0.84, 0.89)
corem = MR(rad, 0.11, 0.05)
mask = M2("MAXIMUM", M2("MAXIMUM", memb, rind), corem)
vor = N(nt, "ShaderNodeTexVoronoi")
vor.inputs["Scale"].default_value = 530
L.new(tc.outputs["Object"], vor.inputs["Vector"])
pulp = N(nt, "ShaderNodeValToRGB")
pulp.color_ramp.elements[0].color = (0.36, 0.14, 0.006, 1)
pulp.color_ramp.elements[1].position = 0.5
pulp.color_ramp.elements[1].color = (0.90, 0.60, 0.10, 1)
L.new(vor.outputs["Distance"], pulp.inputs["Fac"])
mx = N(nt, "ShaderNodeMix", data_type="RGBA")
mx.inputs["B"].default_value = (0.85, 0.80, 0.50, 1)
L.new(pulp.outputs["Color"], mx.inputs["A"])
L.new(mask, mx.inputs["Factor"])
mx2 = N(nt, "ShaderNodeMix", data_type="RGBA")
mx2.inputs["B"].default_value = (0.10, 0.24, 0.02, 1)
L.new(mx.outputs["Result"], mx2.inputs["A"])
L.new(MR(rad, 0.94, 0.965), mx2.inputs["Factor"])
L.new(mx2.outputs["Result"], b.inputs["Base Color"])
bh = M2("MULTIPLY", vor.outputs["Distance"], M2("SUBTRACT", 1.0, mask))
add_bump(nt, b, bh, 0.49, 0.00078)

lime = mesh_obj("Calamansi", lv, lf, mat_skin)
lime.data.materials.append(mat_flesh)
for p in lime.data.polygons:
    if all(lime.data.vertices[i].co.z > -1e-5 for i in p.vertices):
        p.material_index = 1
lime.data.set_sharp_from_angle(angle=math.radians(40))
lime.location = (0.071, 0.036, LR + 0.0002)
lime.rotation_euler = (math.radians(38), math.radians(-8), math.radians(10))

# ---------------------------------------------------------------- light, camera, render
### SETTING
def finish(name, color, rough=.32, **kw):
    return principled(name, **{"Base Color":rgba(color),"Roughness":rough,**kw})[0]

def grain(mat, freq, strength, depth, colors=None):
    nt=mat.node_tree
    b=nt.nodes['Principled BSDF']
    tex=N(nt,'ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value=freq
    tex.inputs['Detail'].default_value=2
    nt.links.new(N(nt,'ShaderNodeTexCoord').outputs['Object'],tex.inputs['Vector'])
    add_bump(nt,b,tex.outputs['Fac'],strength,depth)
    if colors:
        ramp_node=N(nt,'ShaderNodeValToRGB')
        ramp=ramp_node.color_ramp
        for e,(pos,col) in zip(ramp.elements,colors[:2]):
            e.position=pos
            e.color=rgba(col)
        for pos,col in colors[2:]:
            ramp.elements.new(pos).color=rgba(col)
        nt.links.new(ramp_node.outputs[0],b.inputs['Base Color'])

def turned(name,prof,mat,loc):
    obj=mesh_obj(name,*lathe(prof),mat)
    obj.location=loc
    return obj

def disc(name,r,h,mat,loc):
    return turned(name,[(0,0),(r,0),(r,h),(0,h)],mat,loc)

top=-.012
laminate=finish('Seafoam laminate',(.39,.61,.56),.34)
grain(laminate,680,.23,.00022,[(.26,(.29,.48,.43)),(.72,(.53,.73,.66))])
turned('Round canteen table',[(0,-.042),(.469,-.042),(.475,-.035),(.475,-.006),(.472,-.001),(.467,0),(0,0)],laminate,(0,.139,top))
tray=finish('Moulded oxblood tray',(.28,.025,.018),.34)
grain(tray,440,.26,.00036,[(.25,(.058,.006,.011)),(.66,(.195,.021,.026)),(.69,(.66,.38,.27)),(.76,(.96,.81,.66))])
# Sweep a rolled edge around a rounded rectangular tray.
verts=[]
faces=[]
for off,z in [(-.009,-.0075),(0,-.0075),(.004,-.005),(.012,.009),(.015,.010),(.015,.012),(.009,.012),(.007,.010),(.001,-.002),(-.003,-.0045),(-.011,-.0045)]:
    for j in range(4):
        for a in np.linspace(j*np.pi/2,(j+1)*np.pi/2,20):
            verts.append(((1 if j in (0,3) else -1)*.161+(.024+off)*np.cos(a),
                          (1 if j<2 else -1)*.124+(.024+off)*np.sin(a),z))
    k=len(verts)-80
    if k:
        for j in range(80):
            u,v=k+j,k+(j+1)%80
            faces.append((u-80,v-80,v,u))
faces.extend([tuple(range(80)),tuple(range(k,k+80))])
tray_ob=mesh_obj('Return tray',verts,faces,tray)
tray_ob.data.set_sharp_from_angle(angle=.48)
tray_ob.rotation_euler.z=.085
tray_ob.location.x=.009
ink=finish('Black vinyl',(.008,.012,.014))
white=finish('Ivory ink',(.92,.91,.81))
x,y=-.146,.228
disc('Table number',.041,.00032,ink,(x,y,top))
disc('Border',.038,.00012,white,(x,y,top+.00032))
disc('Centre',.0365,.00008,ink,(x,y,top+.00044))
font=bpy.data.curves.new('Number','FONT')
font.body='38'
font.align_x=font.align_y='CENTER'
font.size=.050
path='/System/Library/Fonts/Supplemental/Arial Bold.ttf'
if os.path.exists(path):
    font.font=bpy.data.fonts.load(path)
    font.font.pack()
font.materials.append(white)
tag=link(bpy.data.objects.new('Table 38',font))
tag.location=(x,y,top+.0006)
tag.rotation_euler.z=.13
# Iced kopi in a thick pressed glass mug
glass=finish('Glass',(.96,.99,1),.04,**{'Transmission Weight':1.,'IOR':1.49})
coffee=finish('Kopi',(.085,.026,.006),.17,**{'Coat Weight':.75})
ice=finish('Ice',(1.,.985,.95),.085,**{'Transmission Weight':.99,'IOR':1.31})
straw=finish('Straw',(.87,.048,.018),.23)
x,y=.146,.216
turned('Kopi glass',[(0,0),(.033,0),(.036,.003),(.041,.112),(.040,.114),(.038,.114),(.037,.112),(.032,.011),(0,.011)],glass,(x,y,top))
turned('Iced coffee',[(0,.011),(.0322,.011),(.0366,.100),(.036,.101),(.034,.100),(0,.100)],coffee,(x,y,top))
a=np.linspace(0,np.pi,30)
curve_obj('Handle',[(np.c_[x+.032+.034*np.sin(a),y+0*a,top+.058+.035*np.cos(a)],None)],.006,glass)
for i in range(7):
    t=i*np.pi/3
    r=.022 if i<6 else 0
    bpy.ops.mesh.primitive_cube_add(size=.019,location=(x+r*np.cos(t),y+r*np.sin(t),top+.097+rng.uniform(-.003,.003)))
    cube=bpy.context.object
    cube.rotation_euler=rng.uniform(-.45,.45,3)
    cube.data.materials.append(ice)
    bevel=cube.modifiers.new('Melting edges','BEVEL')
    bevel.width=.003
    bevel.segments=4
tube=turned('Drinking straw',[(.0028,0),(.0028,.185),(.00245,.185),(.00245,0)],straw,(x-.019,y,top+.012))
tube.rotation_euler=(.08,.36,0)

# White flecks in the resin, with irregular sizes.
nt=tray.node_tree
voro=N(nt,'ShaderNodeTexVoronoi')
voro.inputs['Scale'].default_value=315
nt.links.new(N(nt,'ShaderNodeTexCoord').outputs['Object'],voro.inputs['Vector'])
mix=N(nt,'ShaderNodeMixRGB')
mix.inputs[1].default_value=(.66,.55,.42,1)
mask=N(nt,'ShaderNodeMapRange')
mask.inputs['From Min'].default_value=.055
mask.inputs['From Max'].default_value=.156
nt.links.new(voro.outputs['Distance'],mask.inputs[0])
nt.links.new(mask.outputs[0],mix.inputs[0])
nt.links.new(next(n for n in nt.nodes if n.type=='VALTORGB').outputs[0],mix.inputs[2])
nt.links.new(mix.outputs[0],nt.nodes['Principled BSDF'].inputs['Base Color'])
# Condensation beads and coffee froth.
foam=finish('Coffee bubbles',(.38,.17,.048),.19)
water=finish('Condensation',(.94,.97,1),.065,**{'Transmission Weight':.91,'IOR':1.33})
def beads(name,mat,points):
    V,F=uv_sphere(6,9)
    verts=[]; faces=[]
    for c,scale in points:
        k=len(verts)
        verts.extend(V*scale+c)
        faces.extend(tuple(k+j for j in face) for face in F)
    if verts: mesh_obj(name,verts,faces,mat)
drops=[]; bubbles=[]
for i in range(850):
    t=rng.uniform(-3.2,.58)
    z=rng.uniform(.009,.101)
    r=.036+(z-.003)*.005/.109
    d=.00015+.00089*rng.random()**4
    drops.append(((x+r*np.cos(t),y+r*np.sin(t),top+z),(d,d,d*1.28)))
    t=rng.uniform(0,6.28)
    r=.035-rng.exponential(.0013)
    d=rng.uniform(.00018,.00082)
    bubbles.append(((x+r*np.cos(t),y+r*np.sin(t),top+.1003),(d,d,d*.67)))
beads('Sweating glass',water,drops)
beads('Foam',foam,bubbles)

# Find exposed strand surfaces from the settled particle cloud.
from scipy.spatial import cKDTree
tree=cKDTree(SIMX[:,:2])
def exposed(p,r):
    ids=tree.query_ball_point(p[:2],r+.008)
    dz=SIMR[ids]**2-np.sum((SIMX[ids,:2]-p[:2])**2,axis=1)
    return np.max(SIMX[ids,2]+np.sqrt(np.maximum(dz,0))-(dz<0)*.1,initial=.001)
crust=finish('Caramelised garlic',(.20,.056,.009),.39)
grain(crust,1050,.8,.001,[(.32,(.055,.011,.002)),(.66,(.32,.095,.012))])
# Adhere small flecks to upward-facing parts of the stock film.
bits_rng=np.random.default_rng(572)
for mat,count in [(crust,360),(mat_egg,620)]:
    bits=[]
    for px,py in bits_rng.uniform(-.085,.085,(count,2)):
        hit,pos,normal,_=skin.ray_cast((px,py,.055),(0,0,-1))
        if not hit or normal.z<.42 or pos.z<.006: continue
        d=bits_rng.uniform(.00013,.00051)
        bits.append((tuple(pos),(d,.76*d,.52*d)))
    beads('Clinging flecks',mat,bits)

grain(mat_squid,510,.33,.00063,[(.24,(.605,.432,.279)),(.71,(.91,.83,.71))])
grain(mat_gravy,335,.29,.00048,[(.29,(.415,.235,.083)),(.67,(.725,.495,.207))])
# Thin stock clears at the meniscus, revealing the plate at its edge.
nt=mat_gravy.node_tree
base=nt.nodes['Principled BSDF']
z=N(nt,'ShaderNodeSeparateXYZ')
nt.links.new(N(nt,'ShaderNodeNewGeometry').outputs['Position'],z.inputs[0])
density=N(nt,'ShaderNodeMapRange')
density.inputs['From Min'].default_value=.00004
density.inputs['From Max'].default_value=.0022
density.inputs['To Min'].default_value=.25
density.inputs['To Max'].default_value=.95
nt.links.new(z.outputs['Z'],density.inputs[0])
thin=N(nt,'ShaderNodeBsdfTransparent')
thin.inputs[0].default_value=(1,.959,.835,1)
blend=N(nt,'ShaderNodeMixShader')
nt.links.new(density.outputs[0],blend.inputs[0])
nt.links.new(thin.outputs[0],blend.inputs[1])
nt.links.new(base.outputs[0],blend.inputs[2])
nt.links.new(blend.outputs[0],nt.nodes['Material Output'].inputs[0])

# A mix of moist and drier patches breaks up uniform highlights.
def varied_finish(mat,scale,lo,hi):
    nt=mat.node_tree
    bs=nt.nodes['Principled BSDF']
    tex=N(nt,'ShaderNodeTexNoise')
    tex.inputs['Scale'].default_value=scale
    tex.inputs['Detail'].default_value=3
    nt.links.new(N(nt,'ShaderNodeTexCoord').outputs['Object'],tex.inputs[0])
    for name,a,b in [('Roughness',lo,hi),('Coat Roughness',lo*.5,hi*.68)]:
        remap=N(nt,'ShaderNodeMapRange')
        for socket,val in [('From Min',.27),('From Max',.74),('To Min',a),('To Max',b)]:
            remap.inputs[socket].default_value=val
        nt.links.new(tex.outputs['Fac'],remap.inputs[0])
        nt.links.new(remap.outputs[0],bs.inputs[name])
for args in [(mat_prawn,330,.13,.43),(mat_squid,250,.14,.36),
             (mat_sambal,430,.12,.57),(mat_plate,65,.18,.31),
             (mat_lard,530,.37,.72),(mat_egg,475,.28,.59)]:
    varied_finish(*args)
grain(mat_plate,1450,.15,.000075)
grain(mat_lard,820,.85,.0014)
grain(mat_egg,950,.73,.001)
for ob in list(scene.objects):
    if ob.name.startswith(('Prawn','Squid')):
        rough_mods(ob,1,.00094)
# Tear folded ribbons of cooked egg around the upper sides of strands.
for j in range(520):
    pts,rad=(yellow if j%2 else beehoon)[rng.integers(len(yellow if j%2 else beehoon))]
    k=rng.integers(1,len(pts)-1)
    p=pts[k]
    if p[2]+.003<exposed(p,.001): continue
    tangent=pts[k+1]-pts[k-1]
    tangent/=np.linalg.norm(tangent)
    normal=np.cross(tangent,[0,0,1])
    normal/=np.linalg.norm(normal)
    up=np.cross(normal,tangent)
    verts=[]; faces=[]
    for a in range(10):
        w=rng.uniform(.75,1.25)
        for b in range(7):
            t=(b-3)*.53*w+.25
            h=(.0022 if j%2 else .00145)+rng.normal(0,.00035)
            verts.append(p+tangent*((a-4.5)*.001+rng.normal(0,.00031))+h*(normal*np.sin(t)+up*np.cos(t)))
            q=a*7+b
            if a*b: faces.append((q-8,q-7,q,q-1))
    o=mesh_obj('Egg folds',verts,faces,mat_egg)
    o.modifiers.new('Thickness','SOLIDIFY').thickness=.00055
    subsurf(o)
# Wok residue, soft curds and dark fried pork crackling.
for j in range(850):
    t=rng.uniform(0,6.28)
    r=rng.uniform(.018,.091)
    xy=MC+r*np.array([np.cos(t),np.sin(t)])
    if j<39: xy=np.array([-.058,.033])+rng.normal(0,.009,2)
    z=exposed(xy,.001)
    ix,iy=np.rint((xy-fine_ax[0])/pitch).astype(int)
    z=max(z,gz[ix,iy])
    if j<39:
        d=rng.uniform(.0029,.0055)
        mat=crust
    else:
        d=.00038+.0017*rng.random()**2
        mat=mat_egg if j%3 else crust
    ob=link(bpy.data.objects.new('Fried bits',blob_mesh('Fried bits',mat,(d,d*.77,d*.61),.37,cube=j<39)))
    ob.location=(*xy,z+.14*d)
    ob.rotation_euler=rng.uniform(-.6,.6,3)
    if j<39: rough_mods(ob,2,.0034)
# Broken chilli seeds and flakes on the paste.
seeds=finish('Chilli seeds',(.83,.45,.10),.29)
flakes=finish('Chilli skin',(.42,.026,.003),.28)
obj=samb.evaluated_get(bpy.context.evaluated_depsgraph_get())
for j in range(110):
    t=rng.uniform(0,6.283)
    r=np.sqrt(rng.uniform(.02,1.))
    p=Vector((r*.019*np.cos(t),r*.016*np.sin(t),.025))
    hit,pos,norm,_=obj.ray_cast(p,Vector((0,0,-1)))
    if hit:
        ob=link(bpy.data.objects.new('Chilli',blob_mesh('Flake',seeds if j%7==0 else flakes,(.00076,.00049,.00024),.24)))
        ob.location=samb.matrix_world@pos
        ob.rotation_euler=(samb.rotation_euler.to_quaternion()@norm.to_track_quat('Z','Y')@Quaternion((0,0,1),t)).to_euler()
# Condensed stock and oil along the wet margin.
spots=[]
for j in range(260):
    t=rng.uniform(0,6.28)
    r=rng.uniform(.066,.095)
    xx,yy=MC+r*np.array([np.cos(t),np.sin(t)])
    ix,iy=np.round((np.array([xx,yy])-fine_ax[0])/(fine_ax[1]-fine_ax[0])).astype(int)
    if sm[ix,iy]>.00054 and gz[ix,iy]<.005:
        d=rng.uniform(.00025,.00125)
        spots.append(((xx,yy,gz[ix,iy]),(d,d,.23*d)))
beads('Oil beads',mat_oil,spots)
# Fine suspended egg and toasted garlic at the sauce surface.
fleck_rng=np.random.default_rng(888)
for material,n in [(mat_egg,940),(crust,470)]:
    bits=[]
    for ix,iy in fleck_rng.integers(95,len(fine_ax)-95,size=(n,2)):
        if sm[ix,iy]<.00055 or gz[ix,iy]<.0003: continue
        size=fleck_rng.uniform(.00016,.00077)
        bits.append(((fine_ax[ix],fine_ax[iy],gz[ix,iy]-.12*size),
                     (size,.68*size,.4*size)))
    beads('Stock flecks',material,bits)

pip=finish('Pip',(.84,.73,.39),.21)
for t,r in [(1.54,.005),(-1.24,.006),(-.57,.0048),(2.96,.006)]:
    v,f=uv_sphere()
    v[:,1:]*=(1+.27*v[:,0,None])
    o=mesh_obj('Calamansi seed',v*(.0023,.00105,.00073),f,pip)
    o.parent=lime
    o.location=(r*np.cos(t),r*np.sin(t),.00068)
    o.rotation_euler.z=t
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.13, 0.16, 0.19, 1)


def area(name, loc, size, power, color, target=(0, 0, 0.01)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.shape = "RECTANGLE"
    ld.size, ld.size_y = size
    ld.energy = power
    ld.color = color
    ob = link(bpy.data.objects.new(name, ld))
    ob.location = loc
    ob.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return ob


# Open-sided dining hall, cool diffuse daylight and narrow overhead lamps.
area("Open aisle",(-2.35,1.22,1.12),(1.5,1.25),285,(.83,.94,1.0))
area("Ceiling strip A",(-.40,.36,2.12),(1.2,.085),76,(.94,1.,.97))
area("Ceiling strip B",(.68,-.90,2.12),(1.2,.085),31,(.94,1.,.97))
area("Stall lightbox",(1.9,.67,.82),(1.8,.36),73,(1.,.79,.56))
area("Opposite aisle",(-1.35,-1.05,.60),(1.85,1.2),16,(.91,.96,1.))
area("Far counter",(-.50,1.40,1.92),(1.18,.082),67,(1.,.96,.86))

cam_d = bpy.data.cameras.new("Cam")
cam = link(bpy.data.objects.new("Cam", cam_d))
scene.camera = cam
VIEWS = {
    "low": dict(target=(0,-.026,.018),az=-83,el=24,dist=.40,lens=83,fstop=14,focus=(-.01,-.042,.023)),
    "hero": dict(target=(0.011, 0.026, 0.012), az=-77, el=48, dist=0.61, lens=56, fstop=10, focus=(0, -0.006, 0.022)),
    "close": dict(target=(0.0, -0.01, 0.018), az=-70, el=37, dist=0.50, lens=72, fstop=12, focus=(0.0, -0.03, 0.03)),
    "top": dict(target=(0.012, 0.0, 0.0), az=-90, el=88, dist=0.60, lens=60, fstop=11, focus=(0, 0, 0.02)),
}
vw = VIEWS[CAM]
tgt = Vector(vw["target"])
az, el = math.radians(vw["az"]), math.radians(vw["el"])
cam.location = tgt + vw["dist"] * Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))
cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
cam_d.lens = vw["lens"]
cam_d.dof.use_dof = True
cam_d.dof.focus_distance = (Vector(vw["focus"]) - cam.location).length
cam_d.dof.aperture_fstop = vw["fstop"]

scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    scene.cycles.device = "GPU"
except Exception as e:
    print("GPU unavailable:", e)
scene.cycles.transparent_max_bounces = 9
scene.cycles.samples = SAMPLES
scene.cycles.use_denoising = True
scene.cycles.max_bounces = 10
scene.cycles.transmission_bounces = 8
scene.render.resolution_x = RES
scene.render.resolution_y = int(RES * 0.75)
scene.render.filepath = OUT
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "AgX"
scene.view_settings.exposure = float(os.environ.get("EXPOSURE", "-0.28"))
try:
    scene.view_settings.look = os.environ.get("LOOK", "AgX - Punchy")
except Exception:
    try:
        scene.view_settings.look = "Medium High Contrast"
    except Exception as e:
        print("look:", e)

lime.scale=(1,.936,1)
rough_mods(lime,1,.00062)
grain(mat_prawn,750,.39,.00041)
grain(mat_lard,790,.89,.0016,[(.31,(.11,.022,.003)),(.68,(.52,.206,.047))])
# Juice vesicles protrude above the cut pulp, with a broken radial grain.
juice=finish("Calamansi juice",(.89,.50,.055),.17,**{"Transmission Weight":.39,"IOR":1.36,"Subsurface Weight":.19,"Subsurface Scale":.0006})
parts=[];faces=[]
unit,polys=uv_sphere(6,9)
for j in range(320):
    theta=rng.uniform(0,2*np.pi)
    r=np.sqrt(rng.uniform(.002**2,.0127**2))
    if abs(np.sin(4.5*(theta+.4)))<.18:continue
    v=unit*rng.uniform([.00054,.00016,.00014],[.00155,.00042,.00051])
    v[:,0]+=r
    v[:,2]+=rng.uniform(-.0001,.00019)
    rot=Matrix.Rotation(theta,3,'Z')
    faces.extend([tuple(i+len(parts) for i in f) for f in polys])
    parts.extend(v@np.array(rot).T)
pulp=mesh_obj('Citrus vesicles',parts,faces,juice)
pulp.parent=lime
# Coarse fried edges, with small lobes on the exposed faces.
for o in [o for o in scene.objects if o.name.startswith('Fried bits')][:39]:
    for j in range(4):
        v=rng.choice(list(range(len(o.data.vertices))))
        q=o.data.vertices[v].co
        d=rng.uniform(.00065,.00186)
        crumb=link(bpy.data.objects.new('Crisp edge',blob_mesh('Fried edge',crust,(d,.79*d,.8*d),.39)))
        crumb.parent=o
        crumb.location=q*.76
        rough_mods(crumb,1,.0009)
print("PILE TOP" , SIMX[:, 2].max())
if os.environ.get("NORENDER"):
    raise SystemExit
if SAVE_BLEND:
    bpy.ops.wm.save_as_mainfile(filepath=os.path.splitext(OUT)[0] + ".blend")
bpy.ops.render.render(write_still=True)
print("DONE", OUT)
