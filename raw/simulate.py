import math, os, sys, time
import numpy as np
from scipy.spatial import cKDTree
from scipy import ndimage

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sim_cache.npz")
QUICK = os.environ.get("QUICK") == "1"
rng = np.random.default_rng(11)
MC = np.array([-0.006, 0.0])
LR = 0.0155
LIME = np.array([0.071, 0.036, LR])
SAMBAL = np.array([0.068, -0.044])
STATIC = [(LIME, LR), (np.array([SAMBAL[0], SAMBAL[1], -0.0135]), 0.0225)]
YELLOW, BEEHOON, SPROUT, CHIVE, PRAWN, SQUID, PORK, EGG, LARD, CURD, CRUMB = range(11)
DENSITY = {YELLOW: 1100, BEEHOON: 1050, SPROUT: 950, CHIVE: 900, PRAWN: 1080, SQUID: 1050, PORK: 1050,
           EGG: 1030, LARD: 600, CURD: 1030, CRUMB: 500}
BEND = {YELLOW: 0.5, BEEHOON: 0.25, SPROUT: 0.8, CHIVE: 0.6}
MASS_EXP = 0.35
COHESION_GAP = 0.0006
COHESION = 0.12
FRICTION = 0.5
SAUCE_MU = 0.18
SAUCE_RHO = 1030.0
SAUCE_GAMMA = 0.05
SAUCE_THETA = math.radians(50)
SAUCE_VOLUME = 27e-6
SAUCE_TIME = 25.0


def plate_top(r):
    u = np.clip((r - 0.097) / 0.041, 0, 1)
    return 0.023 * (u * u * (3 - 2 * u)) ** 0.9


def walk(length, ds, start, heading, ksig, kdecay, R, rho_min):
    n = max(3, int(length / ds))
    pts = np.zeros((n, 2))
    p = np.array(start, float)
    phi, k = heading, 0.0
    turning, off = False, 0.0
    maxturn = ds / rho_min
    for i in range(n):
        pts[i] = p
        k = k * (1 - kdecay) + rng.normal(0, ksig)
        d = p - MC
        if np.hypot(*d) > R and not turning:
            turning, off = True, rng.uniform(-0.8, 0.8)
        if turning:
            diff = (math.atan2(-d[1], -d[0]) + off - phi + math.pi) % (2 * math.pi) - math.pi
            phi += float(np.clip(diff, -maxturn, maxturn))
            if abs(diff) < 0.4:
                turning = False
        phi += k * ds
        p = p + ds * np.array([math.cos(phi), math.sin(phi)])
    return pts


def rand_xy(R):
    a = rng.uniform(0, 2 * np.pi)
    return MC + R * math.sqrt(rng.uniform()) * np.array([math.cos(a), math.sin(a)])


def rand_rot():
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def rot_z(a):
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


class World:
    def __init__(s):
        s.X = np.zeros((0, 3))
        s.P = np.zeros((0, 3))
        s.rad = np.zeros(0)
        s.w = np.zeros(0)
        s.sid = np.zeros(0, int)
        s.k = np.zeros(0, int)
        s.kind = np.zeros(0, int)
        s.rigid = np.zeros(0, bool)
        s.dist = [np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0)]
        s.groups = []
        s.strands = []
        s.singles = []
        s.nsid = 0

    def _add(s, X, rad, kind, rigid, mass):
        n0 = len(s.X)
        n = len(X)
        s.w = np.concatenate([s.w, 1.0 / np.broadcast_to(mass, n)])
        s.X = np.vstack([s.X, X])
        s.P = np.vstack([s.P, X])
        s.rad = np.concatenate([s.rad, np.broadcast_to(rad, n)])
        s.sid = np.concatenate([s.sid, np.full(n, s.nsid)])
        s.k = np.concatenate([s.k, np.arange(n)])
        s.kind = np.concatenate([s.kind, np.full(n, kind)])
        s.rigid = np.concatenate([s.rigid, np.full(n, rigid)])
        s.nsid += 1
        return np.arange(n0, n0 + n)

    def _con(s, i, j, rest, stiff):
        for a, v in zip(s.dist, (i, j, rest, stiff)):
            pass
        s.dist[0] = np.concatenate([s.dist[0], i])
        s.dist[1] = np.concatenate([s.dist[1], j])
        s.dist[2] = np.concatenate([s.dist[2], rest])
        s.dist[3] = np.concatenate([s.dist[3], stiff])

    def strand(s, kind, path3, r, bend, radii=None):
        seg = np.linalg.norm(np.diff(path3, axis=0), axis=1)
        rr = np.broadcast_to(r if radii is None else radii, len(path3))
        idx = s._add(path3, rr, kind, False, DENSITY[kind] * np.pi * rr ** 2 * seg.mean())
        s._con(idx[:-1], idx[1:], seg, np.ones(len(seg)))
        if len(idx) > 2:
            s._con(idx[:-2], idx[2:], seg[:-1] + seg[1:], np.full(len(idx) - 2, bend))
        if len(idx) > 4:
            s._con(idx[:-4], idx[4:], seg[:-3] + seg[1:-2] + seg[2:-1] + seg[3:], np.full(len(idx) - 4, bend))
        s.strands.append((kind, idx))

    def body(s, kind, local, radii, scale, pos, R0, meta=0.0):
        rest = local * scale
        fill = 0.5 if kind == PRAWN else 1.0
        idx = s._add(pos + rest @ R0.T, radii * scale, kind, True,
                     DENSITY[kind] * fill * 4 / 3 * np.pi * (radii * scale) ** 3)
        s.groups.append(dict(kind=kind, idx=idx, rest=rest, c0=rest.mean(0), scale=scale, meta=meta,
                             R=R0.copy(), c=(pos + rest @ R0.T).mean(0)))

    def single(s, kind, pos, r):
        idx = s._add(np.array([pos]), r, kind, True, DENSITY[kind] * 4 / 3 * np.pi * r ** 3)
        s.singles.append((kind, idx[0], r))

    def top(s):
        return float(s.X[:, 2].max()) if len(s.X) else 0.0

    def build_colors(s):
        i, j = s.dist[0], s.dist[1]
        span = j - i
        s.colors = []
        for sp in np.unique(span):
            m = span == sp
            for c in range(2):
                mm = m & (((s.k[i] // sp) % 2) == c)
                if mm.any():
                    s.colors.append(np.nonzero(mm)[0])

    def find_pairs(s, margin):
        X, rad = s.X, s.rad
        small = rad <= 0.0021
        si = np.nonzero(small)[0]
        bi = np.nonzero(~small)[0]
        out_i, out_j = [], []
        if len(si) > 1:
            tree = cKDTree(X[si])
            pr = tree.query_pairs(2 * 0.0021 + margin, output_type="ndarray")
            out_i.append(si[pr[:, 0]])
            out_j.append(si[pr[:, 1]])
        if len(bi):
            tree = cKDTree(X)
            lists = tree.query_ball_point(X[bi], rad[bi] + 0.008 + margin)
            a = np.repeat(bi, [len(l) for l in lists])
            b = np.fromiter((v for l in lists for v in l), int, count=len(a))
            keep = small[b] | (b > a)
            out_i.append(a[keep])
            out_j.append(b[keep])
        if not out_i:
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        i = np.concatenate(out_i)
        j = np.concatenate(out_j)
        rs = rad[i] + rad[j]
        d = np.linalg.norm(X[i] - X[j], axis=1)
        same = s.sid[i] == s.sid[j]
        ok = (d < rs + margin) & ~(same & (s.rigid[i] | (np.abs(s.k[i] - s.k[j]) <= 2)))
        return i[ok], j[ok], rs[ok]

    def shape_match(s):
        X = s.X
        for g in s.groups:
            x = X[g["idx"]]
            c = x.mean(0)
            A = (x - c).T @ (g["rest"] - g["c0"])
            U, _, Vt = np.linalg.svd(A)
            if np.linalg.det(U @ Vt) < 0:
                U[:, -1] *= -1
            R = U @ Vt
            X[g["idx"]] = c + (g["rest"] - g["c0"]) @ R.T
            g["R"], g["c"] = R, c

    def step(s, frames, sub=8, damp=0.996, mu=FRICTION, label=""):
        dt = 1 / 60 / sub
        gdt2 = 9.81 * dt * dt
        vmax = 0.5 * dt
        n = len(s.X)
        s.build_colors()
        di, dj, rest, stiff = s.dist
        t0 = time.time()
        pairs = None
        for f in range(frames):
            for q in range(sub):
                X = s.X
                v = (X - s.P) * damp
                v[:, 2] -= gdt2
                sp = np.linalg.norm(v, axis=1)
                over = sp > vmax
                v[over] *= (vmax / sp[over])[:, None]
                s.P = X.copy()
                X += v
                if q % 2 == 0 or pairs is None:
                    pairs = s.find_pairs(0.0012)
                pi, pj, rs = pairs
                for it in range(4):
                    for cm in s.colors:
                        a, b = di[cm], dj[cm]
                        d = X[b] - X[a]
                        L = np.linalg.norm(d, axis=1) + 1e-12
                        c = (0.5 * stiff[cm] * (L - rest[cm]) / L)[:, None] * d
                        X[a] += c
                        X[b] -= c
                    if len(pi):
                        d = X[pj] - X[pi]
                        L = np.linalg.norm(d, axis=1) + 1e-12
                        pen = rs - L
                        m = pen > -COHESION_GAP
                        if m.any():
                            i, j = pi[m], pj[m]
                            nrm = d[m] / L[m, None]
                            pm = pen[m]
                            c = np.where(pm > 0, np.minimum(pm, 0.002), pm * COHESION)[:, None] * nrm
                            rel = (X[j] - s.P[j]) - (X[i] - s.P[i])
                            tng = rel - (rel * nrm).sum(1)[:, None] * nrm
                            dj_ = c - mu * tng
                            wj = (s.w[j] ** MASS_EXP / (s.w[i] ** MASS_EXP + s.w[j] ** MASS_EXP))[:, None]
                            acc = np.zeros((n, 3))
                            for ax in range(3):
                                acc[:, ax] = np.bincount(j, (dj_ * wj)[:, ax], n) - np.bincount(i, (dj_ * (1 - wj))[:, ax], n)
                            cnt = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
                            X += 1.25 * acc / np.maximum(cnt, 1)[:, None]
                    for c0, r0 in STATIC:
                        d = X - c0
                        L = np.linalg.norm(d, axis=1) + 1e-12
                        m = L < r0 + s.rad
                        X[m] += d[m] / L[m, None] * (r0 + s.rad[m] - L[m])[:, None]
                    zmin = plate_top(np.hypot(X[:, 0], X[:, 1])) + s.rad
                    below = X[:, 2] < zmin
                    X[below, 2] = zmin[below]
                    X[below, :2] = s.P[below, :2] + (X[below, :2] - s.P[below, :2]) * 0.5
                    s.shape_match()
            if f % 10 == 0:
                ke = float(np.linalg.norm(s.X - s.P, axis=1).mean() / dt)
                print(f"{label} frame {f}/{frames} n={n} pairs={len(pi)} v={ke:.4f} top={s.top():.3f} t={time.time()-t0:.0f}s",
                      flush=True)


W = World()


def drop_strands(kind, count, z0, zh):
    for _ in range(count):
        if kind == YELLOW:
            r, sp = 0.0019, 0.0036
            p = walk(rng.uniform(0.17, 0.26), sp, rand_xy(0.038), rng.uniform(0, 6.28), 7, 0.07, 0.047, 0.012)
            bend = BEND[kind]
        elif kind == BEEHOON:
            r, sp = 0.0011, 0.0022
            p = walk(rng.uniform(0.12, 0.2), sp, rand_xy(0.040), rng.uniform(0, 6.28), 4.5, 0.03, 0.050, 0.009)
            bend = BEND[kind]
        elif kind == SPROUT:
            r, sp = 0.0018, 0.003
            p = walk(rng.uniform(0.035, 0.055), sp, rand_xy(0.05), rng.uniform(0, 6.28), 5, 0.02, 0.08, 0.02)
            bend = BEND[kind]
        else:
            r, sp = 0.0009, 0.0018
            p = walk(rng.uniform(0.025, 0.04), sp, rand_xy(0.05), rng.uniform(0, 6.28), 3, 0.02, 0.08, 0.02)
            bend = BEND[kind]
        n = len(p)
        z = z0 + rng.uniform(0, zh) + np.arange(n) * sp * rng.choice([-1, 1]) * 0.18
        z = z - min(0.0, z.min() - z0)
        radii = None
        if kind == SPROUT:
            t = np.linspace(0, 1, n)
            radii = r * (1 - 0.6 * np.clip((t - 0.55) / 0.45, 0, 1))
        W.strand(kind, np.column_stack([p, z]), r, bend, radii)


def prawn_local(curl=1.38, n=13):
    t = np.linspace(0.03, 0.97, n)
    ang = t * curl * np.pi
    Rc = 0.012 * (1 + 0.55 * t)
    rad = 0.0088 * (1 - 0.62 * t ** 1.4) * 0.86
    return np.column_stack([Rc * np.cos(ang), Rc * np.sin(ang), np.zeros(n)]), rad


def squid_local(n=14):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([0.0125 * np.cos(a), 0.0125 * np.sin(a), np.zeros(n)]), np.full(n, 0.0031)


def pork_local():
    gx, gy = np.meshgrid(np.linspace(-0.0145, 0.0145, 8), np.linspace(-0.0062, 0.0062, 4))
    return np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]), np.full(gx.size, 0.0021)


def drop_body(kind, xy, z, scale=1.0, flat=True):
    local, radii = {PRAWN: prawn_local, SQUID: squid_local, PORK: pork_local}[kind]()
    R0 = rot_z(rng.uniform(0, 6.28))
    if not flat:
        R0 = rand_rot()
    else:
        tilt = rng.uniform(-0.35, 0.35)
        Rx = np.array([[1, 0, 0], [0, math.cos(tilt), -math.sin(tilt)], [0, math.sin(tilt), math.cos(tilt)]])
        R0 = R0 @ Rx
    W.body(kind, local, radii, scale, np.array([xy[0], xy[1], z]), R0, meta=rng.uniform())


F = 14 if QUICK else 75
S = 0.25 if QUICK else 1.0


def nn(x):
    return max(1, int(round(x * S)))


z0 = 0.012
drop_strands(YELLOW, nn(36), z0, 0.08)
drop_strands(BEEHOON, nn(140), z0, 0.08)
drop_strands(SPROUT, nn(8), z0, 0.07)
W.step(F, label="B1")

z0 = W.top() + 0.008
for _ in range(4):
    drop_body(PORK, rand_xy(0.045), z0 + rng.uniform(0, 0.03))
for _ in range(2):
    drop_body(SQUID, rand_xy(0.045), z0 + rng.uniform(0, 0.03))
for _ in range(nn(15)):
    W.single(EGG, np.append(rand_xy(0.05), z0 + rng.uniform(0, 0.03)), rng.uniform(0.0028, 0.004))
z0 += 0.04
drop_strands(YELLOW, nn(26), z0, 0.07)
drop_strands(BEEHOON, nn(110), z0, 0.07)
drop_strands(SPROUT, nn(8), z0, 0.06)
W.step(F, label="B2")

z0 = W.top() + 0.008
drop_strands(YELLOW, nn(10), z0, 0.035)
drop_strands(BEEHOON, nn(45), z0, 0.035)
z0 += 0.05
PRAWNS = [(-0.030, -0.028, 0.95), (0.020, -0.028, 0.9), (-0.022, 0.022, 0.95), (0.028, 0.022, 0.9), (-0.046, 0.0, 0.9)]
for i, (x, y, sc) in enumerate(PRAWNS):
    drop_body(PRAWN, (x, y), z0 + 0.012 * (i % 3), sc)
for _ in range(nn(25)):
    W.single(EGG, np.append(rand_xy(0.055), z0 + rng.uniform(0, 0.05)), rng.uniform(0.0028, 0.004))
W.step(F, label="B3")

z0 = W.top() + 0.008
drop_strands(YELLOW, nn(4), z0, 0.03)
drop_strands(BEEHOON, nn(20), z0, 0.03)
drop_strands(SPROUT, nn(9), z0, 0.03)
drop_strands(CHIVE, nn(11), z0, 0.03)
LC = MC + np.array([0.004, 0.004])
for i in range(3):
    drop_body(SQUID, rand_xy(0.035), z0 + 0.035 + 0.01 * i)
for _ in range(nn(13)):
    W.single(LARD, np.append(LC + rng.normal(0, 0.012, 2), z0 + 0.035 + rng.uniform(0, 0.04)), rng.uniform(0.0038, 0.0055))
W.step(F, label="B4")

z0 = W.top() + 0.006
for _ in range(nn(90)):
    W.single(CURD, np.append(rand_xy(0.06), z0 + rng.uniform(0, 0.05)), rng.uniform(0.0013, 0.0024))
for i in range(nn(170)):
    xy = LC + rng.normal(0, 0.016, 2) if i < nn(90) else rand_xy(0.06)
    W.single(CRUMB, np.append(xy, z0 + rng.uniform(0, 0.05)), rng.uniform(0.0006, 0.0011))
W.step(F, label="B5")
W.step(20 if QUICK else 70, damp=0.975, label="settle")

_pi, _pj, _rs = W.find_pairs(0.0)
_pen = _rs - np.linalg.norm(W.X[_pi] - W.X[_pj], axis=1)
print(f"contacts={len(_pi)} mean overlap={_pen.mean()/_rs.mean()*100:.1f}% max={_pen.max()*1000:.2f}mm", flush=True)
_d = np.hypot(W.X[:, 0] - MC[0], W.X[:, 1] - MC[1])
print("top by ring (cm):", [round(float(W.X[(_d >= r) & (_d < r + .01), 2].max()) * 100, 1) if ((_d >= r) & (_d < r + .01)).any() else 0
                             for r in np.arange(0, 0.11, 0.01)], flush=True)
for g in W.groups:
    print("body", g["kind"], "z", round(float(g["c"][2]) * 1000, 1), "mm", flush=True)

# ---------------------------------------------------------------- gravy: viscous thin-film flow over the plate
dx = 0.001
L = 0.15
ng = int(2 * L / dx)
ax = (np.arange(ng) + 0.5) * dx - L
GX, GY = np.meshgrid(ax, ax, indexing="ij")
bed = plate_top(np.hypot(GX, GY))
DEPTH = 0.005
low = (W.X[:, 2] - W.rad) < DEPTH
ci = np.clip(((W.X[low, 0] + L) / dx).astype(int), 0, ng - 1)
cj = np.clip(((W.X[low, 1] + L) / dx).astype(int), 0, ng - 1)
vol = np.where(W.rigid[low], 4 / 3 * np.pi * W.rad[low] ** 3, 2 * np.pi * W.rad[low] ** 3)
occ = np.zeros((ng, ng))
np.add.at(occ, (ci, cj), vol)
occ = ndimage.gaussian_filter(occ, 2.0) / (dx * dx * DEPTH)
eps = np.clip(1 - occ, 0.3, 1.0)
for c0, r0 in STATIC:
    eps[np.hypot(GX - c0[0], GY - c0[1]) < 0.015] = 0.3

G = 9.81
H_EQ = 2 * math.sqrt(SAUCE_GAMMA / (SAUCE_RHO * G)) * math.sin(SAUCE_THETA / 2)
KM = SAUCE_RHO * G / (3 * SAUCE_MU)
pour = np.exp(-((GX - MC[0]) ** 2 + (GY - MC[1]) ** 2) / (2 * 0.035 ** 2))
pour[np.hypot(GX - MC[0], GY - MC[1]) > 0.06] = 0
pour /= pour.sum() * dx * dx
h = np.zeros((ng, ng))
POUR_TIME = 1.5
T_END = 4.0 if QUICK else SAUCE_TIME
perm = eps ** 2
t, it = 0.0, 0
print(f"sauce: mu={SAUCE_MU} Pa.s, puddle thickness {H_EQ*1000:.2f} mm", flush=True)
while t < T_END and it < 400000:
    eta = bed + h
    flux_div = np.zeros_like(h)
    mmax = 1e-12
    for axis in (0, 1):
        ea = np.moveaxis(eta, axis, 0)
        ha = np.moveaxis(h, axis, 0)
        pa = np.moveaxis(perm, axis, 0)
        hi = ea[1:] > ea[:-1]
        up = np.where(hi, ha[1:], ha[:-1])
        dn = np.where(hi, ha[:-1], ha[1:])
        M = KM * np.maximum(up - np.where(dn < 0.6 * H_EQ, H_EQ, 0.0), 0) ** 3 * np.minimum(pa[1:], pa[:-1])
        Fx = -M * (ea[1:] - ea[:-1]) / dx
        mmax = max(mmax, float(M.max()))
        dv = np.zeros_like(ea)
        dv[:-1] -= Fx
        dv[1:] += Fx
        flux_div += np.moveaxis(dv, 0, axis)
    dtf = min(0.2 * dx * dx * 0.3 / mmax, 0.02)
    h = np.maximum(h + dtf * flux_div / (eps * dx), 0)
    if t < POUR_TIME:
        h += SAUCE_VOLUME * min(dtf, POUR_TIME - t) / POUR_TIME * pour / eps
    t += dtf
    it += 1
    if it % 5000 == 0:
        wet = h > 1e-4
        print(f"fluid t={t:.2f}s it={it} vol={float((h*eps).sum()*dx*dx)*1e6:.1f}ml area={wet.sum()*dx*dx*1e4:.0f}cm2 hmax={h.max()*1000:.1f}mm",
              flush=True)

np.savez_compressed(
    OUT, X=W.X, rad=W.rad, kind=W.kind,
    strand_kind=np.array([k for k, _ in W.strands]),
    strand_start=np.array([i[0] for _, i in W.strands]), strand_len=np.array([len(i) for _, i in W.strands]),
    body_kind=np.array([g["kind"] for g in W.groups]), body_R=np.array([g["R"] for g in W.groups]),
    body_c=np.array([g["c"] for g in W.groups]), body_c0=np.array([g["c0"] for g in W.groups]),
    body_scale=np.array([g["scale"] for g in W.groups]),
    single_kind=np.array([k for k, _, _ in W.singles]), single_idx=np.array([i for _, i, _ in W.singles]),
    fluid_h=h, fluid_dx=dx, fluid_L=L, MC=MC, LIME=LIME, SAMBAL=SAMBAL)
print("SAVED", OUT, "particles", len(W.X))
