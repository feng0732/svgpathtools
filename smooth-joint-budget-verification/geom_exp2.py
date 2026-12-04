"""Geometric verification for svgpathtools smoothing (vectorized, numpy only)."""
import sys
sys.path.insert(0, '/tmp/smooth-analysis/stubs')
sys.path.insert(0, '/srv/fb2/feng0732/taskwork/venv-388/lib/python3.12/site-packages')
sys.path.insert(0, '/srv/fb2/feng0732/0382-svgpathtools-4-5831c29b')

import numpy as np
from svgpathtools import Path, Line, CubicBezier, parse_path
from svgpathtools.smoothing import smoothed_joint, smoothed_path, kinks, is_differentiable
from svgpathtools.path import _quad_available

print("scipy quad available:", _quad_available, flush=True)
np.random.seed(42)


def seg_array(seg, n=4001):
    ts = np.linspace(0, 1, n)
    pts = seg.points(ts) if hasattr(seg, 'points') else np.array([seg.point(t) for t in ts])
    return np.column_stack([pts.real, pts.imag])


def path_array(path, per=2001):
    return np.vstack([seg_array(s, per) for s in path])


def min_dist_to_set(pts, ref, chunk=4096):
    out = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        block = pts[i:i+chunk]
        d = np.hypot(ref[:, 0][None, :]-block[:, 0][:, None],
                     ref[:, 1][None, :]-block[:, 1][:, None])
        out[i:i+chunk] = d.min(axis=1)
    return out


def hausdorff_both(p_old, p_new, per=2001):
    old = path_array(p_old, per)
    new = path_array(p_new, per)
    h_new_old = min_dist_to_set(new, old).max()
    h_old_new = min_dist_to_set(old, new).max()
    return h_new_old, h_old_new


def dist_point_to_rays(pt, q, v, w):
    d = pt - q
    t = max(-(d.real*v.real + d.imag*v.imag), 0.0)
    s = max(d.real*w.real + d.imag*w.imag, 0.0)
    return min(abs(pt-(q-t*v)), abs(pt-(q+s*w)))


# E1 -----------------------------------------------------------------------
print("\n=== E1: Line-Line joint. mjs=3 -> a<=1.5, tightness=1.99, L=100 ===", flush=True)
print("ang   a      b        max|p-q|   d(elbow,rays)  d(q,new)   hullR    "
      "G1  |c'(0)|/L'   dL", flush=True)
for ang in [10, 30, 45, 60, 90, 120, 150, 170, 179]:
    th = np.radians(ang)
    q = 0j; v = 1+0j; w = np.cos(th)+1j*np.sin(th)
    seg0, seg1 = Line(q-100*v, q), Line(q, q+100*w)
    s0t, elbows, s1t = smoothed_joint(seg0, seg1, 3, 1.99)
    e = elbows[0]
    a = min(1.5, 100/20); b = 0.01*a
    A = seg_array(e, 20001)
    dev_q = np.hypot(A[:, 0], A[:, 1]).max()
    dev_rays = max(dist_point_to_rays(complex(x, y), q, v, w) for x, y in A)
    q_to_new = np.hypot(A[:, 0], A[:, 1]).min()
    hull_R = max(abs(bp-q) for bp in e.bpoints())
    g1 = (abs(s0t.unit_tangent(1)-e.unit_tangent(0)) < 1e-9 and
          abs(e.unit_tangent(1)-s1t.unit_tangent(0)) < 1e-9)
    ratio = abs(e.derivative(0))/abs(s0t.derivative())
    print(f"{ang:3d} {a:6.3f} {b:7.5f} {dev_q:10.6f} {dev_rays:14.6f} "
          f"{q_to_new:10.6f} {hull_R:8.5f} {str(g1):5s} {ratio:13.2e} "
          f"{e.length()-2*a:+.6f}", flush=True)

# E2 -----------------------------------------------------------------------
print("\n=== E2: 90-deg Line-Line, vary tightness (a=1.5) ===", flush=True)
print("tight b/a   max|p-q|   d(elbow,rays)  d(q,new)   hullR       dL", flush=True)
for tn in [0.01, 0.5, 1.0, 1.5, 1.9, 1.99]:
    q = 0j; v = 1+0j; w = 1j
    seg0, seg1 = Line(-100+0j, q), Line(q, 100j)
    s0t, elbows, s1t = smoothed_joint(seg0, seg1, 3, tn)
    e = elbows[0]; a = 1.5
    A = seg_array(e, 20001)
    dev_q = np.hypot(A[:, 0], A[:, 1]).max()
    dev_rays = max(dist_point_to_rays(complex(x, y), q, v, w) for x, y in A)
    q_to_new = np.hypot(A[:, 0], A[:, 1]).min()
    hull_R = max(abs(bp-q) for bp in e.bpoints())
    print(f"{tn:5.2f} {(2-tn):5.3f} {dev_q:10.6f} {dev_rays:14.6f} {q_to_new:10.6f} "
          f"{hull_R:8.5f} {e.length()-2*a:+.6f}", flush=True)

# E3 -----------------------------------------------------------------------
print("\n=== E3: short segments shrink a ===", flush=True)
for L in [100, 20, 10, 3, 1, 0.3]:
    seg0, seg1 = Line(-L+0j, 0j), Line(0j, L*1j)
    s0t, elbows, s1t = smoothed_joint(seg0, seg1, 3, 1.99)
    a_actual = abs(elbows[0].start)
    print(f"L={L:6.2f} a_expected={min(1.5, L/20):7.4f} a_actual={a_actual:7.4f} "
          f"trimmed0 len={abs(s0t.end-s0t.start):8.4f}", flush=True)

# E4 -----------------------------------------------------------------------
print("\n=== E4: Line -> Cubic (q retained as elbow end) ===", flush=True)
q = 0j; w = 1j
seg0 = Line(-100+0j, q)
seg1 = CubicBezier(q, 10*w, 20+30j, 40+40j)
for tn in [1.99, 1.0, 0.01]:
    s0t, elbows, out1 = smoothed_joint(seg0, seg1, 3, tn)
    e = elbows[0]
    hull_R = max(abs(bp-q) for bp in e.bpoints())
    g1e = abs(e.unit_tangent(1)-seg1.unit_tangent(0)) < 1e-9
    print(f"tightness={tn:5.2f}: elbow.end==q:{e.end==q} seg1 unchanged:{out1==seg1} "
          f"hullR={hull_R:.5f} (a=1.5, ratio {hull_R/1.5:.4f}) G1@end:{g1e}", flush=True)

# E5 -----------------------------------------------------------------------
print("\n=== E5: Cubic -> Cubic recursive branch ===", flush=True)
seg0 = CubicBezier(-40+0j, -30+10j, -10-5j, 0j)
seg1 = CubicBezier(0j, 10j, 20+30j, 40+40j)
L0, L1 = seg0.length(), seg1.length()
a = min(1.5, min(L0, L1)/20)
s0t, elbow_segs, s1t = smoothed_joint(seg0, seg1, 3, 1.99)
print(f"L0={L0:.4f} L1={L1:.4f} a={a:.5f}", flush=True)
print(f"trim seg0={L0-s0t.length():.6f} (a/2={a/2:.6f}); trim seg1={L1-s1t.length():.6f}", flush=True)
all_bp = [bp for s in elbow_segs for bp in s.bpoints()]
print(f"elbow segs={len(elbow_segs)} max|bp-q|={max(abs(bp) for bp in all_bp):.5f}", flush=True)
chain = [s0t]+elbow_segs+[s1t]
bad = sum(1 for x, y in zip(chain[:-1], chain[1:])
          if abs(x.unit_tangent(1)-y.unit_tangent(0)) > 1e-8)
print("G1 breaks in chain:", bad, flush=True)

# E6 -----------------------------------------------------------------------
print("\n=== E6: polygon paths, two-sided Hausdorff vs mjs ===", flush=True)
def polygon(pts):
    return Path(*[Line(pts[i], pts[(i+1) % len(pts)]) for i in range(len(pts))])

for n, mjs in [(5, 3), (8, 3), (20, 3), (50, 1.0)]:
    pts = [complex(50*np.cos(2*np.pi*k/n), 50*np.sin(2*np.pi*k/n)) for k in range(n)]
    p = polygon(pts)
    sp = smoothed_path(p, maxjointsize=mjs, tightness=1.99, ignore_unfixable_kinks=True)
    h_no, h_on = hausdorff_both(p, sp, per=1001)
    print(f"n={n:3d} mjs={mjs}: segs {len(p)}->{len(sp)} H(new->old)={h_no:.6f} "
          f"(mjs/2={mjs/2}) H(old->new)={h_on:.6f} dLen={sp.length()-p.length():+.5f} "
          f"diffable={is_differentiable(sp)}", flush=True)

# E7 -----------------------------------------------------------------------
print("\n=== E7: dense kinks, /20 shrinkage and continuity ===", flush=True)
for R, n in [(10, 5), (10, 20), (10, 80), (2, 40)]:
    pts = [complex(R*np.cos(2*np.pi*k/n), R*np.sin(2*np.pi*k/n)) for k in range(n)]
    p = polygon(pts)
    edge = abs(pts[1]-pts[0])
    sp = smoothed_path(p, 3, 1.99, ignore_unfixable_kinks=True)
    cont = all(sp[i].end == sp[i+1].start for i in range(len(sp)-1))
    print(f"R={R:4.1f} n={n:3d} edge={edge:7.4f} a={min(1.5, edge/20):.5f} "
          f"2a/edge={2*min(1.5,edge/20)/edge:.4f} continuous={cont} segs={len(sp)}", flush=True)

# E8 -----------------------------------------------------------------------
print("\n=== E8: 180-deg reversal retained as kink ===", flush=True)
p = Path(Line(0+0j, 10+0j), Line(10+0j, 5+0j), Line(5+0j, 5+10j))
print("kinks before:", kinks(p), flush=True)
sp = smoothed_path(p, 3, 1.99, ignore_unfixable_kinks=True)
print(f"segs {len(p)}->{len(sp)} kinks after: {kinks(sp)}", flush=True)
sp._calc_lengths()
T = sp._lengths[0]
print("Path.curvature at retained kink =", sp.curvature(T), flush=True)

# E9 -----------------------------------------------------------------------
print("\n=== E9: square: length/area/export under various mjs ===", flush=True)
sq = Path(Line(0+0j, 100+0j), Line(100+0j, 100+100j),
          Line(100+100j, 0+100j), Line(0+100j, 0+0j))
for mjs in [3, 10, 30]:
    sp = smoothed_path(sq, maxjointsize=mjs, tightness=1.99, ignore_unfixable_kinks=True)
    print(f"mjs={mjs:3d}: len {sq.length():.6f}->{sp.length():.6f} "
          f"(d={sp.length()-sq.length():+.6f}) area {sq.area():.6f}->{sp.area():.6f} "
          f"(d={sp.area()-sq.area():+.6f}) segs={len(sp)}", flush=True)
sp = smoothed_path(sq, 3, 1.99, ignore_unfixable_kinks=True)
d = sp.d()
back = parse_path(d)
print("d() round-trip equal:", back == sp, flush=True)
print("d-string head:", d[:150], flush=True)

# E10: zero-derivative cusp fallback --------------------------------------
print("\n=== E10: cubic with vanishing endpoint derivative (fallback tangent) ===", flush=True)
# cusp: control1 == start makes derivative at 0 = 0
cusp = CubicBezier(0j, 0j, 10+10j, 20+0j)
try:
    ut = cusp.unit_tangent(0)
    print("unit_tangent(0) =", ut, flush=True)
except ValueError as ex:
    print("unit_tangent raised ValueError:", str(ex)[:80], flush=True)
seg0 = Line(-20+0j, 0j)
try:
    s0t, elbows, out1 = smoothed_joint(seg0, cusp, 3, 1.99)
    e = elbows[0]
    print("smoothed_joint used fallback; hullR =",
          max(abs(bp) for bp in e.bpoints()), flush=True)
except Exception as ex:
    print("smoothed_joint raised:", type(ex).__name__, str(ex)[:100], flush=True)
print("ALL DONE", flush=True)
