"""Analytic cross-checks + Arc/Quadratic behavior in generic curve branch."""
import sys
sys.path.insert(0, '/tmp/smooth-analysis/stubs')
sys.path.insert(0, '/srv/fb2/feng0732/taskwork/venv-388/lib/python3.12/site-packages')
sys.path.insert(0, '/srv/fb2/feng0732/0382-svgpathtools-4-5831c29b')
import numpy as np
from svgpathtools import Path, Line, CubicBezier, Arc, QuadraticBezier
from svgpathtools.smoothing import smoothed_joint, smoothed_path, kinks

print("=== A1: analytic chord bound a*sin(theta/2) vs measured H(old->new) ===", flush=True)
print("n-gon (R=50, mjs=3, t=1.99): edge, a, analytic, measured vertex dist", flush=True)
for n in [5, 8, 12, 20, 50]:
    pts = [complex(50*np.cos(2*np.pi*k/n), 50*np.sin(2*np.pi*k/n)) for k in range(n)]
    edge = abs(pts[1]-pts[0])
    a = min(1.5, edge/20)
    ext = 2*np.pi/n
    analytic = a*np.sin(ext/2)
    p = Path(*[Line(pts[i], pts[(i+1) % n]) for i in range(n)])
    sp = smoothed_path(p, 3, 1.99, ignore_unfixable_kinks=True)
    # measured: min distance from one vertex to densely sampled new path
    ts = np.linspace(0, 1, 4001)
    samp = []
    for s in sp:
        z = s.points(ts)
        samp.append(np.column_stack([z.real, z.imag]))
    S = np.vstack(samp)
    v = pts[0]
    measured = np.hypot(S[:, 0]-v.real, S[:, 1]-v.imag).min()
    print(f"n={n:3d} edge={edge:8.4f} a={a:.5f} analytic={analytic:.6f} measured={measured:.6f}", flush=True)

print("\n=== A2: Arc enters generic curve branch (not Line) ===", flush=True)
arc = Arc(0+10j, 10+10j, 0, 0, 1, 10+0j)
line = Line(-10+0j, 0+10j)
try:
    s0t, elbows, s1t = smoothed_joint(line, arc, 3, 1.99)
    types = [type(s).__name__ for s in [s0t]+elbows+[s1t]]
    print("output segment types:", types, flush=True)
    print("arc trimmed in place? s1t is Arc:", isinstance(s1t, Arc), flush=True)
    # G1 across chain
    chain = [s0t]+elbows+[s1t]
    bad = sum(1 for x, y in zip(chain[:-1], chain[1:])
              if abs(x.unit_tangent(1)-y.unit_tangent(0)) > 1e-8)
    print("G1 breaks:", bad, flush=True)
except Exception as ex:
    print("raised:", type(ex).__name__, str(ex)[:150], flush=True)

print("\n=== A3: Quadratic in generic branch ===", flush=True)
quad = QuadraticBezier(0j, 5+10j, 10+0j)
line = Line(-10+0j, 0j)
try:
    s0t, elbows, s1t = smoothed_joint(line, quad, 3, 1.99)
    types = [type(s).__name__ for s in [s0t]+elbows+[s1t]]
    print("output segment types:", types, flush=True)
    chain = [s0t]+elbows+[s1t]
    bad = sum(1 for x, y in zip(chain[:-1], chain[1:])
              if abs(x.unit_tangent(1)-y.unit_tangent(0)) > 1e-8)
    print("G1 breaks:", bad, flush=True)
except Exception as ex:
    print("raised:", type(ex).__name__, str(ex)[:150], flush=True)

print("\n=== A4: open path endpoints never move ===", flush=True)
p = Path(Line(0+0j, 10+0j), Line(10+0j, 10+10j), Line(10+10j, 0+10j))
sp = smoothed_path(p, 3, 1.99, ignore_unfixable_kinks=True)
print("start preserved:", sp.start == p.start, " end preserved:", sp.end == p.end, flush=True)

print("\n=== A5: kink spacing vs a: adjacent joints on a short shared segment ===", flush=True)
# two kinks separated by segment of length d; each can claim up to min(1.5, d/20) -> total <= d/10
for d in [100, 20, 10, 3, 1]:
    p = Path(Line(0+0j, d+0j), Line(d+0j, d+100j), Line(d+100j, 2*d+100j))
    sp = smoothed_path(p, 3, 1.99, ignore_unfixable_kinks=True)
    # find remaining middle straight-ish portion length
    print(f"d={d:6.2f}: output segs={len(sp)}, continuous="
          f"{all(sp[i].end==sp[i+1].start for i in range(len(sp)-1))}", flush=True)
print("DONE-A", flush=True)
