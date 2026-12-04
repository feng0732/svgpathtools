import sys
sys.path.insert(0, '/tmp/smooth-analysis/stubs')
sys.path.insert(0, '/srv/fb2/feng0732/taskwork/venv-388/lib/python3.12/site-packages')
sys.path.insert(0, '/srv/fb2/feng0732/0382-svgpathtools-4-5831c29b')
import numpy as np
from svgpathtools import Line, CubicBezier
from svgpathtools.smoothing import smoothed_joint

# try several degenerate endpoint configs to find one where rational_limit raises
configs = [
    CubicBezier(0j, 0j, 0j, 5+5j),                 # d'(0)=0, d''(0)=0
    CubicBezier(0j, 0j, -5+0j, -10+0j),            # reversal along x
    CubicBezier(0j, 0j, 0+5j, 0-5j),               # y reversal
    CubicBezier(0j, 0j, 3+4j, 6+8j),
]
for k, cusp in enumerate(configs):
    try:
        ut = cusp.unit_tangent(0)
        print(f"cfg{k}: unit_tangent(0) exact = {ut}")
    except ValueError as e:
        print(f"cfg{k}: ValueError -> fallback path used; msg head: {str(e)[:60]!r}")
        line = Line(-20+0j, 0j)
        try:
            s0t, elbows, out = smoothed_joint(line, cusp, 3, 1.99)
            e = elbows[0]
            # what tangent did fallback pick vs true one-sided limits?
            v_fb = cusp.unit_tangent(1e-4)
            v_left = line.unit_tangent(1)
            print("   fallback seg1 tangent at 1e-4:", v_fb)
            print("   hullR =", max(abs(bp) for bp in e.bpoints()),
                  " a =", min(1.5, min(line.length(), cusp.length())/20))
            print("   G1 elbow->cusp:", abs(e.unit_tangent(1)-v_fb) < 1e-9)
        except Exception as ex2:
            print("   smoothed_joint raised:", type(ex2).__name__, str(ex2)[:80])
