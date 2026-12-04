import sys
sys.path.insert(0, '/tmp/smooth-analysis/stubs')
sys.path.insert(0, '/srv/fb2/feng0732/taskwork/venv-388/lib/python3.12/site-packages')
sys.path.insert(0, '/srv/fb2/feng0732/0382-svgpathtools-4-5831c29b')
from svgpathtools import Path, Line
from svgpathtools.smoothing import smoothed_joint, smoothed_path

# isolated 90deg joint, mjs=10, L=100
s0, e, s1 = smoothed_joint(Line(-100+0j, 0j), Line(0j, 100j), maxjointsize=10, tightness=1.99)
elbow = e[0]
a = min(5, 100/20)
print("a =", a, " b =", (2-1.99)*a)
print("elbow.length =", elbow.length(), " 2a =", 2*a, " dL =", elbow.length()-2*a)

# the actual square
sq = Path(Line(0+0j, 100+0j), Line(100+0j, 100+100j),
          Line(100+100j, 0+100j), Line(0+100j, 0+0j))
sp = smoothed_path(sq, maxjointsize=10, tightness=1.99, ignore_unfixable_kinks=True)
for seg in sp:
    print(type(seg).__name__, seg.length())
print("total dL:", sp.length()-400)
