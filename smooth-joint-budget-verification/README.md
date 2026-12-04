# smooth-joint-budget 复算说明

这些脚本用本仓库**未修改的真实库代码**验证 `smooth-joint-budget.md` 中的数值结论。

## 标准复算方式（推荐）

```bash
python3 -m venv .venv
.venv/bin/pip install numpy svgwrite scipy   # scipy 可选；缺失时库自动改用自适应细分
.venv/bin/python -I smooth-joint-budget-verification/geom_exp2.py
.venv/bin/python -I smooth-joint-budget-verification/analytic_exp.py
.venv/bin/python -I smooth-joint-budget-verification/cusp_exp.py
.venv/bin/python -I smooth-joint-budget-verification/check_e9.py
```

脚本内的 `sys.path.insert(0, '<仓库根>')` 指向本仓库的 svgpathtools 源码；
在标准环境（含 svgwrite）下，前置的 stub/numpy 路径即使不存在也会被 Python 忽略，
不影响运行。

## 本次实际运行环境

无 scipy、无 svgwrite 的最小 venv，因此：

- 长度计算走 `path.py` 的 `segment_length` 自适应细分后备路径（`LENGTH_ERROR=1e-12`），
  与 scipy `quad` 路径在该容差下等价；
- 用一个仅含 `Drawing`/`text` 名字的最小 svgwrite stub 满足 `paths2svg.py` 的导入时
  依赖（平滑计算本身不调用 svgwrite）；
- numpy 复用同机另一隔离 venv 的 site-packages（numpy 2.5.5）。

## 文件与报告章节对应

| 脚本 | 输出 | 对应报告内容 |
|---|---|---|
| `geom_exp2.py` | `exp2.out` | E1–E10：凸包圆盘界、tightness 扫描、/20 收缩、曲线分支裁剪、双向 Hausdorff、密边连续性、180° 保留、长度/面积/导出、零切向 |
| `analytic_exp.py` | `analytic.out` | A1–A5：`a·sin(θ/2)` 解析界对照、Arc/Quadratic 分支、端点保持、共享段 |
| `cusp_exp.py` | （stdout） | 零切向点的 `rational_limit` 精确极限行为 |
| `check_e9.py` | （stdout） | `a` 沿连接顺序逐级收缩的逐连接复算 |
