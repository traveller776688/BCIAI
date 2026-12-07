#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v21 进度即时配对分析: 读取 done-cache, 输出各臂均值与配对 Δ (跨文件亦可用)."""
import json
import sys

import numpy as np

PATH = "results/eeg_v21_irno_refinement_results.json"
d = json.load(open(PATH, encoding="utf-8"))
print(f"configs done: {len(d)}")
for arm in ("base", "irno", "irno-res", "irno-traj"):
    ks = sorted([k for k in d if k.startswith(f"v21_{arm}_s")],
                key=lambda k: (int(k.split("seed")[1].split("_")[0]),
                               int(k.split("_s")[1].split("_")[0])))
    if not ks:
        continue
    a = np.array([d[k]["acc"] * 100 for k in ks])
    seeds = sorted({k.split("seed")[1].split("_")[0] for k in ks})
    print(f"{arm:<9} n={len(a):2d}  acc={a.mean():.2f} ± {a.std(ddof=1):.2f}  "
          f"seeds={','.join(seeds)}")
kb = [k for k in d if k.startswith("v21_base_s")]
ki = [k for k in d if k.startswith("v21_irno_s")]
pairs = [(k.replace("base", "irno"), k) for k in kb
         if k.replace("base", "irno") in d]
deltas = np.array([d[ik]["acc"] - d[bk]["acc"] for ik, bk in pairs]) * 100
if len(deltas):
    print(f"paired n={len(deltas)}  Δ(irno−base) = {deltas.mean():+.2f} pts  "
          f"({deltas.std(ddof=1):.2f})  base胜/irno胜/平 = "
          f"{sum(deltas < 0)}/{sum(deltas > 0)}/{sum(deltas == 0)}")
    # 只按种子 42 看 (若 123/789 未开跑则仅 42)
    for sd in sorted({k.split("seed")[1].split("_")[0] for k, _ in pairs}):
        sub = np.array([x for ik, x in
                        zip([ik for ik, bk in pairs], deltas)
                        if ik.endswith(f"seed{sd}_mutual")])
        print(f"  seed {sd}: n={len(sub)}  Δ={sub.mean():+.2f} pts")
sys.exit(0)
