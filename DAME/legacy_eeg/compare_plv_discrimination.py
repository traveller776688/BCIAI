"""compare_plv_discrimination.py — PLV 测度廉价判别 (2026-09-09, 重测链步骤 2)

读取两个 results JSON (v10b_discr_broken = 旧 .broken 测度, v10b_discr_v2 = 新 _v2
测度), 按 fold 键配对输出: 每臂旧/新均值、Δ(点)、配对 t 检验、逐折明细。
判读 (P6 伞条款): |Δ|<1.0 → NEUTRAL; 配对 t 检验 p 作参考。
Δ 决定"数字动不动": |Δ|≥1 且 p<0.05 → 修复后特征质量确实变化, 全量重跑有意义;
NEUTRAL → 特征数值变了但分类价值等价, 历史结论改标签保留即可。
"""
import json, os, sys

import numpy as np
from scipy.stats import ttest_rel

HERE = os.path.dirname(os.path.abspath(__file__))
f_broken = os.path.join(HERE, "results", "eeg_v10b_discr_broken_results.json")
f_v2 = os.path.join(HERE, "results", "eeg_v10b_discr_v2_results.json")

for f in (f_broken, f_v2):
    if not os.path.exists(f):
        sys.exit(f"[compare] 缺少 {f} — 两个判别 run 跑完后再执行")

d1 = json.load(open(f_broken, encoding="utf-8"))
d2 = json.load(open(f_v2, encoding="utf-8"))

trained = sorted({k.split("|")[0] for k in d1
                  if "|" in k and k.split("|")[0] not in ("marginal", "persist")})
print("=" * 80)
print("PLV 测度判别: 旧 .broken (0/π 符号一致性) vs 新 _v2 (真锁相) — 同折同种子配对")
print("=" * 80)
for arm in trained:
    ks = sorted(k for k in d1 if k.startswith(arm + "|") and k in d2)
    if not ks:
        print(f"\n{arm}: 无配对折 (skip)")
        continue
    a1 = np.array([d1[k]["acc"] for k in ks]) * 100
    a2 = np.array([d2[k]["acc"] for k in ks]) * 100
    d = a2 - a1
    t, p = ttest_rel(a2, a1)
    verdict = "NEUTRAL" if abs(d.mean()) < 1.0 else \
        ("新测度胜" if d.mean() > 0 else "旧测度胜")
    print(f"\n{arm}  (n={len(ks)} 折×种子)")
    print(f"  旧测度 {a1.mean():5.2f} ± {a1.std():4.2f} | "
          f"新测度 {a2.mean():5.2f} ± {a2.std():4.2f}")
    print(f"  Δ(新−旧) = {d.mean():+5.2f} 点 | 配对 t={t:.3f} p={p:.3f} → {verdict}")
    print(f"  逐折: {' '.join(f'{v:+5.1f}' for v in d)}")
    if "entropy" in d1[ks[0]] and "entropy" in d2[ks[0]]:
        h1 = np.mean([d1[k]["entropy"] for k in ks])
        h2 = np.mean([d2[k]["entropy"] for k in ks])
        print(f"  输出熵: 旧 {h1:.3f} vs 新 {h2:.3f}")
    if arm == "dyn-plv-ss":
        s1 = [d1[k].get("ss_mse", np.nan) for k in ks]
        s2 = [d2[k].get("ss_mse", np.nan) for k in ks]
        if any(np.isfinite(s1)):
            print(f"  SS engagement (MSE): 旧 {np.nanmean(s1):.3f} vs 新 {np.nanmean(s2):.3f}")
print("\n判读: Δ 决定'数字动不动' — |Δ|≥1 且 p<0.05 → 修复后特征质量确实变化;")
print("      NEUTRAL → 特征数值变了但分类价值等价, 历史结论可改标签保留。")
