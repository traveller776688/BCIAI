#!/usr/bin/env python3
"""
EEG d2 — DEEP 阶梯 P-DEEP-1/2 (场条件定律跨数据集外推, 预注册执行)
================================================================================
预注册: paper/DEEP_ladder_prereg.md (2026-09-05)

P-DEEP-1 (被试结构模型无关, 裸 SVC 无 DAME):
  任务 = valence 高/低二分类 (阈值 5.0), 试次级特征 = 试次均值 DE (160 维),
  逐被试 z-score (宪法口径).
    acc_within : 逐被试试次奇偶切分 (训奇数测偶数, 均值 32 被试) — 无泄漏被试内
    acc_LOSO   : LOSO 32 折 SVC 零校准
    判据: gap = acc_within − acc_LOSO ≥ +15 点
    subj_probe : 32 类被试 ID SVC, 试次奇偶切分 (训奇数测偶数)
    判据: Δ_subj = acc − 1/32 ≥ +20 点
  任一失败 → SEED-IV 结论普遍性受限, 如实写入定律论文.

P-DEEP-2 (κ̂ 跨数据集稳定):
  三矩估计 (定律 III-B): 指纹 δ = 试次均值 DE (逐被试 z 后)
    B² = 异被试指纹期望距离平方; W² = 同被试跨试次距离平方;
    V² = E‖δ‖²; κ̂ = 1 − (B²−W²)/(2V²−W²)
  预注册偏差记录 (如实): DEEP 单会话, W² 由"跨会话漂移"改为"跨试次漂移" —
  试次级噪声 ≥ 会话级噪声, W² 为上界, 估计方向如实报告.
  判据: κ̂ ∈ [0.3, 0.9].

零 GPU 依赖 (SVC/距离矩全 CPU). 结果: results/eeg_d2_ladder_results.json.
"""
import json, os, pickle, sys, warnings

import numpy as np
from sklearn.svm import SVC

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eeg_d1_deep_loader as D1

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

N_SUBJ = 32
CACHE = os.path.join(D1.RESULTS, "deep_de_cache_32.npz")


def load_trial_features(n_subj=N_SUBJ):
    """缓存 DE (5000窗/被试) → 试次均值 (40,160)/被试 + valence 标签.
    两套标准化: Fz 逐被试 z (宪法分类口径); Fg 全局 z (保留被试结构, 探针/κ̂ 用).
    注: 逐被试 z 按构造抹掉被试均值 — 探针与 κ̂ 不得用它 (v1 bug, 已修)."""
    store = np.load(CACHE)
    raw, vals, subjs = [], [], []
    for sid in range(1, n_subj + 1):
        de = store[f"de_s{sid}"]                       # (5000, 160)
        tr_mean = de.reshape(40, 125, 160).mean(1)     # (40, 160)
        raw.append(tr_mean)
        eeg, labels = D1.load_subject(sid)
        vals.append(labels[:, 0])                      # valence (40,)
        subjs.append(np.full(40, sid - 1))
    raw = np.concatenate(raw)
    vals = np.concatenate(vals)
    subjs = np.concatenate(subjs)
    Fz = np.concatenate([
        (raw[subjs == sid] - raw[subjs == sid].mean(0))
        / (raw[subjs == sid].std(0) + 1e-8)
        for sid in range(n_subj)])
    mu, sd = raw.mean(0), raw.std(0) + 1e-8
    Fg = (raw - mu) / sd
    return Fz, Fg, vals, subjs


def pdeep1(Fz, Fg, v, s):
    y = (v >= 5.0).astype(int)
    out = {}
    # --- LOSO 32 折 (宪法 z 特征) ---
    accs = []
    for sid in range(N_SUBJ):
        tr = s != sid
        te = ~tr
        clf = SVC(C=1.0, kernel="rbf", gamma="scale")
        clf.fit(Fz[tr], y[tr])
        accs.append(float((clf.predict(Fz[te]) == y[te]).mean()))
    out["acc_LOSO"] = float(np.mean(accs))
    # --- 被试内 (试次奇偶, 无泄漏) ---
    waccs = []
    for sid in range(N_SUBJ):
        m = s == sid
        tr = (np.arange(40) % 2 == 1)
        te = ~tr
        clf = SVC(C=1.0, kernel="rbf", gamma="scale")
        clf.fit(Fz[m][tr], y[m][tr])
        waccs.append(float((clf.predict(Fz[m][te]) == y[m][te]).mean()))
    out["acc_within"] = float(np.mean(waccs))
    out["gap"] = out["acc_within"] - out["acc_LOSO"]
    # --- 被试 ID 探针 (全局标准化特征: 保留被试均值结构) ---
    tr = (np.tile(np.arange(40), N_SUBJ) % 2 == 1)
    te = ~tr
    clf = SVC(C=1.0, kernel="rbf", gamma="scale", decision_function_shape="ovr")
    clf.fit(Fg[tr], s[tr])
    subj_acc = float((clf.predict(Fg[te]) == s[te]).mean())
    out["subj_acc"] = subj_acc
    out["d_subj"] = subj_acc - 1.0 / N_SUBJ
    return out


def pdeep2(Fg, s):
    """三矩 κ̂ 估计 (定律 III-B). δ = 试次均值 DE (全局标准化, 保留被试结构)."""
    D2 = (Fg ** 2).sum(-1)
    V2 = float(D2.mean())
    B2s, W2s = [], []
    for sid in range(N_SUBJ):
        m = s == sid
        d_in = np.linalg.norm(Fg[m][:, None] - Fg[m][None, :], axis=-1)
        iu = np.triu_indices(d_in.shape[0], 1)
        W2s.append(float((d_in[iu] ** 2).mean()))
        # 异被试距离: 该被试 vs 全部其他被试 (每被试对采 min(40,40) 试次)
        for other in range(N_SUBJ):
            if other == sid:
                continue
            mo = s == other
            d_out = np.linalg.norm(Fg[m][:, None] - Fg[mo][None, :], axis=-1)
            B2s.append(float((d_out ** 2).mean()))
    B2, W2 = float(np.mean(B2s)), float(np.mean(W2s))
    kappa = 1.0 - (B2 - W2) / (2 * V2 - W2 + 1e-12)
    return {"B2": B2, "W2": W2, "V2": V2, "kappa": kappa}


def main():
    print("[d2-ladder] 载入 DEEP 缓存...", flush=True)
    Fz, Fg, v, s = load_trial_features()
    print(f"[d2-ladder] {Fz.shape[0]} 试次 × {Fz.shape[1]} 维 | "
          f"valence 范围 {v.min():.1f}-{v.max():.1f}", flush=True)
    r1 = pdeep1(Fz, Fg, v, s)
    print("\n=== P-DEEP-1: 被试结构 (裸 SVC) ===")
    print(f"  acc_LOSO   = {r1['acc_LOSO'] * 100:5.2f}%")
    print(f"  acc_within = {r1['acc_within'] * 100:5.2f}%")
    print(f"  gap        = {r1['gap'] * 100:+6.2f} 点 "
          f"(预注册 ≥ +15: {'PASS' if r1['gap'] >= 0.15 else 'FAIL'})")
    print(f"  subj_acc   = {r1['subj_acc'] * 100:5.2f}%  Δ_subj = "
          f"{r1['d_subj'] * 100:+6.2f} 点 "
          f"(预注册 ≥ +20: {'PASS' if r1['d_subj'] >= 0.20 else 'FAIL'})")
    r2 = pdeep2(Fg, s)
    print("\n=== P-DEEP-2: κ̂ 三矩估计 ===")
    print(f"  B²={r2['B2']:.4f}  W²={r2['W2']:.4f}  V²={r2['V2']:.4f}")
    print(f"  κ̂ = {r2['kappa']:.3f} "
          f"(预注册 [0.3, 0.9]: "
          f"{'PASS' if 0.3 <= r2['kappa'] <= 0.9 else 'FAIL'})")
    print("\n  预注册偏差记录: DEEP 单会话, W² 以跨试次距离替代跨会话漂移"
          " (试次噪声 ≥ 会话噪声 → W² 上界).")
    out_path = os.path.join(D1.RESULTS, "eeg_d2_ladder_results.json")
    json.dump({"pdeep1": r1, "pdeep2": r2}, open(out_path, "w"), indent=2)
    print(f"\n[d2-ladder] 落盘 {out_path}")


if __name__ == "__main__":
    main()
