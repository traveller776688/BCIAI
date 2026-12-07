# -*- coding: utf-8 -*-
"""eeg_v15_edge_stability — 耦合边稳定性零训练诊断（DAME V2 Step 2.5）。

回答稀疏情绪耦合掩码提案的可行性问题：66 条 PLV 边(×5 频带=330 特征)里,
是否存在"跨被试反复出现且对情绪有贡献"的天然分组? 若存在, 掩码有货可
选 (L_sparse 假设成立); 若不存在, 稀疏掩码方案当场判死 (FIELD_ROUTER
教训: 先测边级信号可用性, 再投机制)。

三条轴 (全部零训练, 纯诊断):
  X 判别轴    per-edge LOSO 情绪 LogReg (4类; 每被试内 z 标准化去水平差;
              14 被试训 → 留出被试测, 15 折平均) — 边级情绪的跨被试判别力
  Y 复现轴    per-edge 被试内情绪 LogReg (会话{1,2}→{3}, 15 被试平均) —
              该边情绪贡献在不同被试中是否反复出现
  Z 指纹轴    ICC(1,1) (窗内重复测量) — 边值被试指纹强度 (掩码需同时低)

主裁决: (判别 > 随机线+边际) × (复现高) × (指纹低) 的右上-深区是否非空。
每个特征行附 band + 脑区对名 (与 v8j 额叶偏侧化定位对表用)。

计算: 纯 CPU/GPU 轻量 FFT, 无模型训练; 每被试窗口截断 --max-win 1000
(诊断口径, 全量窗口在正式实验做)。缓存 results/eeg_v15_edge_results.json。

用法: python eeg_v15_edge_stability.py [--subjects 15] [--max-win 1000]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eeg_v5_coupling_experiment as V5

PROBE_MAX_ITER = 500


# =========================================================================
# 1. 边级特征提取: (subject, window) → 330 维 (band × pair) PLV
# =========================================================================
@torch.no_grad()
def extract_edge_plv(X, subj, max_win=1000):
    """X: (N,62,800) raw windows → {sid: (W, F*P) PLV 特征} (band-major),
    同时返回每被试被采样窗口的全局行号 idx_map[sid] (供 y/wid 对齐)."""
    pair_i, pair_j = V5.make_pairs(V5.N_REGIONS)
    feats = {sid: [] for sid in subj.unique().tolist()}
    gidx = {sid: [] for sid in subj.unique().tolist()}
    subj_list = subj.tolist()
    for i in range(0, X.size(0), 64):
        xb = X[i:i + 64].to(V5.DEVICE)
        reg = torch.stack([xb[:, g].mean(1) for g in V5.REGION_GROUPS], dim=1)
        plv, _ = V5.plv_coupling(reg, pair_i, pair_j)
        # plv: (B, F, P, Tc) → 每窗每特征取 Tc 均值 → (B, F*P)
        feat = plv.mean(-1).reshape(xb.size(0), -1).cpu().numpy()
        for k, sid in enumerate(subj_list[i:i + 64]):
            feats[sid].append(feat[k])
            gidx[sid].append(i + k)
    out, idx_map = {}, {}
    for sid in sorted(feats):
        arr = np.array(feats[sid])
        idx = np.arange(len(arr))
        if len(arr) > max_win:
            rng = np.random.default_rng(0)
            idx = rng.choice(len(arr), max_win, replace=False)
            arr = arr[idx]
        out[sid] = arr
        idx_map[sid] = np.array(gidx[sid])[idx]
    return out, list(zip(pair_i, pair_j)), idx_map


# =========================================================================
# 2. 三轴计算
# =========================================================================
def edge_icc(feats):
    """ICC(1,1) 逐特征: 窗内重复测量, 被试间方差 / 总方差."""
    F = feats[next(iter(feats))].shape[1]
    sids = sorted(feats)
    icc = np.zeros(F)
    for f in range(F):
        groups = [feats[s][:, f] for s in sids]
        k = [len(g) for g in groups]
        grand = np.concatenate(groups).mean()
        msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (len(groups) - 1)
        msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (sum(k) - len(groups))
        icc[f] = (msb - msw) / (msb + (np.mean(k) - 1) * msw + 1e-12)
    return icc


def edge_loso_emo(feats, y, idx_map):
    """per-feature LOSO 情绪 LogReg: 14 被试训 → 留出被试测 (每被试内 z).
    y 与窗口对齐经 idx_map (与截断采样后的特征行一致)."""
    sids = sorted(feats)
    F = feats[sids[0]].shape[1]
    accs = np.zeros(F)
    for f in range(F):
        fold_acc = []
        for t in sids:
            tr_s = [s for s in sids if s != t]
            # 逐被试 z 标准化 (去水平差)
            tr_parts, tr_y, te_parts, te_y = [], [], [], []
            for s in tr_s:
                v = feats[s][:, f]
                v = (v - v.mean()) / (v.std() + 1e-8)
                tr_parts.append(v); tr_y.append(y[idx_map[s]])
            v = feats[t][:, f]
            v = (v - v.mean()) / (v.std() + 1e-8)
            te_parts.append(v); te_y.append(y[idx_map[t]])
            Xtr = np.concatenate(tr_parts).reshape(-1, 1)
            ytr = np.concatenate(tr_y)
            Xte = np.concatenate(te_parts).reshape(-1, 1)
            yte = np.concatenate(te_y)
            if len(np.unique(ytr)) < 4:
                continue
            clf = LogisticRegression(max_iter=PROBE_MAX_ITER, C=1.0)
            clf.fit(Xtr, ytr)
            fold_acc.append(clf.score(Xte, yte))
        accs[f] = np.mean(fold_acc) if fold_acc else float("nan")
    return accs


def edge_within_emo(feats, y, wid, idx_map):
    """per-feature 被试内情绪 LogReg: 会话{1,2}→{3}, 15 被试平均."""
    sids = sorted(feats)
    F = feats[sids[0]].shape[1]
    accs = np.zeros(F)
    sess = wid[:, 1].tolist()
    for f in range(F):
        sub_acc = []
        for s in sids:
            v = feats[s][:, f]
            v = (v - v.mean()) / (v.std() + 1e-8)
            sm = np.array(sess)[idx_map[s]]
            ys = y[idx_map[s]]
            tr = np.isin(sm, [1, 2])
            te = sm == 3
            if tr.sum() < 20 or te.sum() < 5 or len(np.unique(ys[tr])) < 4:
                continue
            clf = LogisticRegression(max_iter=PROBE_MAX_ITER, C=1.0)
            clf.fit(v[tr].reshape(-1, 1), ys[tr])
            sub_acc.append(clf.score(v[te].reshape(-1, 1), ys[te]))
        accs[f] = np.mean(sub_acc) if sub_acc else float("nan")
    return accs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--max-win", type=int, default=1000)
    ap.add_argument("--tag", type=str, default="v15_edge")
    args = ap.parse_args()

    X, y, subj, pair_idx, wid = V5.load_raw_with_pairs(
        n_subjects=args.subjects)
    print(f"[v15] subjects={args.subjects} windows={X.size(0)} "
          f"max_win={args.max_win}", flush=True)

    feats, pairs, idx_map = extract_edge_plv(X, subj, args.max_win)
    band_names = list(V5.BANDS.keys())
    region_names = list(V5.REGIONS.keys())
    labels = [f"{b}_{region_names[i]}-{region_names[j]}"
              for b in band_names for (i, j) in pairs]

    icc = edge_icc(feats)
    loso = edge_loso_emo(feats, y, idx_map)
    within = edge_within_emo(feats, y, wid, idx_map)

    # 汇总到 66 边级 (5 频带平均)
    n_band = len(band_names)
    n_pair = len(pairs)
    def agg66(v):
        return v.reshape(n_band, n_pair).mean(0)

    rows = []
    for p, (i, j) in enumerate(pairs):
        rows.append({
            "pair": f"{region_names[i]}-{region_names[j]}",
            "loso_emo_acc": float(np.nanmean(loso[p::n_pair])),
            "within_emo_acc": float(np.nanmean(within[p::n_pair])),
            "icc": float(np.nanmean(icc[p::n_pair])),
        })
    rows.sort(key=lambda r: (-(r["loso_emo_acc"] - 0.25)
                              - 0.5 * r["icc"]))

    print(f"\n{'pair':<14} {'loso_emo':>9} {'within':>8} {'icc':>7}", flush=True)
    for r in rows[:15]:
        print(f"{r['pair']:<14} {r['loso_emo_acc'] * 100:8.2f}% "
              f"{r['within_emo_acc'] * 100:7.2f}% {r['icc']:7.3f}", flush=True)

    # 右上-深区裁决: 判别超随机线 + 复现高 + 指纹低
    good = [r for r in rows
            if r["loso_emo_acc"] > 0.30 and r["within_emo_acc"] > 0.32
            and r["icc"] < 0.5]
    print(f"\n裁决: 66 边中满足 (loso>30% & within>32% & icc<0.5) 的边 = "
          f"{len(good)} 条", flush=True)
    if good:
        print("  → 右上-深区非空, 稀疏掩码有货可选:", flush=True)
        for r in good[:10]:
            print(f"    {r['pair']} loso={r['loso_emo_acc'] * 100:.1f}% "
                  f"within={r['within_emo_acc'] * 100:.1f}% icc={r['icc']:.3f}",
                  flush=True)
    else:
        print("  → 区域为空: 稀疏掩码方案按此诊断应判死 (与 FIELD_ROUTER 同结局)",
              flush=True)

    out_path = os.path.join(V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    json.dump({"rows": rows, "good_edges": good,
               "band_level": {
                   "loso_emo_acc": [float(v) for v in loso],
                   "within_emo_acc": [float(v) for v in within],
                   "icc": [float(v) for v in icc],
                   "labels": labels}},
              open(out_path, "w", encoding="utf-8"), ensure_ascii=False,
              indent=2)
    print(f"[v15] 落盘 {out_path}", flush=True)


if __name__ == "__main__":
    main()
