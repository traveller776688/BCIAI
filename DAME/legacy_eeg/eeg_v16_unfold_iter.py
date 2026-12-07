# -*- coding: utf-8 -*-
"""eeg_v16_unfold_iter — 展开水循环迭代的参数臂 (v14 结局 D 的直接处方)。

v14 定案: 水循环回流一步冻结 (cos>0.98 提前 break), 轨迹语义平坦 —
"不动点机制"从设计上就没有迭代空间 (reflux_scale=0.05 近恒等 +
converge_thresh=0.98 立刻退出)。本实验把三条参数各做一臂, 每臂跑
v14 同款轨迹双重检测 (探针一次训练跨 t 评估 + LOSO 第三列):

  base      v5 默认 (reflux_scale=0.05, converge_thresh=0.98, min_iters=2)
  scale03   reflux_scale=0.3   — 回流幅度放大 6×
  thresh09  converge_thresh=0.90 — 收敛判据收紧 (多走几步)
  minit3    min_iters=3        — 强制至少 3 步 (v5 硬编码 2)

判读 (每臂的轨迹表):
  动起来 + 方向对 (emo 升/subj 降) → 方向约束值得上 (V2 Step 3)
  动起来 + 退化 → 轨迹截断路线 (v10h ep31 教训)
  还不动 → 水循环正式降级为 VIB 瓶颈, 放弃固定点机制叙事

实现: 主文件零改动 — 子类 UnfoldWaterCycle 参数化 min_iters 并覆写
forward, 构造后替换 model.water (从头训练, 权重无所谓)。轨迹探针
复用 eeg_v14_iter_probe.extract_traj/_fit_probe_ctx。

缓存: results/eeg_v16_unfold_results.json (--quick 独立 tag)。
用法: python eeg_v16_unfold_iter.py [--quick] [--arms base,scale03,thresh09,minit3]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as V5
from eeg_v14_iter_probe import extract_traj, _fit_probe_ctx


class UnfoldWaterCycle(V5.WaterCycleV2):
    """参数化迭代幅度的水循环 (v5 结构零改动, 只暴露三个旋钮)."""

    def __init__(self, D=V5.D_MODEL, K=V5.K_LATENT, max_iter=5,
                 converge_thresh=0.98, use_reflux=True,
                 reflux_scale=0.05, min_iters=2):
        super().__init__(D, K, max_iter, converge_thresh, use_reflux)
        self.reflux_scale = nn.Parameter(torch.tensor(reflux_scale))
        self.min_iters = min_iters

    def forward(self, H_seq):
        R_pooled = H_seq.mean(dim=1)
        Z_init, _, _, kl = self.evaporate(R_pooled)
        A, attn = self.precipitate(Z_init, H_seq)
        Z_current = Z_init
        convergence = []
        if self.use_reflux:
            for t in range(self.max_iter - 1):
                Z_new = self.reflux_step(Z_current, R_pooled)
                cos_sim = F.cosine_similarity(
                    Z_current.flatten(1), Z_new.flatten(1), dim=-1).mean()
                convergence.append(cos_sim.item())
                if t >= self.min_iters - 1 and cos_sim > self.converge_thresh:
                    break
                Z_current = Z_new
        reflux_mag = (Z_current - Z_init).norm() / (Z_init.norm() + 1e-8)
        kl_weight = torch.exp(self.log_kl_w)
        return Z_current, A, kl, kl_weight, convergence, Z_init, reflux_mag


ARM_PARAMS = {
    "base":      dict(reflux_scale=0.05, converge_thresh=0.98, min_iters=2),
    "scale03":   dict(reflux_scale=0.3,  converge_thresh=0.98, min_iters=2),
    "thresh09":  dict(reflux_scale=0.05, converge_thresh=0.90, min_iters=2),
    "minit3":    dict(reflux_scale=0.05, converge_thresh=0.98, min_iters=3),
}


def run_fold(s, X_train, y_train, subj_train, X_test, y_test, pair_map,
             epochs, arm, seed, save_fn):
    plv_adj = V5.compute_plv_adjacency(V5.REGION_GROUPS, X_train)
    model = V5.MODEL_SPECS["C5-NoPred"]["fn"](plv_adj).to(V5.DEVICE)
    model.water = UnfoldWaterCycle(**ARM_PARAMS[arm]).to(V5.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=V5.LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2)
    for ep in range(epochs):
        model.set_epoch(ep, epochs)
        V5.train_epoch_dame(model, X_train, y_train, pair_map, opt)
        sched.step()
    model.eval()
    dame_acc, _ = V5.evaluate(model, X_test, y_test, is_dame=True)
    points, dz_stats, conv, mag = extract_traj(model, X_train)
    t_keys = sorted(points.keys(), key=lambda k: int(k[1:]))
    t_star = t_keys[-1]
    y_np = y_train.numpy()
    table = {"dame_acc": dame_acc,
             "conv_mean": float(np.mean(conv)),
             "reflux_mag_mean": float(np.mean(mag)),
             "dz": dz_stats, "n_points": len(t_keys)}
    for anchor, aname in ((t_keys[0], "t0"), (t_star, "tstar")):
        Xa = points[anchor].numpy()
        p_emo = _fit_probe_ctx(Xa, y_np)
        p_subj = _fit_probe_ctx(Xa, subj_train)
        for tk in t_keys:
            Xk = points[tk].numpy()
            table.setdefault(tk, {})[f"emo@{aname}"] = (
                p_emo(Xk) if p_emo is not None else float("nan"))
            table.setdefault(tk, {})[f"subj@{aname}"] = (
                p_subj(Xk) if p_subj is not None else float("nan"))
    save_fn(f"v16_{arm}_s{s}_seed{seed}", table)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--arms", type=str, default="base,scale03,thresh09,minit3")
    ap.add_argument("--tag", type=str, default="v16_unfold")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs = 2, 3
        args.tag = args.tag + "_q"
    arms = [a.strip() for a in args.arms.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]

    X, y, subj, pair_idx, wid = V5.load_raw_with_pairs(
        n_subjects=args.subjects)
    out_path = os.path.join(V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w", encoding="utf-8"), indent=2)

    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        for s in range(Ns):
            tm = subj == s
            trm = ~tm
            X_train, y_train = X[trm], y[trm]
            X_test, y_test = X[tm], y[tm]
            subj_train = subj[trm].numpy()
            train_glob = torch.nonzero(trm).flatten().tolist()
            g2l = {g: li for li, g in enumerate(train_glob)}
            pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                        if a in g2l and b in g2l}
            for arm in arms:
                key = f"v16_{arm}_s{s}_seed{seed}"
                if key in done:
                    print(f"  [skip] {key} (done)", flush=True)
                    continue
                t0 = time.time()
                table = run_fold(s, X_train, y_train, subj_train,
                                 X_test, y_test, pair_map, args.epochs,
                                 arm, seed, save_fn)
                print(f"  [{s + 1}/{Ns}] {arm} seed{seed} "
                      f"acc={table['dame_acc'] * 100:.2f}% "
                      f"mag={table['reflux_mag_mean']:.4f} "
                      f"n_pts={table['n_points']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            torch.cuda.empty_cache()

    # 汇总
    print(f"\n{'arm':<10} {'acc':>7} {'reflux_mag':>10} {'n_pts':>6} "
          f"{'emo(t0→t*)':>13} {'subj(t0→t*)':>14}", flush=True)
    for arm in arms:
        es = [v for k, v in done.items()
              if k.startswith(f"v16_{arm}_") and isinstance(v, dict)]
        if not es:
            continue
        acc = np.mean([e["dame_acc"] for e in es])
        mag = np.mean([e["reflux_mag_mean"] for e in es])
        npt = np.mean([e["n_points"] for e in es])
        emo0 = np.nanmean([e["t0"]["emo@tstar"] for e in es])
        emos = np.nanmean([e[[k for k in e if k.startswith("t")][-1]]
                           ["emo@tstar"] for e in es])
        sub0 = np.nanmean([e["t0"]["subj@tstar"] for e in es])
        subs = np.nanmean([e[[k for k in e if k.startswith("t")][-1]]
                           ["subj@tstar"] for e in es])
        print(f"{arm:<10} {acc * 100:6.2f}% {mag:10.4f} {npt:6.1f} "
              f"{emo0 * 100:5.1f}→{emos * 100:5.1f}% "
              f"{sub0 * 100:5.1f}→{subs * 100:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
