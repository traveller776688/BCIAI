# -*- coding: utf-8 -*-
"""eeg_v18_emotion_anchor — 水循环情绪锚实验（用户指令：损失里加情绪锚，看精度）。

问题（用户诊断）：KL 瓶颈只负责"压"、方向盲，损失里没有任何一项以情绪
为锚，故压缩方向由 CE 梯度（情绪+被试捷径）决定。本实验给水循环精华 Z
加一个显式的类条件锚：

    L_anchor(λ) = λ · E_c[ 1[y=c] · ‖Z − C_c‖² ]

其中 C_c = 每 epoch 在训练折上用当前模型精确计算的第 c 类 Z 均值
（detach、无 EMA——v10g 病灶修复口径）。锚把压缩方向从"可压缩的东西"
扭向"本类情绪中心"。

臂:  base(λ=0, 参照) / anchor05(λ=0.5) / anchor2(λ=2.0)
协议: LOSO 15 折 × 种子 42 × 15ep（与 v14/v16 同预算，可直接对标）
判决: P6 配对 Δ vs base；同时报三类诊断（每折）:
  acc           — LOSO 测试折精度
  collapse      — 类中心两两 |cos| 均值（塌缩诊断：锚是否把类中心分离/拉拢）
  emo/subj 探针 — Z_star 上的情绪/被试 LogReg（训练折拟合训练折评估，
                   看锚是否改变压缩的语义方向）

缓存: results/eeg_v18_anchor_results.json (--quick 独立 tag)。
用法: python eeg_v18_emotion_anchor.py [--quick] [--arms base,anchor05,anchor2]
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import eeg_v5_coupling_experiment as V5
from eeg_v14_iter_probe import _fit_probe_ctx

ARM_LAMBDAS = {"base": 0.0, "anchor05": 0.5, "anchor2": 2.0}


@torch.no_grad()
def epoch_class_means(model, X, y, bs=256):
    """训练折上精确类均值（v10g 修复口径：无 EMA、detach）。"""
    model.eval()
    sums = defaultdict(lambda: torch.zeros(
        V5.K_LATENT, device=V5.DEVICE, dtype=torch.float))
    counts = defaultdict(int)
    for i in range(0, X.size(0), bs):
        xb = X[i:i + bs].to(V5.DEVICE)
        out = model(xb)
        Z = out["Z_star"]
        yb = y[i:i + bs].to(V5.DEVICE)
        for c in range(V5.N_CLASSES):
            m = yb == c
            if m.any():
                sums[c] += Z[m].sum(0)
                counts[c] += int(m.sum())
    return {c: sums[c] / max(counts[c], 1) for c in range(V5.N_CLASSES)
            if counts[c] > 0}


def train_anchored(model, X, y, epochs, lam, seed):
    """训练折训练；返回 (final_acc_not_used, 诊断)。"""
    opt = torch.optim.AdamW(model.parameters(), lr=V5.LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        opt, T_0=10, T_mult=2)
    y_all = y.to(V5.DEVICE)
    for ep in range(epochs):
        model.set_epoch(ep, epochs)
        C = epoch_class_means(model, X, y) if (lam > 0 and ep >= 1) else None
        model.train()
        idx = torch.randperm(X.size(0), device="cpu")
        for b in range(0, X.size(0), 256):
            bi = idx[b:b + 256]
            xb = X[bi].to(V5.DEVICE)
            yb = y_all[bi]
            opt.zero_grad()
            out = model(xb)
            loss = model.compute_loss(out, yb)
            if C is not None:
                anchors = torch.stack([C[c] for c in yb.tolist()])
                loss = loss + lam * ((out["Z_star"] - anchors) ** 2).mean()
            loss.backward()
            opt.step()
        sched.step()
    return model


def run_fold(X_train, y_train, subj_train, X_test, y_test, arm, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    plv_adj = V5.compute_plv_adjacency(V5.REGION_GROUPS, X_train)
    model = V5.MODEL_SPECS["C5-NoPred"]["fn"](plv_adj).to(V5.DEVICE)
    model = train_anchored(model, X_train, y_train, 15,
                           ARM_LAMBDAS[arm], seed)
    model.eval()
    dame_acc, _ = V5.evaluate(model, X_test, y_test, is_dame=True)
    # 诊断：Z_star 类中心塌缩 + 情绪/被试探针（训练折拟合训练折评估）
    with torch.no_grad():
        Zs = []
        for i in range(0, X_train.size(0), 256):
            Zs.append(model(X_train[i:i + 256].to(V5.DEVICE))["Z_star"].cpu())
        Ztr = torch.cat(Zs).numpy()
    means = [Ztr[y_train.numpy() == c].mean(0)
             for c in range(V5.N_CLASSES)
             if (y_train.numpy() == c).any()]
    means = np.stack(means)
    collapse = 0.0
    if len(means) >= 2:
        normed = means / (np.linalg.norm(means, axis=1, keepdims=True) + 1e-8)
        cos = normed @ normed.T
        triu = cos[np.triu_indices_from(cos, k=1)]
        collapse = float(np.abs(triu).mean())
    p_emo = _fit_probe_ctx(Ztr, y_train.numpy())
    p_subj = _fit_probe_ctx(Ztr, subj_train)
    return {"acc": dame_acc, "collapse": collapse,
            "emo_probe": p_emo(Ztr) if p_emo is not None else float("nan"),
            "subj_probe": (p_subj(Ztr) if p_subj is not None
                           else float("nan"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", type=str, default="base,anchor05,anchor2")
    ap.add_argument("--tag", type=str, default="v18_anchor")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.tag = 2, args.tag + "_q"
    arms = [a.strip() for a in args.arms.split(",")]

    X, y, subj, pair_idx, wid = V5.load_raw_with_pairs(
        n_subjects=args.subjects)
    out_path = os.path.join(V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w", encoding="utf-8"), indent=2)

    Ns = int(subj.max().item()) + 1
    for s in range(Ns):
        tm = subj == s
        trm = ~tm
        X_train, y_train = X[trm], y[trm]
        X_test, y_test = X[tm], y[tm]
        subj_train = subj[trm].numpy()
        for arm in arms:
            key = f"v18_{arm}_s{s}_seed{args.seed}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                continue
            t0 = time.time()
            entry = run_fold(X_train, y_train, subj_train, X_test, y_test,
                             arm, args.seed)
            save_fn(key, entry)
            print(f"  [{s + 1}/{Ns}] {arm} acc={entry['acc'] * 100:.2f}% "
                  f"collapse={entry['collapse']:.3f} "
                  f"emo={entry['emo_probe'] * 100:.1f}% "
                  f"subj={entry['subj_probe'] * 100:.1f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
        torch.cuda.empty_cache()

    print(f"\n{'arm':<10} {'acc':>7} {'collapse':>9} {'emo_probe':>10} "
          f"{'subj_probe':>11}", flush=True)
    for arm in arms:
        es = [v for k, v in done.items()
              if k.startswith(f"v18_{arm}_") and isinstance(v, dict)]
        if not es:
            continue
        acc = np.mean([e["acc"] for e in es])
        col = np.mean([e["collapse"] for e in es])
        emo = np.nanmean([e["emo_probe"] for e in es])
        sub = np.nanmean([e["subj_probe"] for e in es])
        print(f"{arm:<10} {acc * 100:6.2f}% {col:9.3f} {emo * 100:9.1f}% "
              f"{sub * 100:10.1f}%", flush=True)


if __name__ == "__main__":
    main()
