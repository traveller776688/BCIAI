# -*- coding: utf-8 -*-
"""eeg_v14_iter_probe — 不动点迭代轨迹双重检测（DAME V2 开工前第一刀）。

问题（用户 DAME V2 提案核心诊断）: 巴纳赫固定点保证收敛, 不保证收敛到
情绪信息。本实验把水循环每次 reflux_step 的中间表示 z_t 全部捕获, 在
每个 t 上同时读两根探针:
    Acc_emotion(z_t)   — 情绪 4 类 LogReg (训练折拟合)
    Acc_subject(z_t)   — 被试 14 类 LogReg (训练折拟合, 身份捷径读数)
第三列 (裁决列): dame_acc = 模型自身 LOSO 测试折精度 (最终 z* 处)。

探针协议 (用户设计 + 本会话补丁):
  1. 探针一次训练、跨 t 评估 — 训练折上拟合, 在所有轨迹点评估 (对比
     的是表示, 不是探针);
  2. 两个拟合锚点 t0 / t* — 探针在 Z_init 与 Z_star 各拟合一套,
     各跨全轨迹评估 (回答"几何在迭代中旋转了吗");
  3. 结局裁决: 情绪升+被试降+LOSO 升=A(链成立) / LOSO 不动=B(捷径
     不伤精度, 最具价值的负结果) / 情绪与被试同升=C(恢复被试捷径);
  4. LOSO 宪法: 被试探针只用训练折 14 被试; 测试被试零接触。

实现: 主文件 v5 零改动 — forward hook 挂在 model.water.reflux_step 上,
按 batch 记录 (Z_in, Z_out) 轨迹, 与输出字典的 Z_init/Z_star 拼成
t0..t* 序列。训练循环逐行同 v12 探针阶梯。

缓存: results/eeg_v14_iter_probe_results.json (done 可续, --quick 独立
tag — v5f 教训)。日志: logs/v14_iter_probe_console.log。

用法:
  python eeg_v14_iter_probe.py --quick --tag v14q
  python eeg_v14_iter_probe.py            # 15 被试 × 1 种子 × 15ep
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eeg_v5_coupling_experiment as V5

RESULTS_DIR = V5.RESULTS_DIR
LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
os.makedirs(LOG_DIR, exist_ok=True)

PROBE_C = 1.0
PROBE_MAX_ITER = 1000
CHANCE_EMO = 0.25
CHANCE_SUBJ = 1 / 14


# =========================================================================
# 1. 轨迹提取 (eval 模式, forward hook 捕获每次回流)
# =========================================================================
@torch.no_grad()
def extract_traj(model, X, bs=64):
    """返回 points[t]=(N,K) 轨迹表示, dz_stats=(列表: 每步位移范数均值),
    conv=(v5 自身每 batch 余弦收敛序列), reflux_mag=(每 batch 回流幅度)。"""
    model.eval()
    traj_batches = []      # 每 batch: [Z_init, Z_1, Z_2, ...]
    dz_batches = []        # 每 batch: [||Z_1-Z_init||, ||Z_2-Z_1||, ...]
    conv_all = []
    mag_all = []

    # 无水循环/无回流臂 (NoWater/NoReflux): 轨迹退化为单点
    if model.water is None or not model.use_reflux:
        zs = []
        for i in range(0, X.size(0), bs):
            o = model(X[i:i + bs].to(V5.DEVICE))
            zs.append(o["Z_star"].cpu())
            conv_all.extend(o["convergence"])
            mag_all.append(float(o["reflux_mag"].mean()))
        return {"t0": torch.cat(zs)}, {}, conv_all, mag_all

    # 轨迹捕获: 挂 model.water.mu_proj (Linear) — 每次"蒸发"调用的输出
    # 即 Z (eval 模式 Z=mu, 确定性); 前向内的调用序天然是
    # [Z_init] + 每次回流的 [Z_new]. 注意 reflux_step 是普通函数
    # 不能挂 hook (v14 第一版教训), 只能挂其内部模块.
    def hook(module, args, output):
        buf.append(output.detach())

    handle = model.water.mu_proj.register_forward_hook(hook)
    try:
        for i in range(0, X.size(0), bs):
            xb = X[i:i + bs].to(V5.DEVICE)
            buf = []
            o = model(xb)
            traj_batches.append([b.cpu() for b in buf])
            dz_batches.append([
                float((buf[i + 1] - buf[i]).norm(dim=1).mean())
                for i in range(len(buf) - 1)])
            conv_all.extend(o["convergence"])
            mag_all.append(float(o["reflux_mag"].mean()))
    finally:
        handle.remove()

    # 各 batch 收敛步数可能不同 (break 条件按 batch 均值余弦): 统一 pad
    # 到最大长度 (重复末点), 保证每点特征矩阵行对齐
    max_t = max(len(t) for t in traj_batches)
    points = {}
    for t in range(max_t):
        cols = []
        for traj in traj_batches:
            cols.append(traj[min(t, len(traj) - 1)])
        points[f"t{t}"] = torch.cat(cols)
    # dz 统计 (仅真实发生的步, 均值±std 按步聚合)
    dz_stats = {}
    n_steps = max(len(d) for d in dz_batches) if dz_batches else 0
    for s in range(n_steps):
        vals = [d[s] for d in dz_batches if len(d) > s]
        dz_stats[f"dz{s}"] = float(np.mean(vals))
    return points, dz_stats, conv_all, mag_all


# =========================================================================
# 2. 探针 (只在训练折拟合; 跨轨迹评估)
# =========================================================================
def _fit_probe_ctx(Xtr, ytr):
    """守卫: 训练标签 <2 类或样本 <10 → None (quick 模式单被试折)."""
    if len(np.unique(ytr)) < 2 or len(Xtr) < 10:
        return None
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=PROBE_MAX_ITER, C=PROBE_C, n_jobs=-1)
    clf.fit(sc.transform(Xtr), ytr)
    return lambda Xte: float(clf.score(sc.transform(Xte), ytr))


# =========================================================================
# 3. LOSO 驱动 (训练循环逐行同 v12)
# =========================================================================
def run_iter_probe(X, y, subj, pair_idx, wid, seeds, epochs, mname, done,
                   save_fn, tag):
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        for s in range(Ns):
            key = f"probe_{mname}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                continue
            tm = subj == s
            trm = ~tm
            X_train, y_train = X[trm], y[trm]
            X_test, y_test = X[tm], y[tm]
            subj_train = subj[trm].numpy()

            train_glob = torch.nonzero(trm).flatten().tolist()
            g2l = {g: li for li, g in enumerate(train_glob)}
            pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                        if a in g2l and b in g2l}

            t0 = time.time()
            plv_adj = V5.compute_plv_adjacency(V5.REGION_GROUPS, X_train)
            model = V5.MODEL_SPECS[mname]["fn"](plv_adj).to(V5.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=V5.LR,
                                    weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)
            for ep in range(epochs):
                model.set_epoch(ep, epochs)
                loss = V5.train_epoch_dame(model, X_train, y_train, pair_map,
                                           opt)
                sched.step()
            model.eval()
            dame_acc, _ = V5.evaluate(model, X_test, y_test, is_dame=True)
            print(f"  [{s + 1}/{Ns}] seed{seed} trained "
                  f"acc={dame_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

            points, dz_stats, conv, mag = extract_traj(model, X_train)
            y_np = y_train.numpy()

            # 两个锚点拟合 (t0 / t*), 各跨全轨迹评估
            t_keys = sorted(points.keys(), key=lambda k: int(k[1:]))
            t_star = t_keys[-1]
            table = {"dame_acc": dame_acc, "conv_mean": float(np.mean(conv)),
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
            save_fn(key, table)
            _print_fold(t_keys, table)
            del model, points
            torch.cuda.empty_cache()


def _print_fold(t_keys, table):
    print(f"    dame_acc(LOSO@z*)={table['dame_acc'] * 100:.2f}%", flush=True)
    print(f"    {'t':>4} {'emo@t0':>8} {'emo@t*':>8} {'subj@t0':>8} "
          f"{'subj@t*':>8} {'||dz||':>8}", flush=True)
    for tk in t_keys:
        row = table[tk]
        dz = table["dz"].get(f"dz{int(tk[1:])}", float("nan"))
        print(f"    {tk:>4} {row['emo@t0'] * 100:7.2f}% {row['emo@tstar'] * 100:7.2f}% "
              f"{row['subj@t0'] * 100:7.2f}% {row['subj@tstar'] * 100:7.2f}% "
              f"{dz:8.4f}", flush=True)


def summarize(done, mname, n_subjects):
    print(f"\n{'=' * 80}\nV14 ITERATION-TRAJECTORY DUAL PROBE "
          f"({mname}, {n_subjects} subj)\n{'=' * 80}", flush=True)
    keys = [k for k in done if k.startswith(f"probe_{mname}")]
    if not keys:
        print("(无数据)", flush=True)
        return
    # 聚合: 各 t 点探针精度均值 + LOSO 均值
    agg = {}
    dame_accs = []
    for k in keys:
        e = done[k]
        dame_accs.append(e["dame_acc"])
        for tk, v in e.items():
            if not tk.startswith("t") or not isinstance(v, dict):
                continue
            for metric, val in v.items():
                agg.setdefault((tk, metric), []).append(val)
    print(f"dame_acc(LOSO) mean={np.mean(dame_accs) * 100:.2f}% "
          f"(n={len(dame_accs)})", flush=True)
    print(f"{'t':>4} {'emo@t0':>8} {'emo@t*':>8} {'subj@t0':>8} "
          f"{'subj@t*':>8}", flush=True)
    for tk in sorted({tk for tk, _ in agg}, key=lambda x: int(x[1:])):
        vals = {m: np.nanmean([v for v in agg[(tk, m)] if not np.isnan(v)])
                for m in ("emo@t0", "emo@tstar", "subj@t0", "subj@tstar")}
        print(f"{tk:>4} {vals['emo@t0'] * 100:7.2f}% {vals['emo@tstar'] * 100:7.2f}% "
              f"{vals['subj@t0'] * 100:7.2f}% {vals['subj@tstar'] * 100:7.2f}%",
              flush=True)
    # 结局裁决提示 (A/B/C)
    tstar_keys = [tk for tk, _ in agg if not tk == "t0" and tk.startswith("t")]
    t_star = max(tstar_keys, key=lambda k: int(k[1:]))
    emo0 = np.nanmean(agg[("t0", "emo@tstar")])
    emos = np.nanmean(agg[(t_star, "emo@tstar")])
    sub0 = np.nanmean(agg[("t0", "subj@tstar")])
    subs = np.nanmean(agg[(t_star, "subj@tstar")])
    print(f"\n轨迹语义签名: emo t0→t* = {emo0 * 100:.1f}%→{emos * 100:.1f}%; "
          f"subj t0→t* = {sub0 * 100:.1f}%→{subs * 100:.1f}% "
          f"(随机线 emo=25% subj=7.1%)", flush=True)
    print("裁决提醒: LOSO 列必须与基线 (v5_discr_fix_full) 对比 — "
          "A=链成立 / B=捷径不伤精度 / C=恢复捷径", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=str, default="42")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--models", type=str, default="C5-NoPred")
    ap.add_argument("--tag", type=str, default="v14_iter_probe")
    args = ap.parse_args()

    seeds = [int(x) for x in args.seeds.split(",")]
    if args.quick:
        args.subjects = 2
        args.epochs = 3
        args.tag = args.tag + "_q"          # v5f 教训: quick 独立 tag
    if args.fast:
        args.subjects = args.fast

    X, y, subj, pair_idx, wid = V5.load_raw_with_pairs(
        n_subjects=args.subjects)
    out_path = os.path.join(RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path, encoding="utf-8")) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w", encoding="utf-8"), indent=2)

    print(f"[v14] mname={args.models} subjects={args.subjects} "
          f"epochs={args.epochs} seeds={seeds} tag={args.tag}", flush=True)
    run_iter_probe(X, y, subj, pair_idx, wid, seeds, args.epochs,
                   args.models, done, save_fn, args.tag)
    summarize(done, args.models, args.subjects)


if __name__ == "__main__":
    main()
