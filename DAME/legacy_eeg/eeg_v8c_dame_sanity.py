#!/usr/bin/env python3
"""
EEG v8c — DAME 被试内随机切分实测 (独立文件)
==================================================================================
动机 (2026-08-31 用户指令): v8b 已证明管线无罪 (SVC: 窗口级随机切分 88.76 /
  试次级切分 54.59 / 打乱 26.35≈25). 用户问题: "DAME 自己在泄露协议上能到
  多少?" 本文件把 DAME-C5 架构/损失/PLV 计算零改动, 只换折结构 — 被试内随机
  切分, 与 v8b 同切分器同种子:
    W-DAME 窗口级 StratifiedKFold(5, shuffle) — 泄露口径 (文献被试内报法;
          试次级泄漏 ~34 点已在 v8b 量化);
    T-DAME 试次级 GroupKFold(5) — 无泄漏口径.
  判读: W-DAME ≈ 88 (与 v8b W-Fix 同档) → DAME 也能吃满泄露红利, 架构不拖后腿;
    T-DAME vs v8b T-Fix (54.59) 与主表 LOSO 34.37 → DAME 真实能力阶梯
    (会话依赖 < 试次切分 < 窗口切分).

协议差异 (与主表 LOSO 不可比 — 本文件只做协议敏感性/附录材料):
  - 原始窗 = 官方口径 4s/1s stride (G5.load_raw_offwin, 39 窗/试次); 主表
    DAME 34.37 是 2s stride — 同口径 LOSO 锚点 = v5g L4 DAME-offwin, 不在本文件.
  - 折内 cross-trial pair 与 PLV 邻接只用训练集 (v5g dame_session_within 同款
    防泄露口径); 测试集绝不进损失.
  - 窗口级切分的试次级泄漏如实标注 (见 v8b).
  - 默认 1 种子 (42) 控制算力 (75 折/臂), --seeds 可扩 3; 结果键含 seed 便于续跑.
  - done 缓存只认名字不认口径 (v5f 教训): --quick 自动加 _quick 后缀.
"""
import argparse, json, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch

from sklearn.model_selection import StratifiedKFold, GroupKFold

import eeg_v5_coupling_experiment as M
import eeg_v5g_pipeline_fix as G5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8c-dame-sanity] Device: {M.DEVICE}")

ARMS = ["W-DAME", "T-DAME"]

# =========================================================================
# 1. DAME 被试内随机切分 (训练循环 = v5g dame_session_within 的按折移植)
# =========================================================================
def run_dame_split_arm(X, y, subj, pair_idx, wid, seeds, epochs, grouped,
                       done, save_fn, verbose=True):
    """每被试独立: 随机 5 折 → DAME-C5 训练 (15ep) → 测试. 折键与主表无配对."""
    arm = "T-DAME" if grouped else "W-DAME"
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            sm = (subj == s)
            glob_idx = torch.nonzero(sm).flatten().tolist()
            ys_np = y[sm].numpy()
            if grouped:
                groups = ((wid[sm][:, 1] - 1) * 24 + wid[sm][:, 2]).numpy()
                splits = list(GroupKFold(n_splits=5).split(ys_np, ys_np, groups))
            else:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                splits = list(skf.split(ys_np, ys_np))
            accs = []
            for fi, (tri, vai) in enumerate(splits):
                key = f"{arm}_s{s}_f{fi}_seed{seed}"
                if key in done:
                    accs.append(done[key]); continue
                t0 = time.time()
                trg = [glob_idx[i] for i in tri]
                vag = [glob_idx[i] for i in vai]
                X_train, y_train = X[trg], y[trg]
                X_test, y_test = X[vag], y[vag]
                g2l = {g: li for li, g in enumerate(trg)}
                pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                            if a in g2l and b in g2l}
                plv_adj = M.compute_plv_adjacency(M.REGION_GROUPS, X_train)
                model = M.MODEL_SPECS["DAME-C5"]["fn"](plv_adj).to(M.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                for ep in range(epochs):
                    model.set_epoch(ep, epochs)
                    loss = M.train_epoch_dame(model, X_train, y_train, pair_map, opt)
                    sched.step()
                model.mutual.calibrate_omega()
                acc, _ = M.evaluate(model, X_test, y_test, is_dame=True)
                accs.append(acc)
                save_fn(key, acc)
                if verbose:
                    print(f"  [{arm}] s{s + 1}/{Ns} f{fi} seed{seed} "
                          f"acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
                del model, opt
                torch.cuda.empty_cache()
            print(f"  [{arm}] s{s + 1}/{Ns} seed{seed} mean={np.mean(accs):.4f}",
                  flush=True)

# =========================================================================
# 2. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1,
                    help="DAME 折成本高, 默认 1 种子 (42); 可扩 3")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15,
                    help="与主表 DAME 预算一致")
    ap.add_argument("--tag", type=str, default="v8c_dame_sanity")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部: " + ",".join(ARMS))
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.tag += "_quick"          # v5f 教训: done 缓存只认名字不认口径
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界 (ALL_SEEDS 共 3 个)")
    arms = args.models.split(",") if args.models else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {ARMS}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    X, y, subj, pair_idx, wid = G5.load_raw_offwin(args.subjects)
    print(f"[Raw-offwin] {X.shape[0]} 窗 × {X.shape[1]}ch × {X.shape[2]}点, "
          f"classes={dict(Counter(y.tolist()))} | pairs={len(pair_idx)}")

    for arm in arms:
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        run_dame_split_arm(X, y, subj, pair_idx, wid, seeds, args.epochs,
                           arm.startswith("T-"), done, save_fn)

    # ---- Summary + 判读 (与 v8b 同协议侧比, 不同模型 — 不配对, 仅参考) ----
    print(f"\n{'=' * 70}\nV8C DAME SANITY SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"DAME-C5 零改动, 被试内随机切分, 4 类随机 = 25%)\n{'=' * 70}")
    stats = {}
    Ns = int(subj.max().item()) + 1
    for name in arms:
        per_s = []
        for s in range(Ns):
            accs = [v for k, v in done.items()
                    if k.startswith(f"{name}_s{s}_") and isinstance(v, float)]
            if accs:
                per_s.append(np.mean(accs))
        folds = [v for k, v in done.items()
                 if k.startswith(f"{name}_") and isinstance(v, float)]
        stats[name] = {
            "mean": float(np.mean(folds)) if folds else None,
            "std": float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.0,
            "n_folds": len(folds),
            "per_subject": [float(x) for x in per_s],
        }
        if stats[name]["mean"] is None:
            print(f"{name:<10} (无结果)")
            continue
        print(f"{name:<10} {stats[name]['mean'] * 100:>6.2f}±"
              f"{stats[name]['std'] * 100:.2f} (n={stats[name]['n_folds']})  "
              f"per-subject: " + " ".join(f"{x * 100:4.1f}" for x in per_s))

    # 侧比锚点 (同协议不同模型, 不配对 — 仅参考)
    anchors = []
    vb = os.path.join(M.RESULTS_DIR, "eeg_v8b_sanity_full_results.json")
    if os.path.exists(vb):
        d8 = json.load(open(vb))
        for ref, label in [("W-Fix", "v8b SVC 窗口级 (官方DE)"),
                           ("T-Fix", "v8b SVC 试次级 (官方DE)")]:
            vals = [v for k, v in d8.items()
                    if k.startswith(f"{ref}_") and isinstance(v, float)]
            if vals:
                anchors.append(f"{label} = {np.mean(vals) * 100:.2f}% (n={len(vals)})")
    anchors.append("主表 DAME LOSO (2s stride) = 34.37% (跨被试, 无泄漏)")
    if anchors:
        print("\n侧比锚点 (不同模型, 仅参考):")
        for a in anchors:
            print(f"  {a}")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "被试内随机切分 (窗口级 StratifiedKFold / 试次级 GroupKFold), "
                    "DAME-C5 架构/损失/PLV 零改动, 原始窗官方口径 4s/1s stride "
                    "(G5.load_raw_offwin), 折内 pair/PLV 邻接仅训练集, "
                    "预算 = epochs 参数. 协议敏感性, 与主表 LOSO 不配对.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8c_dame_sanity_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8c log] {it_path}")

if __name__ == "__main__":
    main()
