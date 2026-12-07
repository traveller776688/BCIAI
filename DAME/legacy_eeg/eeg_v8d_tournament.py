#!/usr/bin/env python3
"""
EEG v8d — 无泄漏被试内协议擂台赛 (独立文件)
==================================================================================
动机 (2026-08-31 用户指令): v8b 确立无泄漏被试内协议 (试次级 GroupKFold) 下
  SVC = 54.59; v8c 正在跑 DAME 同协议. 用户要求把 DANN 等经典方法也拉上同一
  擂台对比. 本文件三臂: MLP-NoAdapt (纯源 CE) / DANN (对抗对齐) / DeepCORAL
  (二阶统计对齐, coral 权重 0.5 = 主文件口径), 官方 DE 特征, 与 v8b SVC 完全
  同预处理 (逐被试 z-score, 传导式) 同切分器同种子.
  判读: 若三臂 ≈ SVC 54.59 → 被试内 iid 场景对齐机制无增益 (域差≈0, 符合
  预期); 若显著高于 → 深度主干在无泄漏口径确实涨; 与 T-DAME 对比 → DAME vs
  经典方法在诚实协议上的排位.

协议 (与主表 LOSO 不可比 — 附录/敏感性):
  - 每被试独立: GroupKFold(5) 按试次整组切分 (无泄漏); 训练 = 4/5 试次,
    测试 = 1/5 试次 (同一被试, iid 近似).
  - 逐被试 z-score 用该被试全部窗口统计量 (v8b SVC 同款, 传导式, 无标签).
  - DANN/DeepCORAL 目标域 = 测试折窗口 (无标签, 传导式 — 与 v5c 同口径);
    被试内目标域与源域近似同分布, 对齐机制预期增益≈0, 如实报告.
  - 预算 50ep (v5f/v5g 深度臂口径); 默认 1 种子 (42), --seeds 可扩.
  - 本文件只跑 T 协议 (诚实口径); W (窗口级) 扩展留待后续, 键名含 _T_ 以区分.
  - done 缓存只认名字不认口径 (v5f 教训): --quick 自动加 _quick 后缀.
"""
import argparse, json, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import GroupKFold

import eeg_v5_coupling_experiment as M
import eeg_v5g_pipeline_fix as G5
import eeg_v5c_classic_uda as C5
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8d-tournament] Device: {M.DEVICE}")

ARMS = ["MLP-NoAdapt", "DANN", "DeepCORAL"]

# =========================================================================
# 1. DeepCORAL 臂 (MLP 编码器 + coral 对齐, 权重 0.5 = 主文件口径)
# =========================================================================
class CoralMLP(nn.Module):
    def __init__(self, d_in=310, nc=M.N_CLASSES, w=0.5):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)   # 310→256→128 (v5c/v5g 同款)
        self.task = nn.Linear(self.fd, nc)
        self.w = w

    def forward(self, X):
        return self.task(self.enc(X))

    def coral(self, Xs, Xt):
        return M.DeepCORAL_Raw.coral_loss(self.enc(Xs), self.enc(Xt))

def train_epoch_coral(model, Xs, ys, Xt, opt, bs=M.BATCH_SIZE):
    model.train()
    n = Xs.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        tbidx = torch.randint(0, Xt.size(0), (len(bidx),), device=Xt.device)
        zs, zt = Xs[bidx], Xt[tbidx]
        ce = F.cross_entropy(model.task(model.enc(zs)), ys[bidx], label_smoothing=0.1)
        loss = ce + model.w * model.coral(zs, zt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / max(1, int(np.ceil(n / bs)))

# =========================================================================
# 2. 折驱动器 (每被试独立: GroupKFold(5) 按试次整组, 同 v8b)
# =========================================================================
def run_fold_arm(arm, Xde, y, subj, trial, seeds, epochs, done, save_fn,
                 verbose=True):
    X_work = G5.zscore_per_subject(Xde, subj)      # v8b SVC 同款预处理
    Ns = int(subj.max()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            sm = subj == s
            idx_glob = np.where(sm)[0]
            ys_np = y[sm]
            groups = trial[sm]
            splits = list(GroupKFold(n_splits=5).split(ys_np, ys_np, groups))
            accs = []
            for fi, (tri, vai) in enumerate(splits):
                key = f"{arm}_T_s{s}_f{fi}_seed{seed}"
                if key in done:
                    accs.append(done[key]); continue
                t0 = time.time()
                Xs = torch.from_numpy(X_work[idx_glob[tri]]).float().to(M.DEVICE)
                Xt = torch.from_numpy(X_work[idx_glob[vai]]).float().to(M.DEVICE)
                ys_t = torch.from_numpy(ys_np[tri]).long().to(M.DEVICE)
                yt_t = torch.from_numpy(ys_np[vai]).long()
                if arm == "MLP-NoAdapt":
                    model = G5.NoAdaptMLP().to(M.DEVICE)
                elif arm == "DANN":
                    model = C5.DANN_MLP().to(M.DEVICE)
                else:
                    model = CoralMLP().to(M.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                for ep in range(epochs):
                    if arm == "DANN":
                        model.set_lam(C5.lam_schedule(ep, epochs))
                        loss = C5.train_epoch_adv(model, Xs, ys_t, Xt, opt,
                                                  kind="dann")
                    elif arm == "DeepCORAL":
                        loss = train_epoch_coral(model, Xs, ys_t, Xt, opt)
                    else:
                        loss = G5.train_epoch_mlp(model, Xs, ys_t, opt)
                    sched.step()
                acc, _ = M.evaluate(model, Xt, yt_t)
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
# 3. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1,
                    help="默认 1 种子 (42); 可扩 3")
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50,
                    help="深度臂预算 (v5f/v5g 口径)")
    ap.add_argument("--tag", type=str, default="v8d_tournament")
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

    Xde, y, subj, sess, trial = V8.load_official_de_trial(args.subjects)
    print(f"[官方 DE] {Xde.shape[0]} 窗 × {Xde.shape[1]} 维, "
          f"classes={np.bincount(y).tolist()}")

    for arm in arms:
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        run_fold_arm(arm, Xde, y, subj, trial, seeds, args.epochs, done, save_fn)

    # ---- Summary + 侧比锚点 ----
    print(f"\n{'=' * 70}\nV8D TOURNAMENT SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"官方 de_movingAve, 被试内试次级 GroupKFold(5), 无泄漏)\n{'=' * 70}")
    stats = {}
    Ns = int(subj.max()) + 1
    for name in arms:
        per_s = []
        for s in range(Ns):
            accs = [v for k, v in done.items()
                    if k.startswith(f"{name}_T_s{s}_") and isinstance(v, float)]
            if accs:
                per_s.append(np.mean(accs))
        folds = [v for k, v in done.items()
                 if k.startswith(f"{name}_T_") and isinstance(v, float)]
        stats[name] = {
            "mean": float(np.mean(folds)) if folds else None,
            "std": float(np.std(folds, ddof=1)) if len(folds) > 1 else 0.0,
            "n_folds": len(folds),
            "per_subject": [float(x) for x in per_s],
        }
        if stats[name]["mean"] is None:
            print(f"{name:<14} (无结果)")
            continue
        print(f"{name:<14} {stats[name]['mean'] * 100:>6.2f}±"
              f"{stats[name]['std'] * 100:.2f} (n={stats[name]['n_folds']})  "
              f"per-subject: " + " ".join(f"{x * 100:4.1f}" for x in per_s))

    print("\n侧比锚点 (同协议; SVC 同切分器同种子, DAME 折数独立):")
    vb = os.path.join(M.RESULTS_DIR, "eeg_v8b_sanity_full_results.json")
    if os.path.exists(vb):
        d8 = json.load(open(vb))
        vals = [v for k, v in d8.items()
                if k.startswith("T-Fix_") and isinstance(v, float)]
        if vals:
            print(f"  v8b T-Fix (SVC, 官方DE) = {np.mean(vals) * 100:.2f}% "
                  f"(n={len(vals)})")
    vc = os.path.join(M.RESULTS_DIR, "eeg_v8c_dame_sanity_full_results.json")
    if os.path.exists(vc):
        dc = json.load(open(vc))
        vals = [v for k, v in dc.items()
                if k.startswith("T-DAME_") and isinstance(v, float)]
        if vals:
            print(f"  v8c T-DAME (原始窗 PLV, 15ep) = {np.mean(vals) * 100:.2f}% "
                  f"(n={len(vals)}, 进行中)")
        else:
            print("  v8c T-DAME 未完成 (运行中)")
    print("  主表 LOSO (跨被试): DAME 34.37 / DeepCORAL 31.42 / 经典 UDA ≈32")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "被试内试次级 GroupKFold(5) 无泄漏, 官方 de_movingAve, "
                    "逐被试 z-score (传导式, v8b SVC 同款), 深度臂预算 = epochs "
                    "参数, DANN/DeepCORAL 目标域 = 测试折窗口 (无标签传导式). "
                    "与主表 LOSO 不配对.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8d_tournament_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8d log] {it_path}")

if __name__ == "__main__":
    main()
