#!/usr/bin/env python3
"""
EEG v8f — DE 主输入 + 水循环 (抛弃 PLV 耦合/脑区假设, 无互助社会, 无泄漏协议)
==================================================================================
动机 (2026-08-31 用户指令): v8c/v8d 判决 PLV 路径在被试内弱于官方 DE (DAME
  42.51 vs DE 系 54.6–59.4). 用户决定: 直接改 DE 主输入, 抛弃耦合脑区假设,
  保留水循环 (蒸馏 + VIB 信息瓶颈), 先不带互助社会, 看无泄漏协议正确率.

设计 (与 v8d 完全同协议同切分器同种子同预处理, 直接可并表):
  - 输入: 官方 de_movingAve (62ch × 5带 = 310 维/4s 窗; v8b 缓存)
  - 编码: 62 通道 token (每个 = 5 维带剖面) → D=256 + 位置编码
    (无脑区聚合, 无 PLV — 耦合脑区假设整体移除)
  - 水循环: 主文件 WaterCycleV2 原样复用 (零改动) — 从 62-token 序列蒸馏
    K 维情绪本征 Z, KL 正则 = VIB 信息瓶颈 (域泛化手段)
  - 融合: proj_pool(池化 token) + proj_z(Z) → clf (无互助社会, 无 PLV,
    无水循环预测头)
  - 协议: 每被试独立 GroupKFold(5) 按试次整组 (无泄漏), 逐被试 z-score
    (v8b/v8d 同款, 传导式无标签), 50ep, seed 42
  判读: vs v8d 表 (DANN 59.37 / MLP 58.55 / DeepCORAL 58.49 / SVC 54.59) —
    ≥60 → 水循环 + DE 组合成为新擂主, 且为"DE 纯 token + 蒸馏"路线提供证据;
    55–60 → 水循环不拖后腿但无增益, 需要 NoWater 对照拆贡献 (后续臂);
    <55 → 水循环结构在 iid 场景有害, 应退化回纯 MLP.

诚实口径:
  - 无泄漏协议与主表 LOSO 不可比 (天花板/敏感性擂台).
  - 默认 1 种子 (42), --seeds 可扩; 折键与 v8d 同构 (GroupKFold seed 42).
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
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8f-de-water] Device: {M.DEVICE}")

ARMS = ["DE-Water"]

# =========================================================================
# 1. DE-WaterNet: 62 通道 token → 水循环蒸馏 → 分类 (无 PLV, 无互助社会)
# =========================================================================
class DE_WaterNet(nn.Module):
    def __init__(self, n_ch=62, d_token=5, D=M.D_MODEL, K=M.K_LATENT,
                 nc=M.N_CLASSES):
        super().__init__()
        self.n_ch = n_ch
        self.tok_proj = nn.Sequential(nn.Linear(d_token, D), nn.LayerNorm(D),
                                      nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, n_ch, D) * 0.02)
        self.water = M.WaterCycleV2(D, K)     # 主文件类零改动
        self.proj_pool = nn.Linear(D, D)
        self.proj_z = nn.Linear(K, D)
        self.clf = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, nc))
        self._current_epoch = 0

    def set_epoch(self, ep, total_epochs=None):
        self._current_epoch = ep

    def forward(self, X):
        """X: (B, 310) → dict (logits, kl_loss, Z)."""
        H = self.tok_proj(X.view(-1, self.n_ch, 5)) + self.pos   # (B, 62, D)
        Z, A, kl, kl_w, convergence, Z_init, reflux_mag = self.water(H)
        f = self.proj_pool(H.mean(1)) + self.proj_z(Z)           # (B, D)
        return {"logits": self.clf(f), "kl_loss": kl, "Z": Z}

    def compute_loss(self, out, labels):
        loss = F.cross_entropy(out["logits"], labels, label_smoothing=0.1)
        warmup = min(1.0, (self._current_epoch + 1) / max(M.KL_WARMUP_EPOCHS, 1))
        return loss + M.KL_W * warmup * out["kl_loss"]

def evaluate_fold(model, Xt, yt):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, Xt.size(0), 512):
            preds.append(model(Xt[i:i + 512])["logits"].argmax(1).cpu())
    return (torch.cat(preds) == yt).float().mean().item()

# =========================================================================
# 2. 折驱动器 (与 v8d 同结构: 每被试 GroupKFold(5) 按试次整组)
# =========================================================================
def run_de_water_arm(Xde, y, subj, trial, seeds, epochs, done, save_fn,
                     verbose=True):
    X_work = G5.zscore_per_subject(Xde, subj)      # v8b/v8d 同款预处理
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
                key = f"DE-Water_s{s}_f{fi}_seed{seed}"
                if key in done:
                    accs.append(done[key]); continue
                t0 = time.time()
                Xs = torch.from_numpy(X_work[idx_glob[tri]]).float().to(M.DEVICE)
                Xt = torch.from_numpy(X_work[idx_glob[vai]]).float().to(M.DEVICE)
                ys_t = torch.from_numpy(ys_np[tri]).long().to(M.DEVICE)
                yt_t = torch.from_numpy(ys_np[vai]).long()
                model = DE_WaterNet().to(M.DEVICE)
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                n = Xs.size(0)
                for ep in range(epochs):
                    model.set_epoch(ep, epochs)
                    model.train()
                    idx = torch.randperm(n)
                    for i in range(0, n, M.BATCH_SIZE):
                        bidx = idx[i:i + M.BATCH_SIZE]
                        out = model(Xs[bidx])
                        loss = model.compute_loss(out, ys_t[bidx])
                        opt.zero_grad(); loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    sched.step()
                acc = evaluate_fold(model, Xt, yt_t)
                accs.append(acc)
                save_fn(key, acc)
                if verbose:
                    print(f"  [DE-Water] s{s + 1}/{Ns} f{fi} seed{seed} "
                          f"acc={acc:.4f} ({time.time() - t0:.0f}s)", flush=True)
                del model, opt
                torch.cuda.empty_cache()
            print(f"  [DE-Water] s{s + 1}/{Ns} seed{seed} mean={np.mean(accs):.4f}",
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
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50,
                    help="与 v8d 深度臂同预算")
    ap.add_argument("--tag", type=str, default="v8f_de_water")
    ap.add_argument("--models", type=str, default="DE-Water")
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
    arms = args.models.split(",")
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
        run_de_water_arm(Xde, y, subj, trial, seeds, args.epochs, done, save_fn)

    # ---- Summary + 擂台侧比 ----
    print(f"\n{'=' * 70}\nV8F DE-WATER SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"官方 DE 主输入 + 水循环, 无 PLV 无互助社会, 试次级 GroupKFold(5))\n{'=' * 70}")
    stats = {}
    Ns = int(subj.max()) + 1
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
            print(f"{name:<12} (无结果)")
            continue
        print(f"{name:<12} {stats[name]['mean'] * 100:>6.2f}±"
              f"{stats[name]['std'] * 100:.2f} (n={stats[name]['n_folds']})  "
              f"per-subject: " + " ".join(f"{x * 100:4.1f}" for x in per_s))

    print("\n无泄漏协议擂台 (同切分器同种子; 锚点来自 v8b/v8c/v8d):")
    refs = [("DANN", "eeg_v8d_tournament_full_results.json"),
            ("MLP-NoAdapt", "eeg_v8d_tournament_full_results.json"),
            ("DeepCORAL", "eeg_v8d_tournament_full_results.json"),
            ("T-Fix (SVC)", "eeg_v8b_sanity_full_results.json"),
            ("T-DAME (PLV)", "eeg_v8c_dame_sanity_full_results.json")]
    for label, fname in refs:
        fp = os.path.join(M.RESULTS_DIR, fname)
        if not os.path.exists(fp):
            continue
        d8 = json.load(open(fp))
        prefix = {"T-Fix (SVC)": "T-Fix_", "T-DAME (PLV)": "T-DAME_"}.get(
            label, f"{label}_")
        vals = [v for k, v in d8.items()
                if k.startswith(prefix) and isinstance(v, float)]
        if vals:
            print(f"  {label:<16} {np.mean(vals) * 100:6.2f}% (n={len(vals)})")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "被试内试次级 GroupKFold(5) 无泄漏, 官方 de_movingAve 主输入, "
                    "逐被试 z-score (v8b/v8d 同款), DE-WaterNet = 62 通道 token "
                    "+ 水循环蒸馏 (无 PLV 无互助社会), 预算 = epochs 参数. "
                    "与主表 LOSO 不配对.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8f_de_water_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8f log] {it_path}")

if __name__ == "__main__":
    main()
