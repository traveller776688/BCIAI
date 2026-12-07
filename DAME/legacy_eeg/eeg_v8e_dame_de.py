#!/usr/bin/env python3
"""
EEG v8e — DAME-DE 混合输入变体 (路线 1, 独立文件, 主文件零改动)
==================================================================================
动机 (2026-08-31): 无泄漏被试内协议擂台赛 (v8b/v8c/v8d) 判决: DE 系模型
  54.6–59.4, DAME-PLV 仅 ~40 — 差距主要归因 PLV 路径在被试内抽信号弱于
  DE. 本文件做路线 1 (最小手术): 把 DAME 的"活动支路"从原始带功率换成
  DE 化输出 (高斯信号下 DE ∝ log(带能量), 端到端可微, 窗口对齐精确),
  PLV 耦合结构件全部保留 (H_coup / W_mutual PLV 邻接初始化 / 耦合门控 /
  水循环). 测: DE 信息注入能补回多少缺口.

改动点 (与主文件逐项对照):
  - plv_coupling 功率输出: pw → log(pw + eps)  (DE 近似; 尺度常数被
    LayerNorm 吸收, 不影响归一化后分布)
  - RegionCouplingV2_DE: forward 与父类逐字一致, 只调用 DE 版 plv_coupling
  - DAME_Coupling_DE: 架构/损失/水循环/互助社会/PLV 邻接零改动, 只换前端
  - 其余 (compute_plv_adjacency / train_epoch_dame / evaluate / 预算)
    全部复用主文件原函数

诚实口径:
  - 本文件 DE = log 带功率的可微近似, 无 LDS 平滑, 与官方 de_movingAve
    口径不同 (官方 DE 无法端到端注入, 故用模型内近似), 如实标注.
  - 与 v8c T-DAME 同折同种子同测试集 (同为 GroupKFold(5) trial 级切分,
    seed 42) — 可直接配对 Δ 归因"功率→DE"的纯特征效应.
  - 默认 15ep (与 T-DAME 同预算), --epochs 可扩.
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

print(f"[v8e-dame-de] Device: {M.DEVICE}")

ARMS = ["T-DAME-DE", "W-DAME-DE"]
DE_EPS = 1e-8

# =========================================================================
# 1. DE 化信号处理 (功率 → log 功率; 其余与主文件 plv_coupling 逐字一致)
# =========================================================================
def plv_coupling_de(reg, pair_i, pair_j, chunk=64):
    """与 M.plv_coupling 唯一差异: power 支路输出 log(pw+eps) (DE 近似).
    reg: (B, R, T) → plv (B, F, P, Tc), de_power (B, F, R, Tc)"""
    B, R, T = reg.shape
    P = len(pair_i)
    T_c = T // M.SUB_WIN
    plv_all, pow_all = [], []
    for (lo, hi) in M.BANDS.values():
        xb = M.bandpass_fft(reg, lo, hi)
        pw = (xb ** 2).reshape(B, R, T_c, M.SUB_WIN).mean(-1)
        pow_all.append(torch.log(pw + DE_EPS))          # ← 唯一改动: DE 化
        ph = torch.angle(M.hilbert_analytic(xb))
        plv_pairs = []
        for c in range(0, P, chunk):
            i1 = pair_i[c:c + chunk]; i2 = pair_j[c:c + chunk]
            d = ph[:, i1, :] - ph[:, i2, :]
            cosv = torch.cos(d).reshape(B, -1, T_c, M.SUB_WIN).mean(-1)
            sinv = torch.sin(d).reshape(B, -1, T_c, M.SUB_WIN).mean(-1)
            plv_pairs.append(torch.sqrt(cosv ** 2 + sinv ** 2))
        plv_all.append(torch.cat(plv_pairs, dim=1))
    return torch.stack(plv_all, dim=1), torch.stack(pow_all, dim=1)

class RegionCouplingV2_DE(M.RegionCouplingV2):
    """前端与父类逐字一致, 只把 plv_coupling 换成 DE 版 (功率→log 功率)."""

    def forward(self, x):
        """x: (B, 62, T) raw → H_coup (B,Tc,D), H_pow (B,Tc,64), plv (B,F,P,Tc)"""
        B, C, T = x.shape
        reg = torch.stack([x[:, g].mean(1) for g in self.groups], dim=1)  # (B,R,T)
        plv, power = plv_coupling_de(reg, self.pair_i, self.pair_j)
        coup_feat = plv.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)      # (B,Tc,F*P)
        pow_feat = power.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)     # (B,Tc,F*R)
        if self.use_coupling:
            H_coup = self.coup_proj(coup_feat) + self.pos_embed
        else:
            H_coup = self.coup_proj(pow_feat) + self.pos_embed
        H_pow = self.pow_proj(pow_feat)
        return H_coup, H_pow, plv

class DAME_Coupling_DE(M.DAME_Coupling):
    """DAME-C5 架构/损失/水循环/互助社会/PLV 邻接零改动, 仅前端换 DE 版."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.coupling = RegionCouplingV2_DE(self.groups, M.D_MODEL,
                                            use_coupling=self.use_coupling)
        if self.use_mutual and self.society == "mutual":
            self.mutual._bind_pair_indices(self.coupling.pair_i,
                                           self.coupling.pair_j)

# =========================================================================
# 2. 折驱动器 (与 v8c run_dame_split_arm 逐字一致, 只换模型构造)
# =========================================================================
def run_dame_de_arm(X, y, subj, pair_idx, wid, seeds, epochs, grouped,
                    done, save_fn, verbose=True):
    arm = "T-DAME-DE" if grouped else "W-DAME-DE"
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
                model = DAME_Coupling_DE(plv_adj=plv_adj).to(M.DEVICE)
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
    ap.add_argument("--epochs", type=int, default=15,
                    help="与 v8c T-DAME 同预算 (15); 可扩 50")
    ap.add_argument("--tag", type=str, default="v8e_dame_de")
    ap.add_argument("--models", type=str, default="T-DAME-DE",
                    help="逗号分隔, 默认只跑 T-DAME-DE (判决场景); W-DAME-DE 可选")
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

    X, y, subj, pair_idx, wid = G5.load_raw_offwin(args.subjects)
    print(f"[Raw-offwin] {X.shape[0]} 窗, classes={dict(Counter(y.tolist()))}")

    for arm in arms:
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        run_dame_de_arm(X, y, subj, pair_idx, wid, seeds, args.epochs,
                        arm.startswith("T-"), done, save_fn)

    # ---- Summary + 配对 Δ vs v8c (同折同种子, 点单位, P6 |Δ|<1.0 → NEUTRAL) ----
    print(f"\n{'=' * 70}\nV8E DAME-DE SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"DAME 功率支路 → log 功率 (DE 近似), 其余零改动)\n{'=' * 70}")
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
            print(f"{name:<12} (无结果)")
            continue
        print(f"{name:<12} {stats[name]['mean'] * 100:>6.2f}±"
              f"{stats[name]['std'] * 100:.2f} (n={stats[name]['n_folds']})  "
              f"per-subject: " + " ".join(f"{x * 100:4.1f}" for x in per_s))

    vc = os.path.join(M.RESULTS_DIR, "eeg_v8c_dame_sanity_full_results.json")
    if os.path.exists(vc):
        dc = json.load(open(vc))
        for arm in arms:
            anc_arm = arm.replace("-DE", "")
            anc = {k: v for k, v in dc.items()
                   if k.startswith(f"{anc_arm}_") and isinstance(v, float)}
            if not anc:
                continue
            deltas, n_pairs = [], 0
            for k in sorted(done):
                if not k.startswith(arm + "_"):
                    continue
                ak = k.replace(arm + "_", anc_arm + "_", 1)
                if ak in anc:
                    deltas.append(float(done[k] - anc[ak]) * 100)
                    n_pairs += 1
            if n_pairs >= 2:
                mean_d = float(np.mean(deltas))
                verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                    ("POS" if mean_d >= 1.0 else "NEG")
                print(f"\n配对 Δ {arm} vs {anc_arm} (同折同种子, 点单位): "
                      f"Δ={mean_d:+.2f}点 (n={n_pairs}) → {verdict} | "
                      f"纯特征效应 (功率→DE)")
            else:
                print(f"\n配对 Δ {arm} vs {anc_arm}: 配对不足 (n={n_pairs})")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "被试内随机切分 (T=试次级 GroupKFold / W=窗口级 StratifiedKFold), "
                    "DAME-C5 零改动仅功率支路 DE 化 (log 带功率, 无 LDS 平滑 — "
                    "与官方 de_movingAve 口径不同, 如实标注), 原始窗官方 4s/1s, "
                    "折内 pair/PLV 邻接仅训练集, 与 v8c 同折同种子同测试集.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8e_dame_de_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8e log] {it_path}")

if __name__ == "__main__":
    main()
