#!/usr/bin/env python3
"""
EEG v5b-UDA — transductive UDA on DAME-C5 (新文件, 主管线零改动导入)
==================================================================================
动机 (2026-08-29 用户指令): 直接迁移天花板~40% (DE+LOSO, Suo&Li 2026), 而
  2025 UDA 系 SOTA (MCTL-SLAC 72.6 / Coarse-to-Fine 82.8 / DDSPR 78.0) 的差距
  就来自"看没看到测试数据". 本文件把协议升级为 transductive UDA, 并对比三种
  DAME 原生对齐机制 vs 通用对齐基线.

协议 (诚实口径):
  - LOSO 折叠与主表完全一致 (同一被试划分/同一测试集, 可比性唯一来源);
    每折训练额外喂目标被试的**无标签窗口** (transductive; 标签绝不进损失).
  - 与主文件 DeepCORAL 臂同口径 (论文表 I 已脚注"无标签目标访问") — 本文件的
    DeepCORAL-UDA 臂 = 主文件 train_epoch_coral 原样, 重跑只为同折配对.
  - 已知事实 (写进判读): 主表 DeepCORAL 31.42 (带目标数据) < DAME 直接迁移
    34.37 — 通用特征层 CORAL 对齐已输; 本实验的问题 = DAME 原生表示对齐能否赢.

三对齐机制 (并行对比, 权重与基线同预算):
  UDA-Coup:    CORAL 对齐耦合表示 (coup_pool = H_coup 池化, D=256), w=0.5
  UDA-Z:       CORAL 对齐水循环本征 (Z_star, K=32), w=0.5
  UDA-Adv:     DANN 式对抗 (GRL, 二分类判别器吃融合特征 f, D=256), w=0.1
  UDA-NoAlign: 同循环无对齐 — 下界 = 直接迁移, 兼校验新循环与主表等价
  权重对齐基线: 0.5 = 主文件 DeepCORAL 的 CORAL 权重; 0.1 = 主文件 DANN 的
  域损失权重 — 同一调参预算, 不偷跑.

所有 DAME 臂 = C5-NoPred 主配置 (use_pred=False, society="mutual"),
  即论文主结果 34.37 的那一版, 保证 Δ 只归因于对齐项.

判读 (P6 伞条款): 点单位 (Δ×100), |Δ|<1.0 → NEUTRAL 优先于 ±0.5 名义标注;
  配对 t 检验 p 值作参考; 无论符号一律如实落盘 uda_iterations.jsonl.
"""
import math, json, time, os, sys, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5b-UDA] Device: {M.DEVICE}")

# =========================================================================
# 1. UDA_DAME — 基座零改动, 只在训练损失上加对齐项 (推理路径与主表一致)
# =========================================================================
class UDA_DAME(M.DAME_Coupling):
    """DAME_Coupling (C5-NoPred 主配置) + transductive 对齐模块.
    align: "none"/"coup"/"z"/"adv" (见文件头). 推理 forward 与主表逐位一致 —
    对齐只通过训练损失起作用, 测试时不注入任何目标统计量."""

    def __init__(self, align="none", align_weight=0.5, plv_adj=None, **kw):
        super().__init__(plv_adj=plv_adj, society="mutual", **kw)
        self.align = align
        self.align_weight = align_weight
        self._lam = 0.0                       # 对抗调度 (adv 专用)
        if align == "adv":
            self.domain_disc = nn.Sequential(
                nn.Linear(M.D_MODEL, 64), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(64, 2))

    def set_lam(self, lam):
        self._lam = lam

    def align_loss(self, out_s, out_t):
        """对齐损失: source 与 target 无标签批次的表示分布. 无梯度时返回标量0."""
        if self.align == "coup":
            return self.align_weight * M.DeepCORAL_Raw.coral_loss(
                out_s["coup_pool"], out_t["coup_pool"])
        if self.align == "z":
            return self.align_weight * M.DeepCORAL_Raw.coral_loss(
                out_s["Z_star"], out_t["Z_star"])
        if self.align == "adv":
            f = torch.cat([out_s["f"], out_t["f"]], dim=0)
            dom = torch.cat([
                f.new_zeros(out_s["f"].size(0), dtype=torch.long),
                f.new_ones(out_t["f"].size(0), dtype=torch.long)], dim=0)
            logits = self.domain_disc(M.GradReverse.apply(f, self._lam))
            return self.align_weight * F.cross_entropy(logits, dom)
        return torch.tensor(0.0, device=out_s["logits"].device)

# =========================================================================
# 2. DANN-UDA — 经典 UDA DANN (二分类 source/target 判别器, 目标窗口参与对抗)
#    与主文件 DANN_Raw 的区别: 域判别器二分类且吃目标无标签数据 (主文件版
#    只判别训练被试间, 没吃目标 — 28.13 是饿着跑的数字, 本臂才是其原生协议)
# =========================================================================
class DANN_UDA_Raw(nn.Module):
    def __init__(self, C=62, nc=M.N_CLASSES):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(1, 32, (1, 33), padding=(0, 16)), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, (1, 33), padding=(0, 16)), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 8)))
        with torch.no_grad():
            self.fd = self.feature(torch.zeros(1, 1, C, M.WINDOW_SAMPLES)).numel()
        self.task_clf = nn.Linear(self.fd, nc)
        self.domain_clf = nn.Sequential(
            nn.Linear(self.fd, 64), nn.ReLU(), nn.Dropout(0.3), nn.Linear(64, 2))
        self._lam_epoch = 0

    def forward(self, X):
        f = self.feature(X.unsqueeze(1)).flatten(1)
        return {"logits": self.task_clf(f), "features": f}

# =========================================================================
# 3. Transductive 训练循环
# =========================================================================
def train_epoch_uda(model, X_src, y_src, X_tgt, opt, bs=M.BATCH_SIZE,
                    use_align=True):
    """source 带标签 + target 无标签窗口. 对齐项只吃表示, 标签绝不进损失.
    返回 (mean_loss, mean_align_loss) — align 项轨迹是诊断 (对齐是否真的发生)."""
    model.train()
    n, n_t = X_src.size(0), X_tgt.size(0)
    idx = torch.randperm(n)
    total_loss, total_align, n_b = 0.0, 0.0, 0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        xb = X_src[bidx].to(M.DEVICE)
        yb = y_src[bidx].to(M.DEVICE)
        out_s = model(xb)
        loss = model.compute_loss(out_s, yb, None)
        align = 0.0
        if use_align:
            ti = torch.randint(0, n_t, (xb.size(0),))
            out_t = model(X_tgt[ti].to(M.DEVICE))
            align = model.align_loss(out_s, out_t)
            loss = loss + align
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item(); total_align += float(align)
        n_b += 1
    return total_loss / max(n_b, 1), total_align / max(n_b, 1)

def train_epoch_dann_uda(model, X_src, y_src, X_tgt, opt, bs=M.BATCH_SIZE):
    model.train()
    n, n_t = X_src.size(0), X_tgt.size(0)
    idx = torch.randperm(n)
    total_loss, n_b = 0.0, 0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        xb = X_src[bidx].to(M.DEVICE)
        yb = y_src[bidx].to(M.DEVICE)
        ti = torch.randint(0, n_t, (xb.size(0),))
        xt = X_tgt[ti].to(M.DEVICE)
        out_s = model(xb)
        out_t = model(xt)
        lam = min(1.0, 2.0 * model._lam_epoch / max(M.EPOCHS - 1, 1))
        fs = M.GradReverse.apply(out_s["features"], lam)
        ft = M.GradReverse.apply(out_t["features"], lam)
        dom_loss = 0.5 * (
            F.cross_entropy(model.domain_clf(fs), fs.new_zeros(fs.size(0), dtype=torch.long)) +
            F.cross_entropy(model.domain_clf(ft), ft.new_ones(ft.size(0), dtype=torch.long)))
        loss = F.cross_entropy(out_s["logits"], yb, label_smoothing=0.1) + 0.1 * dom_loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item(); n_b += 1
    return total_loss / max(n_b, 1)

# =========================================================================
# 4. LOSO-UDA — 折叠与主表一致, 唯一区别 = 目标无标签窗口进训练
# =========================================================================
UDA_ARMS = {
    # name: (align, kind)  kind: dame / dann / coral
    "UDA-Coup":     ("coup", "dame"),
    "UDA-Z":        ("z",    "dame"),
    "UDA-Adv":      ("adv",  "dame"),
    "UDA-NoAlign":  ("none", "dame"),
    "DANN-UDA":     (None,   "dann"),
    "DeepCORAL-UDA": (None,  "coral"),
}

def _build_dame(align, plv_adj, align_weight):
    w = 0.1 if align == "adv" else align_weight   # adv 与主文件 DANN 域损失同预算 0.1
    return UDA_DAME(align=align, align_weight=w, plv_adj=plv_adj,
                    use_pred=False)   # C5-NoPred 主配置 (论文主结果口径)

def loso_uda(align, kind, X, y, subj, pair_idx, seeds, epochs, tag,
             align_weight, done_folds, save_fn, verbose=True):
    Ns = int(subj.max().item()) + 1
    per_seed = {}
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"{tag}_{kind}_s{s}_seed{seed}"
            if done_folds and key in done_folds:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s; trm = ~tm
            X_train, y_train = X[trm], y[trm]
            X_test, y_test = X[tm], y[tm]
            X_tgt = X[tm]                       # transductive: 目标无标签窗口

            plv_adj = None
            if kind == "dame":
                plv_adj = M.compute_plv_adjacency(M.REGION_GROUPS, X_train)

            if kind == "dame":
                model = _build_dame(align, plv_adj, align_weight).to(M.DEVICE)
            elif kind == "dann":
                model = DANN_UDA_Raw().to(M.DEVICE)
                model._lam_epoch = 0
            else:
                model = M.DeepCORAL_Raw().to(M.DEVICE)

            opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)

            t0 = time.time()
            for ep in range(epochs):
                try:
                    import faulthandler as _fh
                    _fh.cancel_dump_traceback_later()
                    _fh.dump_traceback_later(600, exit=True)
                except Exception:
                    pass
                if kind == "dame":
                    model.set_epoch(ep, epochs)
                    # lam 与主文件 DANN 公式逐字一致 (min(1, 2·ep/(EPOCHS-1)))
                    model.set_lam(min(1.0, 2.0 * ep / max(M.EPOCHS - 1, 1)))
                    loss, align = train_epoch_uda(
                        model, X_train, y_train, X_tgt, opt,
                        use_align=(align != "none"))
                elif kind == "dann":
                    model._lam_epoch = ep
                    loss = train_epoch_dann_uda(model, X_train, y_train, X_tgt, opt)
                    align = 0.0
                else:
                    loss = M.train_epoch_coral(model, X_train, y_train, X_tgt, opt)
                    align = 0.0
                sched.step()
                if verbose and (ep % 5 == 4 or ep == epochs - 1):
                    acc, _ = M.evaluate(model, X_test, y_test, is_dame=True)
                    print(f"    [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                          f"align={align:.5f} val_acc={acc:.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)

            if kind == "dame" and getattr(model, "mutual", None) is not None:
                model.mutual.calibrate_omega()

            acc, pred = M.evaluate(model, X_test, y_test, is_dame=True)
            per_seed[key] = acc
            per_class = {c: (pred == c).float().mean().item() for c in range(M.N_CLASSES)}
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"per_class={per_class} ({time.time() - t0:.0f}s)", flush=True)

            if kind == "dame":
                test_glob = torch.nonzero(tm).flatten().tolist()
                g2l_t = {g: li for li, g in enumerate(test_glob)}
                pair_map_test = {g2l_t[a]: g2l_t[b] for a, b in pair_idx.tolist()
                                 if a in g2l_t and b in g2l_t}
                diag = M.collect_diag(model, X_test, y_test, pair_map_test)
                ddir = os.path.join(M.RESULTS_DIR, "diag_uda")
                os.makedirs(ddir, exist_ok=True)
                np.savez(os.path.join(ddir, f"{key}.npz"), **diag)
                print(f"    [diag] selfMSE={diag['self_pred_mse']:.4f} "
                      f"driftCos={diag.get('cross_trial_drift_cos', float('nan')):.3f}",
                      flush=True)
            if save_fn:
                save_fn(key, acc)
            del model, opt
            torch.cuda.empty_cache()
    return per_seed

# =========================================================================
# 5. Main
# =========================================================================
def main():
    import argparse
    from scipy import stats as sps
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: use first N subjects")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=M.EPOCHS)
    ap.add_argument("--tag", type=str, default="v5buda")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 6 臂: " + ",".join(UDA_ARMS))
    ap.add_argument("--align-weight", type=float, default=0.5,
                    help="coup/z 的 CORAL 权重 (adv 臂固定 0.1, 与主文件 DANN 同预算)")
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    arms = args.models.split(",") if args.models else list(UDA_ARMS)
    for a in arms:
        if a not in UDA_ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {list(UDA_ARMS)}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = {}
    if os.path.exists(out_path):
        done = json.load(open(out_path))

    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects=args.subjects)

    def save_fn(key, acc):
        done[key] = acc
        json.dump(done, open(out_path, "w"), indent=2)

    for name in arms:
        align, kind = UDA_ARMS[name]
        print(f"\n{'=' * 60}\nARM: {name} (align={align}, kind={kind})\n{'=' * 60}",
              flush=True)
        loso_uda(align, kind, X, y, subj, pair_idx, seeds,
                 epochs=args.epochs, tag=name, align_weight=args.align_weight,
                 done_folds=done, save_fn=save_fn)

    # ---- Summary ----
    stats = {}
    for name in arms:
        fold_accs = [v for k, v in done.items()
                     if k.startswith(f"{name}_") and isinstance(v, float)]
        if not fold_accs:
            continue
        stats[name] = {
            "mean": float(np.mean(fold_accs)),
            "std": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
            "n_folds": len(fold_accs), "folds": fold_accs,
        }

    print(f"\n{'=' * 70}\nUDA ITERATION SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, transductive)\n"
          f"{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<16} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} (n={s['n_folds']})")

    # ---- 配对裁决 vs UDA-NoAlign (点单位, P6 伞条款 |Δ|<1.0 → NEUTRAL) ----
    noa = stats.get("UDA-NoAlign")
    paired = {}
    if noa and noa["n_folds"]:
        print("\n配对 Δ vs UDA-NoAlign (同折同种子):")
        for name in arms:
            if name == "UDA-NoAlign" or name not in stats:
                continue
            keys = sorted(set(done) & {k for k in done
                          if k.startswith(name + "_")})
            deltas, wins, n_pairs = [], 0, 0
            for k in keys:
                bk = k.replace(name, "UDA-NoAlign", 1)
                if bk in done and k in done:
                    d = (done[k] - done[bk]) * 100
                    deltas.append(d); n_pairs += 1
                    wins += (d > 0)
            if n_pairs < 2:
                print(f"  {name:<14} 配对不足 (n={n_pairs})")
                continue
            mean_d = float(np.mean(deltas))
            t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
            verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                ("POS" if mean_d >= 1.0 else "NEG")
            paired[name] = {"delta_points": mean_d, "wins": wins,
                            "n": n_pairs, "p": float(p), "verdict": verdict}
            print(f"  {name:<14} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
                  f"p={p:.3f} → {verdict}")
    else:
        print("\n(无 UDA-NoAlign 结果, 跳过配对裁决)")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "transductive-UDA-LOSO (目标无标签窗口进训练, 测试集与主表一致)",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "align_weight": args.align_weight, "models": stats,
        "paired_vs_noalign": paired,
    }
    it_path = os.path.join(M.RESULTS_DIR, "uda_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[uda log] {it_path}")

if __name__ == "__main__":
    main()
