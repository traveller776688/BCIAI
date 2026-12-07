#!/usr/bin/env python3
"""
EEG v7 — 直接迁移提升包 (第一梯队: 增强/预算/Focal, 独立文件)
==================================================================================
动机 (2026-08-30 用户指令): 留在直接迁移口径内提升 DAME。主管线 (C5-NoPred,
  15×3×15ep) 主结果 34.37。本文件对四个独立杠杆逐个隔离验证, 全部保持
  直接迁移 LOSO 协议 (目标被试任何数据不进训练, 与主表同折同种子同测试集)。

臂 (全部 C5-NoPred 配置, 论文主结果那一版):
  Base    15ep, 无增强 — 复现锚点 (必须与主表 34.37 同噪声带内)
  Aug     15ep + EEG 增强 (声明于下)
  Budget  50ep, 无增强 — 预算单独杠杆 (v5f 已证 DANN 不吃预算, DAME 未必)
  Loss    15ep + Focal(γ=2) 替换 CE — 靶向跨被试类坍缩 (v5d/v5e 每折可见)

增强 (aug_batch, 仅训练批, 逐批 0.5 概率):
  gaussian: x + 0.05·σ(x)·N(0,1)    σ(x)=批内样本标准差
  ch_drop:  10% 通道置零 (批内一致掩码)
  time_shift: 循环移位 ±50 样本 (0.25s @200Hz; EEG 短时平移近似)

Focal (Loss 臂): compute_loss 中仅 CE 项换为 Focal(γ=2, 无 label smoothing,
  声明与主文件 CE ls=0.1 的差异); 水循环 KL/互助正交/专用化/门控熵/回流
  等辅助项与主文件完全同权重, 代码逐行对应。

判读 (P6 伞条款): 配对 Δ vs Base 点单位, |Δ|<1.0 → NEUTRAL 优先;
  配对 t 检验 p 作参考; 多种子集成 (每折 3 种子均值) 为事后报告行, 非
  训练模型。落盘 direct_boost_iterations.jsonl。
"""
import json, os, sys, time, warnings
import numpy as np
import torch
import torch.nn.functional as F

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v7-directboost] Device: {M.DEVICE}")

FOCAL_GAMMA = 2.0        # Focal 聚焦参数
AUG_NOISE = 0.05         # 高斯噪声 σ 系数 (×批内std)
AUG_CH_DROP = 0.1        # 通道置零比例
AUG_SHIFT = 50           # 循环移位最大样本数 (0.25s)

# =========================================================================
# 1. FocalDAME — 继承 DAME_Coupling, 仅 CE 项换 Focal, 辅助项逐行对应主文件
# =========================================================================
class FocalDAME(M.DAME_Coupling):
    def compute_loss(self, out, labels, y_next=None, plv_next=None):
        if not self.aux_losses:
            ce = F.cross_entropy(out["logits"], labels, reduction="none")
            probs = F.softmax(out["logits"], 1)
            pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-7, 1.0)
            return ((1 - pt) ** FOCAL_GAMMA * ce).mean()
        ce = F.cross_entropy(out["logits"], labels, reduction="none")
        probs = F.softmax(out["logits"], 1)
        pt = probs.gather(1, labels.unsqueeze(1)).squeeze(1).clamp(1e-7, 1.0)
        loss = ((1 - pt) ** FOCAL_GAMMA * ce).mean()

        if self.use_water:
            warmup = min(1.0, (self._current_epoch + 1) / max(M.KL_WARMUP_EPOCHS, 1))
            loss = loss + M.KL_W * warmup * out["kl_loss"]

        if self.use_mutual:
            gates = out["gates"]
            loss = loss + M.ORTHO_W * self.mutual.ortho_loss()
            loss = loss + M.MUTUAL_W * self.mutual.mutual_loss()
            loss = loss + M.SPEC_W * self.mutual.specialization_loss(gates)
            loss = loss + M.GATE_ENTROPY_W * self.mutual.gate_entropy_loss(gates)

        if self.use_pred and self.pred_head is not None:
            pred = self.pred_head(out["Z_init"], out["A"])
            loss = loss + M.PRED_W * F.mse_loss(
                pred["c_self"], self.pred_head.embed(out["plv"]))
            if y_next is not None:
                stab_warm = min(1.0, max(0.0, (self._current_epoch - 3)) / 5.0)
                stab_target = (labels == y_next).long()
                loss = loss + M.STAB_W * stab_warm * F.cross_entropy(
                    pred["stab_logits"], stab_target)

        if self.use_reflux and isinstance(out["reflux_mag"], torch.Tensor):
            if out["reflux_mag"].numel() == 1:
                loss = loss + M.REFLUX_W * F.relu(0.01 - out["reflux_mag"])
        return loss

# =========================================================================
# 2. EEG 增强 (仅训练批)
# =========================================================================
@torch.no_grad()
def aug_batch(xb):
    """xb: (B, C, T) on device. 逐批 0.5 概率施加: 高斯噪声/通道置零/循环移位."""
    if torch.rand(1).item() < 0.5:
        xb = xb + AUG_NOISE * xb.std() * torch.randn_like(xb)
    if torch.rand(1).item() < 0.5:
        mask = torch.rand(xb.size(1), device=xb.device) > AUG_CH_DROP
        xb = xb * mask.view(1, -1, 1)
    if torch.rand(1).item() < 0.5:
        k = torch.randint(-AUG_SHIFT, AUG_SHIFT + 1, (1,)).item()
        xb = torch.roll(xb, k, dims=-1)
    return xb

# =========================================================================
# 3. 训练循环 (复制主文件 train_epoch_dame, Pass1 加增强钩子)
# =========================================================================
def train_epoch_dame_v7(model, X_train, y_train, pair_map, opt, aug=False,
                        bs=M.BATCH_SIZE):
    model.train()
    total_loss, n_b = 0.0, 0

    # Pass 1: all windows — CE(Focal) + KL + mutual losses + 自洽耦合预测目标
    n = X_train.size(0)
    idx = torch.randperm(n)
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        xb = X_train[bidx].to(M.DEVICE)
        if aug:
            xb = aug_batch(xb)
        yb = y_train[bidx].to(M.DEVICE)
        out = model(xb)
        loss = model.compute_loss(out, yb, None)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += loss.item(); n_b += 1

    # Pass 2: prediction pairs — 与主文件一致 (C5-NoPred use_pred=False 不进入)
    if model.use_pred and pair_map and getattr(model, "aux_losses", True):
        a_list = list(pair_map.keys())
        perm = torch.randperm(len(a_list))
        for i in range(0, len(a_list), bs):
            ba = [a_list[j] for j in perm[i:i + bs].tolist()]
            xb = X_train[ba].to(M.DEVICE)
            yb = y_train[ba].to(M.DEVICE)
            out = model(xb)
            bb = [pair_map[a] for a in ba]
            with torch.no_grad():
                out_b = model(X_train[bb].to(M.DEVICE))
            plv_next = out_b["plv"].detach()
            yb_next = y_train[torch.tensor(bb)].to(M.DEVICE)
            loss = model.compute_loss(out, yb, y_next=yb_next, plv_next=plv_next)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item(); n_b += 1
    return total_loss / max(n_b, 1)

# =========================================================================
# 4. LOSO 驱动器 (镜像主文件 loso_v5; 同折同种子同测试集)
# =========================================================================
ARMS = {
    "Base":   dict(epochs=15, aug=False, focal=False),
    "Aug":    dict(epochs=15, aug=True,  focal=False),
    "Budget": dict(epochs=50, aug=False, focal=False),
    "Loss":   dict(epochs=15, aug=False, focal=True),
}

def make_factory(focal):
    if focal:
        # 与原厂 make_variant 同口径: 关键字传参, society="mutual" = 论文主结果配置
        return lambda plv_adj=None: FocalDAME(
            plv_adj=plv_adj, society="mutual", use_pred=False)
    return M.MODEL_SPECS["C5-NoPred"]["fn"]

def loso_v7(arm, cfg, X, y, subj, pair_idx, seeds, epochs_override,
            done, save_fn, verbose=True):
    Ns = int(subj.max().item()) + 1
    factory = make_factory(cfg["focal"])
    epochs = epochs_override or cfg["epochs"]
    aug = cfg["aug"]
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"{arm}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s; trm = ~tm
            X_train, y_train = X[trm], y[trm]
            X_test, y_test = X[tm], y[tm]

            train_glob = torch.nonzero(trm).flatten().tolist()
            g2l = {g: li for li, g in enumerate(train_glob)}
            pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                        if a in g2l and b in g2l}

            plv_adj = M.compute_plv_adjacency(M.REGION_GROUPS, X_train)
            model = factory(plv_adj).to(M.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)

            t0 = time.time()
            for ep in range(epochs):
                model.set_epoch(ep, epochs)
                loss = train_epoch_dame_v7(model, X_train, y_train, pair_map,
                                           opt, aug=aug)
                sched.step()
                if verbose and (ep % 5 == 4 or ep == epochs - 1):
                    acc, _ = M.evaluate(model, X_test, y_test, is_dame=True)
                    print(f"    [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                          f"val_acc={acc:.3f} ({time.time() - t0:.0f}s)",
                          flush=True)

            acc, pred = M.evaluate(model, X_test, y_test, is_dame=True)
            per_class = {c: (pred == c).float().mean().item()
                         for c in range(M.N_CLASSES)}
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"per_class={per_class} ({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)
            del model, opt
            torch.cuda.empty_cache()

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
    ap.add_argument("--epochs", type=int, default=0,
                    help="覆盖全部臂的 epochs (0=按臂配置)")
    ap.add_argument("--tag", type=str, default="v7_directboost")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 4 臂: " + ",".join(ARMS))
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds = 2, 1
        args.epochs = 2
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    arms = args.models.split(",") if args.models else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {list(ARMS)}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    X, y, subj, pair_idx, _wid = M.load_raw_with_pairs(n_subjects=args.subjects)

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    for arm in arms:
        cfg = ARMS[arm]
        print(f"\n{'=' * 60}\nARM: {arm} (epochs={cfg['epochs']}, "
              f"aug={cfg['aug']}, focal={cfg['focal']})\n{'=' * 60}",
              flush=True)
        loso_v7(arm, cfg, X, y, subj, pair_idx, seeds, args.epochs,
                done, save_fn)

    # ---- Summary ----
    stats = {}
    for arm in arms:
        fold_accs = [v for k, v in done.items()
                     if k.startswith(f"{arm}_") and isinstance(v, float)]
        if not fold_accs:
            continue
        stats[arm] = {
            "mean": float(np.mean(fold_accs)),
            "std": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
            "n_folds": len(fold_accs), "folds": fold_accs,
        }

    print(f"\n{'=' * 70}\nDIRECT-BOOST SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed; DAME C5-NoPred, "
          f"direct LOSO, 与主表同折)\n{'=' * 70}")
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        print(f"{arm:<8} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} "
              f"(n={s['n_folds']})")

    # ---- 多种子集成 (事后报告: 每折 3 种子均值, 非训练模型) ----
    if len(seeds) >= 2:
        print("\n多种子集成 (每折种子均值, 事后报告):")
        ens = {}
        for arm in arms:
            per_fold = {}
            for k, v in done.items():
                if not (k.startswith(f"{arm}_") and isinstance(v, float)):
                    continue
                fkey = k.split("_s")[1].rsplit("_seed", 1)[0]
                per_fold.setdefault(fkey, []).append(v)
            if per_fold:
                accs = [float(np.mean(vs)) for vs in per_fold.values()]
                ens[arm] = (float(np.mean(accs)),
                            float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0)
                print(f"{arm:<8} {ens[arm][0] * 100:>6.2f}±{ens[arm][1] * 100:.2f} "
                      f"(n={len(accs)}折)")

    # ---- 配对裁决 vs Base (点单位, P6 伞条款 |Δ|<1.0 → NEUTRAL) ----
    base = stats.get("Base")
    paired = {}
    if base and base["n_folds"]:
        print("\n配对 Δ vs Base (同折同种子, 点单位):")
        for arm in arms:
            if arm == "Base" or arm not in stats:
                continue
            deltas, wins, n_pairs = [], 0, 0
            for k in sorted(done):
                if not k.startswith(arm + "_"):
                    continue
                bk = k.replace(arm, "Base", 1)
                if bk in done:
                    d = float(done[k] - done[bk]) * 100
                    deltas.append(d); n_pairs += 1
                    wins += int(d > 0)
            if n_pairs < 2:
                print(f"  {arm:<8} 配对不足 (n={n_pairs})")
                continue
            mean_d = float(np.mean(deltas))
            t, p = sps.ttest_rel(deltas, [0.0] * n_pairs)
            verdict = "NEUTRAL" if abs(mean_d) < 1.0 else \
                ("POS" if mean_d >= 1.0 else "NEG")
            paired[arm] = {"delta_points": mean_d, "wins": wins,
                           "n": n_pairs, "p": float(p), "verdict": verdict}
            print(f"  {arm:<8} Δ={mean_d:+.2f}点 ({wins}/{n_pairs}折为正) "
                  f"p={p:.3f} → {verdict}")
    else:
        print("\n(无 Base 结果, 跳过配对裁决)")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "direct-transfer LOSO (DAME C5-NoPred; 同折同种子同测试集"
                    "与主表一致; 增强仅训练批: gaussian σ=0.05·std / 通道置零"
                    "10% / 循环移位±50样本, 各0.5概率; Focal γ=2 仅换CE项, "
                    "辅助项同权重; 集成=事后种子均值)",
        "subjects": args.subjects, "seeds": args.seeds,
        "epochs": {arm: (args.epochs or ARMS[arm]["epochs"]) for arm in arms},
        "models": stats, "paired_vs_base": paired, "seed_ensemble": ens
        if len(seeds) >= 2 else {},
    }
    it_path = os.path.join(M.RESULTS_DIR, "direct_boost_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[direct-boost log] {it_path}")

if __name__ == "__main__":
    main()
