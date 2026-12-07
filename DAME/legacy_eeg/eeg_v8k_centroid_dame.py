#!/usr/bin/env python3
"""
EEG v8k — 质心平移有机融合 DAME (导航先验 + 学习残差, 独立文件)
==================================================================================
动机 (2026-08-31): v8j 判决 — 跨被试悲伤→快乐翻译: 质心平移 +37.8 夺冠,
  学习映射全败 (MLP/DAME 塌缩恒等, DANN 过拟合反向). 用户指令: 把质心平移
  有机融合进 DAME. 本文件设计:
    导航方向 = Δ_centroid (全局, 冻结) + Δ_residual (学习, 零初始化, 小方差)
    DAME 臂: 残差在 Z 空间生成 (水循环蒸馏 + 核实机制), 逐维调制; 特征空间
      直接叠加质心平移 → 保证初始解 = 冠军解, 学习只补个性化残差
    关键对照 MLPc: 特征空间残差零初始化 (同样从质心出发, 无 DAME 结构) —
      分离"赢在初始化" vs "赢在 DAME 结构"

三臂:
  Cen    冻结质心平移 (冠军参考, 与 v8j 同折)
  MLPc   x → x + Δc + f(x) (f 零初始化, 特征空间残差)
  DAMEc  x → x + Δc + dec(Z + shift(Z)) (shift/dec 零初始化, Z 空间残差,
         水循环核实机制原样, 62 通道 token → 12 区证据)

协议与 v8j 完全一致 (12 训练 + 3 未见被试, 官方 DE, 逐被试 z, 60ep,
  循环一致 + 选择性约束, 代理分类器冻结; 标签绝不进损失).

诚实口径:
  - 残差学习的目标 = 补全局方向的被试个性化部分; 残差范数可测 (零=纯质心).
  - 与 v8j 同切分同种子, 可与 v8j 四臂直接并表.
  - done 缓存只认名字不认口径: --quick 自动加 _quick 后缀.
"""
import argparse, json, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as M
import eeg_v8b_within_sanity as V8
import eeg_v8h_dame_upgrade as H8
import eeg_v8j_emotion_map as VJ

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8k-centroid-dame] Device: {M.DEVICE}")

SAD, HAPPY = 1, 3
BS = 256

# =========================================================================
# 1. 融合臂
# =========================================================================
class MLPCentroid(nn.Module):
    """x → x + Δc + f(x), f 零初始化 (特征空间残差)."""

    def __init__(self, d=310, h=256):
        super().__init__()
        self.fwd = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.rev = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        # 零初始化: 初始映射 = 纯质心平移
        for m in (self.fwd, self.rev):
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        self.register_buffer('dc', torch.zeros(d))
        self.space = "feature"

    def set_centroid(self, dc):
        self.dc = dc.clone().detach()

    def map(self, x):
        return x + self.dc + self.fwd(x)

    def unmap(self, x):
        return x - self.dc + self.rev(x)

class DAMECentroid(nn.Module):
    """x → x + Δc + dec(Z + shift(Z)), shift/dec 零初始化 (Z 空间残差,
    水循环核实机制原样)."""

    def __init__(self, d=310, D=256, K=64):
        super().__init__()
        self.D, self.K = D, K
        self.tok_proj = nn.Sequential(nn.Linear(5, D), nn.LayerNorm(D), nn.GELU())
        self.pos = nn.Parameter(torch.randn(1, 62, D) * 0.02)
        self.water = H8.WaterCycleV2_Verify(D, K, max_iter=3, verify_iters=2)
        agg = torch.zeros(62, 12)
        for ri, name in enumerate(M.REGION_NAMES):
            for ch in M.REGIONS[name]:
                agg[M.CH_ORDER.index(ch), ri] = 1.0 / len(M.REGIONS[name])
        self.register_buffer('region_agg', agg)
        self.shift = nn.Sequential(nn.Linear(K, K), nn.ReLU(), nn.Linear(K, K))
        self.dec = nn.Sequential(nn.Linear(K, 256), nn.ReLU(),
                                 nn.Linear(256, d))
        for m in (self.shift, self.dec):
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.zeros_(layer.weight)
                    nn.init.zeros_(layer.bias)
        self.register_buffer('dc', torch.zeros(d))
        self.space = "Z"

    def set_centroid(self, dc):
        self.dc = dc.clone().detach()

    def encode(self, x):
        B = x.size(0)
        H = self.tok_proj(x.view(B, 62, 5)) + self.pos
        H_regions = torch.einsum('bcd,cr->brd', H, self.region_agg)
        Z, A, kl, kl_w, conv, Z_init, reflux_mag = self.water(H, H_regions)
        return Z, kl

    def map(self, x):
        Z, _ = self.encode(x)
        return x + self.dc + self.dec(Z + self.shift(Z))

    def unmap(self, x):
        Z, _ = self.encode(x)
        return x - self.dc + self.dec(Z - self.shift(Z))

    def z_direction(self, x):
        with torch.no_grad():
            Z, _ = self.encode(x)
            return Z, Z + self.shift(Z)

# =========================================================================
# 2. 评测 (与 v8j 同口径; 增报残差范数)
# =========================================================================
def evaluate_centroid_arm(arm, model, proxy, Xte_sad, Xte_all, yte,
                          Xtr_sad, Xtr_hap, dc):
    rep = {}
    with torch.no_grad():
        p_sad_orig = proxy(Xte_sad).softmax(-1)[:, 0].mean().item()
        if arm == "Cen":
            x_map = Xte_sad + dc
        else:
            x_map = model.map(Xte_sad)
        p_hap_map = proxy(x_map).softmax(-1)[:, 1].mean().item()
        rep["sad_orig_rate"] = float(p_sad_orig)
        rep["map_happy_rate"] = float(p_hap_map)
        rep["delta"] = float(p_hap_map - (1 - p_sad_orig))
        if arm != "Cen":
            rec = model.unmap(x_map)
            rep["cycle_mse"] = float(F.mse_loss(rec, Xte_sad).item())
            # 残差范数 (学习到的个性化部分)
            resid = (model.map(Xtr_sad) - Xtr_sad - dc).norm(dim=-1).mean()
            rep["resid_norm"] = float(resid.item())
            # 导航方向 = 质心 + 残差均值; 一致性 (残差部分)
            dvec = (model.map(Xtr_sad) - Xtr_sad).mean(0)
            rep["nav_norm"] = float(dvec.norm().item())
            n = Xtr_sad.size(0)
            cs = []
            rng = np.random.RandomState(42)
            for _ in range(3):
                perm = rng.permutation(n)
                h1, h2 = perm[:n // 2], perm[n // 2:]
                d1 = (model.map(Xtr_sad[h1]) - Xtr_sad[h1]).mean(0)
                d2 = (model.map(Xtr_sad[h2]) - Xtr_sad[h2]).mean(0)
                cs.append(float(F.cosine_similarity(
                    d1.unsqueeze(0), d2.unsqueeze(0)).item()))
            rep["nav_consistency_mean"] = float(np.mean(cs))
        else:
            rep["resid_norm"] = 0.0
            rep["nav_norm"] = float(dc.norm().item())
            rep["nav_consistency_mean"] = 1.0
    # 定位 (统一: 总方向逐通道 → 脑区/频带)
    with torch.no_grad():
        if arm == "Cen":
            dvec = dc
        else:
            dvec = (model.map(Xtr_sad) - Xtr_sad).mean(0)
    dmat = dvec.abs().view(62, 5)
    band_imp = dmat.sum(0).tolist()
    reg_imp = []
    for name in M.REGION_NAMES:
        idx = [M.CH_ORDER.index(c) for c in M.REGIONS[name]]
        reg_imp.append(float(dmat[idx].sum().item()))
    rep["region_importance"] = dict(zip(M.REGION_NAMES, reg_imp))
    rep["band_importance"] = {
        b: float(v) for b, v in zip(list(M.BANDS.keys()), band_imp)}
    return rep

# =========================================================================
# 3. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 4+1 subjects, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--tag", type=str, default="v8k_centroid_dame")
    ap.add_argument("--models", type=str, default="Cen,MLPc,DAMEc")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs = 5, 10
        args.tag += "_quick"
        print("[QUICK MODE] 4+1 subjects, 10ep (smoke)")

    arms = args.models.split(",")
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    X, y, subj, sess, trial = V8.load_official_de_trial(args.subjects)
    for s in np.unique(subj):
        m = subj == s
        mu = X[m].mean(0, keepdims=True)
        sd = X[m].std(0, keepdims=True) + 1e-8
        X[m] = (X[m] - mu) / sd
    n_train = max(3, int(subj.max()) - 2)
    tr = subj < n_train
    te = ~tr
    print(f"[v8k] 训练被试 1–{n_train} ({int(tr.sum())} 窗) | "
          f"测试被试 {n_train + 1}–{int(subj.max()) + 1} ({int(te.sum())} 窗)")
    Xtr_np, ytr_np = X[tr], y[tr]
    Xte_np, yte_np = X[te], y[te]

    proxy = VJ.train_proxy(Xtr_np, ytr_np, seed=42)
    proxy.eval()
    with torch.no_grad():
        acc_proxy = (proxy(torch.from_numpy(
            Xte_np[((yte_np == SAD) | (yte_np == HAPPY))]).float().to(M.DEVICE)
            ).argmax(1).cpu() ==
            (yte_np[((yte_np == SAD) | (yte_np == HAPPY))] == HAPPY).astype(int)
            ).float().mean()
    print(f"[proxy] 未见被试二分类 acc = {acc_proxy.item() * 100:.2f}%")

    Xte_sad = torch.from_numpy(Xte_np[yte_np == SAD]).float().to(M.DEVICE)
    Xte_all = torch.from_numpy(Xte_np).float().to(M.DEVICE)
    Xtr_sad = torch.from_numpy(Xtr_np[ytr_np == SAD]).float().to(M.DEVICE)
    Xtr_hap = torch.from_numpy(Xtr_np[ytr_np == HAPPY]).float().to(M.DEVICE)
    dc = (Xtr_hap.mean(0) - Xtr_sad.mean(0)).detach()      # 质心方向 (冻结)

    for arm in arms:
        key = f"{arm}_seed42"
        if key in done:
            print(f"  [skip] {key} (done)")
            continue
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        if arm == "Cen":
            model = None
        elif arm == "MLPc":
            model = MLPCentroid().to(M.DEVICE)
            model.set_centroid(dc)
        elif arm == "DAMEc":
            model = DAMECentroid().to(M.DEVICE)
            model.set_centroid(dc)
        else:
            raise SystemExit(f"未知臂 {arm}")
        if model is not None:
            VJ.train_map_arm(model, Xtr_sad, Xtr_hap, proxy, arm,
                             args.epochs, 42, verbose=True)
        rep = evaluate_centroid_arm(arm, model, proxy, Xte_sad, Xte_all,
                                    yte_np, Xtr_sad, Xtr_hap, dc)
        rep["proxy_test_acc"] = float(acc_proxy.item())
        done[key] = rep
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)
        print(f"  [{arm}] 翻译率 {rep['map_happy_rate'] * 100:.1f}% | "
              f"净效应 {rep['delta'] * 100:+.1f} 点 | "
              f"残差范数 {rep['resid_norm']:.3f} | "
              f"循环 {rep.get('cycle_mse', float('nan')):.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    print(f"\n{'=' * 70}\nV8K CENTROID-DAME SUMMARY — {args.tag}\n{'=' * 70}")
    print(f"悲伤→快乐 翻译 (质心先验 + 学习残差; 代理基线 {acc_proxy.item() * 100:.1f}%):")
    for arm in arms:
        r = done.get(f"{arm}_seed42")
        if not r:
            continue
        print(f"  {arm:<6} 翻译率 {r['map_happy_rate'] * 100:5.1f}% | "
              f"净效应 {r['delta'] * 100:+5.1f} 点 | "
              f"残差范数 {r['resid_norm']:.3f} | "
              f"循环 {r.get('cycle_mse', 0):.4f} | "
              f"一致性 {r.get('nav_consistency_mean', 0):.3f}")
    print(f"\n[输出] 定位/频带/脑区报告见 {out_path}")

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "悲伤→快乐 翻译, 质心先验(冻结) + 学习残差(零初始化), "
                    "12 训练 + 3 未见被试, 官方 DE + 逐被试 z, 60ep, "
                    "循环一致 + 选择性约束 (与 v8j 同口径同切分).",
        "subjects": args.subjects, "epochs": args.epochs,
        "models": done,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8k_centroid_dame_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8k log] {it_path}")

if __name__ == "__main__":
    main()
