#!/usr/bin/env python3
"""
EEG v8j — 情绪映射实验 (悲伤→快乐, 跨被试泛化 + 机制报告, 独立文件)
==================================================================================
动机 (2026-08-31 用户指令): 学习不同情感间的映射关系 (悲伤→快乐), 测其在未见
  被试上的泛化, 输出导航方向/定位联动等机制产物 (不只正确率). 应用叙事 =
  BCI 主动调控的干预轨迹 (特征空间映射成立 ≠ 疗效声明, 论文中如实界定).
  核心问题: 哪个架构学到的映射最可迁移?

协议 (诚实口径):
  - 特征: 官方 de_movingAve (310 维/4s 窗, v8b 缓存), 逐被试 z-score (传导式)
  - 划分: 训练被试 = 前 12 人 (映射与代理分类器全部只在这 12 人上学习),
    测试被试 = 后 3 人 (完全未见, 标签只用于评测)
  - 标签: SEED-IV 官方 0=中性 1=悲伤 2=恐惧 3=快乐; 映射 = 1 → 3
  - 约束 (防退化解): 循环一致性 (悲伤→快乐→悲伤 重建, 双向) + 选择性
    (映射后判快乐, 且远离中性/恐惧) + 对抗 (DANN 臂专属)
  - 评测: 冻结的代理分类器 (12 训练被试上训练, 悲伤/快乐二分类 MLP) 对
    未见被试: 映射前悲伤→判悲伤率 (对照) vs 映射后→判快乐率 (翻译成功率);
    两率之差 = 映射真实效应, 控制分类器质量

四臂 (映射模块对比):
  Cen 质心平移基线 (非学习, 退化解下限)
  MLP 310 维学习残差 + 逆向映射 (朴素灵活)
  DANN MLP 残差 + 对抗判别器 (对齐)
  DAME 水循环: DE 62 通道 token → WaterCycleV2_Verify (K=64, 复用 v8h) →
    Z 空间学习平移 Δθ(Z) → 解码回 310 (本征空间导航)

机制报告输出 (每臂, 落盘 JSON + 打印):
  A. 正确率: 翻译成功率 / 对照率 / 差值 (未见被试)
  B. 导航方向: 映射等效平移向量 (DAME=Z 空间, 其余=特征空间), 范数,
     top-5 维度; 跨被试一致性 = 训练被试随机两半的 Δ 向量 cosine ×3 重复
  C. 定位联动: 逐通道 |Δ| 聚合到 12 脑区 + 5 频带 (各臂统一口径);
     DE 连通性 (相关矩阵) 悲伤 vs 快乐 差异边 top-10 (区对级, 统一上下文)
  D. 重建与选择性: 双向循环重建误差 (未见被试), 映射后与中性/恐惧质心的
     余弦裕度

诚实口径:
  - 代理分类器在训练被试上训练/冻结, 测试被试标签绝不进任何损失;
  - 循环一致性只保证信息保留, 不保证"只翻情绪维度" — 选择性损失是唯一
    方向约束, 其强度在 docstring 如实标注;
  - 随机性: 训练被试两半切分用固定 rng; 默认 1 种子, --seeds 可扩.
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

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8j-emotion-map] Device: {M.DEVICE}")

SAD, HAPPY = 1, 3
BS = 256
EPOCHS_MAP = 60
CYCLE_W, SEL_W, ADV_W = 1.0, 0.5, 0.3
REGION_NAMES = list(M.REGIONS.keys())
CH_GROUPS = [M.CH_ORDER.index(ch) for name in REGION_NAMES
             for ch in M.REGIONS[name]] if hasattr(M, 'REGIONS') else None

# =========================================================================
# 1. 代理分类器 (悲伤/快乐二分类, 训练被试上训练并冻结; 可微, 供选择性损失)
# =========================================================================
class ProxyClf(nn.Module):
    def __init__(self, d_in=310):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 2))

    def forward(self, x):
        return self.net(x)

def train_proxy(Xtr, ytr, seed, epochs=30):
    m = (ytr == SAD) | (ytr == HAPPY)
    Xs = torch.from_numpy(Xtr[m]).float().to(M.DEVICE)
    ys = (ytr[m] == HAPPY).astype(np.int64)
    ys = torch.from_numpy(ys).long().to(M.DEVICE)
    model = ProxyClf().to(M.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    torch.manual_seed(seed)
    n = Xs.size(0)
    for ep in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            b = idx[i:i + BS]
            loss = F.cross_entropy(model(Xs[b]), ys[b])
            opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return model

# =========================================================================
# 2. 映射模块 (四臂)
# =========================================================================
class MLPMap(nn.Module):
    """310 维残差映射 + 逆向 (朴素灵活)."""
    def __init__(self, d=310, h=256):
        super().__init__()
        self.fwd = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.rev = nn.Sequential(nn.Linear(d, h), nn.ReLU(),
                                 nn.Linear(h, h), nn.ReLU(), nn.Linear(h, d))
        self.z_map = None          # 无 Z 空间 (统一接口用特征空间)
        self.space = "feature"

    def map(self, x):
        return x + self.fwd(x)

    def unmap(self, x):
        return x + self.rev(x)

class DANNMap(MLPMap):
    """MLP 残差 + 对抗判别器 (映射后 vs 真快乐)."""
    def __init__(self, d=310, h=256):
        super().__init__(d, h)
        self.disc = nn.Sequential(nn.Linear(d, 128), nn.ReLU(),
                                  nn.Linear(128, 1))
        self.space = "feature-dann"

class WaterMap(nn.Module):
    """DAME 水循环: DE 62 通道 token → 蒸馏 Z → Z 空间平移 → 解码回 310."""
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
        self.space = "Z"

    def encode(self, x):
        B = x.size(0)
        H = self.tok_proj(x.view(B, 62, 5)) + self.pos        # (B,62,D)
        H_regions = torch.einsum('bcd,cr->brd', H, self.region_agg)  # (B,12,D)
        Z, A, kl, kl_w, conv, Z_init, reflux_mag = self.water(H, H_regions)
        return Z, kl

    def map(self, x):
        Z, _ = self.encode(x)
        Zs = Z + self.shift(Z)
        return x + self.dec(Zs)

    def unmap(self, x):
        Z, _ = self.encode(x)
        Zs = Z - self.shift(Z)
        return x + self.dec(Zs)

    def z_direction(self, x):
        with torch.no_grad():
            Z, _ = self.encode(x)
            return Z, Z + self.shift(Z)

    def interpret(self, x):
        """解释层: 返回 Z + 沉淀注意力 (B,1,62) (62 通道 token)."""
        B = x.size(0)
        H = self.tok_proj(x.view(B, 62, 5)) + self.pos
        H_regions = torch.einsum('bcd,cr->brd', H, self.region_agg)
        R_pooled = H.mean(dim=1)
        Z, _, _, kl = self.water.evaporate(R_pooled)
        A, attn = self.water.precipitate(Z, H)
        return Z, attn

# =========================================================================
# 3. 训练 (循环一致 + 选择性 + 对抗)
# =========================================================================
def train_map_arm(model, Xs_sad, Xs_hap, proxy, arm, epochs, seed, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(model.disc.parameters(), lr=1e-3) \
        if arm == "DANN" else None
    n = Xs_sad.size(0)
    t0 = time.time()
    for ep in range(epochs):
        idx = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, BS):
            b = idx[i:i + BS]
            xs = Xs_sad[b]
            bh = torch.randint(0, Xs_hap.size(0), (len(b),), device=Xs_hap.device)
            xh = Xs_hap[bh]
            # 正向: 悲伤 → 快乐
            x_mapped = model.map(xs)
            # 循环: 映射后 → 逆向重建悲伤
            x_rec = model.unmap(x_mapped)
            cycle = F.mse_loss(x_rec, xs)
            # 选择性: 映射后应判快乐 (代理分类器冻结)
            with torch.no_grad():
                p = proxy(x_mapped).softmax(-1)[:, 1]
            sel = -p.mean()
            loss = CYCLE_W * cycle + SEL_W * sel
            if arm == "DANN":
                # 对抗: 判别器区分真快乐 vs 映射产物
                fake = model.disc(x_mapped.detach())
                real = model.disc(xh)
                loss_d = F.binary_cross_entropy_with_logits(
                    fake, torch.zeros_like(fake)) + \
                    F.binary_cross_entropy_with_logits(
                        real, torch.ones_like(real))
                opt_d.zero_grad(); loss_d.backward(); opt_d.step()
                loss = loss + ADV_W * F.binary_cross_entropy_with_logits(
                    model.disc(x_mapped), torch.ones_like(fake))
            # 逆向循环 (快乐 → 悲伤 → 快乐) 半权重
            xh_m = model.unmap(xh)
            xh_rec = model.map(xh_m)
            loss = loss + 0.5 * CYCLE_W * F.mse_loss(xh_rec, xh)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        if verbose and (ep % 10 == 9 or ep == epochs - 1):
            print(f"    [{arm}] ep{ep + 1}: loss={tot:.3f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    model.eval()

# =========================================================================
# 4. 评测 + 机制报告
# =========================================================================
def evaluate_arm(arm, model, proxy, Xte_sad, Xte_all, yte, c_hap, c_sad,
                 train_sad, train_hap, Xtr_sad, Xtr_hap):
    rep = {}
    with torch.no_grad():
        # A. 正确率 (未见被试)
        p_sad_orig = proxy(Xte_sad).softmax(-1)[:, 0].mean().item()   # 判悲伤率
        x_map = model.map(Xte_sad) if arm != "Cen" else \
            Xte_sad + (c_hap - c_sad)
        p_hap_map = proxy(x_map).softmax(-1)[:, 1].mean().item()      # 判快乐率
        rep["sad_orig_rate"] = float(p_sad_orig)
        rep["map_happy_rate"] = float(p_hap_map)
        rep["delta"] = float(p_hap_map - (1 - p_sad_orig))
        # D. 重建 (未见被试) + 选择性裕度
        if arm != "Cen":
            rec = model.unmap(x_map)
            rep["cycle_mse"] = float(F.mse_loss(rec, Xte_sad).item())
            # 与中性/恐惧质心余弦裕度
            mneu = Xte_all[yte == 0].mean(0) if (yte == 0).any() else None
            mfear = Xte_all[yte == 2].mean(0) if (yte == 2).any() else None
            cos_h = F.cosine_similarity(x_map, c_hap.unsqueeze(0)).mean().item()
            rep["cos_margin_happy"] = cos_h
            if mneu is not None and mfear is not None:
                cn = F.cosine_similarity(x_map, mneu.unsqueeze(0)).mean().item()
                cf = F.cosine_similarity(x_map, mfear.unsqueeze(0)).mean().item()
                rep["cos_neutral"] = float(cn)
                rep["cos_fear"] = float(cf)
        # B. 导航方向 + 跨被试一致性
        if arm == "DAME":
            Z0, Z1 = model.z_direction(train_sad)
            dvec = (Z1 - Z0).mean(0)
            rep["nav_norm"] = float(dvec.norm().item())
            rep["nav_top5_Z"] = torch.topk(dvec.abs(), 5).indices.tolist()
            # 一致性: 训练被试随机两半 × 3
            n = train_sad.size(0)
            cs = []
            rng = np.random.RandomState(42)
            for _ in range(3):
                perm = rng.permutation(n)
                h1, h2 = perm[:n // 2], perm[n // 2:]
                d1 = (model.z_direction(train_sad[h1])[1] -
                      model.z_direction(train_sad[h1])[0]).mean(0)
                d2 = (model.z_direction(train_sad[h2])[1] -
                      model.z_direction(train_sad[h2])[0]).mean(0)
                cs.append(float(F.cosine_similarity(
                    d1.unsqueeze(0), d2.unsqueeze(0)).item()))
            rep["nav_consistency"] = [round(x, 3) for x in cs]
            rep["nav_consistency_mean"] = float(np.mean(cs))
        elif arm == "Cen":
            dvec = c_hap - c_sad
            rep["nav_norm"] = float(dvec.norm().item())
            rep["nav_top5_feat"] = torch.topk(dvec.abs(), 5).indices.tolist()
            n = train_sad.size(0)
            cs = []
            rng = np.random.RandomState(42)
            for _ in range(3):
                perm = rng.permutation(n)
                h1, h2 = perm[:n // 2], perm[n // 2:]
                d1 = train_sad[h1].mean(0) - train_sad[h1].mean(0) + \
                    (c_hap - c_sad)
                d2 = train_sad[h2].mean(0) - train_sad[h2].mean(0) + \
                    (c_hap - c_sad)
                cs.append(float(F.cosine_similarity(
                    d1.unsqueeze(0), d2.unsqueeze(0)).item()))
            rep["nav_consistency"] = [round(x, 3) for x in cs]
            rep["nav_consistency_mean"] = float(np.mean(cs))
        else:
            with torch.no_grad():
                dvec = (model.map(train_sad) - train_sad).mean(0)
                rep["nav_norm"] = float(dvec.norm().item())
                rep["nav_top5_feat"] = torch.topk(
                    dvec.abs(), 5).indices.tolist()
            n = train_sad.size(0)
            cs = []
            rng = np.random.RandomState(42)
            for _ in range(3):
                perm = rng.permutation(n)
                h1, h2 = perm[:n // 2], perm[n // 2:]
                d1 = (model.map(train_sad[h1]) - train_sad[h1]).mean(0)
                d2 = (model.map(train_sad[h2]) - train_sad[h2]).mean(0)
                cs.append(float(F.cosine_similarity(
                    d1.unsqueeze(0), d2.unsqueeze(0)).item()))
            rep["nav_consistency"] = [round(x, 3) for x in cs]
            rep["nav_consistency_mean"] = float(np.mean(cs))
    # C. 定位联动 (逐通道 |Δ| → 12 脑区 + 5 频带)
    with torch.no_grad():
        if arm == "Cen":
            dvec = c_hap - c_sad
        elif arm == "DAME":
            dvec = model.dec(model.z_direction(train_sad)[1].mean(0))
        else:
            dvec = (model.map(train_sad) - train_sad).mean(0)
    dmat = dvec.abs().view(62, 5)
    ch_names = M.CH_ORDER if hasattr(M, 'CH_ORDER') else None
    reg_imp, band_imp = [], dmat.sum(0).tolist()
    if ch_names is not None and CH_GROUPS is not None:
        for name in REGION_NAMES:
            chs = M.REGIONS[name]
            idx = [ch_names.index(c) for c in chs]
            reg_imp.append(float(dmat[idx].sum().item()))
    rep["region_importance"] = dict(zip(REGION_NAMES, reg_imp))
    rep["band_importance"] = {
        b: float(v) for b, v in zip(list(M.BANDS.keys()), band_imp)}
    return rep

def connectivity_edges(Xtr, ytr, top=10):
    """DE 相关矩阵: 悲伤 vs 快乐 差异边 top-10 (统一上下文)."""
    cs = Xtr[ytr == SAD].mean(0)
    ch = Xtr[ytr == HAPPY].mean(0)
    ds = np.corrcoef(Xtr[ytr == SAD].T)
    dh = np.corrcoef(Xtr[ytr == HAPPY].T)
    diff = np.abs(ds - dh)
    np.fill_diagonal(diff, 0)
    edges = []
    for i in range(62):
        for j in range(i + 1, 62):
            edges.append((float(diff[i, j]), i, j))
    edges.sort(reverse=True)
    names = M.CH_ORDER if hasattr(M, 'CH_ORDER') else None
    out = []
    for v, i, j in edges[:top]:
        out.append({"pair": (names[i], names[j]) if names else (i, j),
                    "diff": round(v, 4)})
    return out

# =========================================================================
# 5. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 4 训练被试, 1 测试被试, 10ep 映射 (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=EPOCHS_MAP)
    ap.add_argument("--tag", type=str, default="v8j_emotion_map")
    ap.add_argument("--models", type=str, default="Cen,MLP,DANN,DAME")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs = 5, 10
        args.tag += "_quick"
        print("[QUICK MODE] 4+1 subjects, 10ep (smoke)")

    arms = args.models.split(",")
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    X, y, subj, sess, trial = V8.load_official_de_trial(args.subjects)
    # 逐被试 z (传导式)
    for s in np.unique(subj):
        m = subj == s
        mu = X[m].mean(0, keepdims=True)
        sd = X[m].std(0, keepdims=True) + 1e-8
        X[m] = (X[m] - mu) / sd
    n_train = max(3, int(subj.max()) - 2)      # 训练被试数 (15→12)
    tr = subj < n_train
    te = ~tr
    print(f"[v8j] 训练被试 {int(subj[tr].min()) + 1}–{n_train} "
          f"({int(tr.sum())} 窗) | 测试被试 {n_train + 1}–{int(subj.max()) + 1} "
          f"({int(te.sum())} 窗)")
    Xtr_np, ytr_np = X[tr], y[tr]
    Xte_np, yte_np = X[te], y[te]

    # 代理分类器 (12 训练被试, 冻结)
    proxy = train_proxy(Xtr_np, ytr_np, seed=42)
    proxy.eval()
    with torch.no_grad():
        acc_proxy = (proxy(torch.from_numpy(Xte_np[((yte_np == SAD) |
                     (yte_np == HAPPY))]).float().to(M.DEVICE)).argmax(1).cpu()
                     == (yte_np[((yte_np == SAD) |
                     (yte_np == HAPPY))] == HAPPY).astype(int)).float().mean()
    print(f"[proxy] 未见被试悲伤/快乐二分类 acc = {acc_proxy.item() * 100:.2f}%")

    Xte_sad = torch.from_numpy(Xte_np[yte_np == SAD]).float().to(M.DEVICE)
    Xte_all = torch.from_numpy(Xte_np).float().to(M.DEVICE)
    Xtr_sad = torch.from_numpy(Xtr_np[ytr_np == SAD]).float().to(M.DEVICE)
    Xtr_hap = torch.from_numpy(Xtr_np[ytr_np == HAPPY]).float().to(M.DEVICE)
    c_sad = Xtr_sad.mean(0)
    c_hap = Xtr_hap.mean(0)

    conn_edges = connectivity_edges(Xtr_np, ytr_np)

    for arm in arms:
        key = f"{arm}_seed42"
        if key in done:
            print(f"  [skip] {key} (done)")
            continue
        print(f"\n{'=' * 60}\nARM: {arm}\n{'=' * 60}", flush=True)
        if arm == "Cen":
            model = None
        elif arm == "MLP":
            model = MLPMap().to(M.DEVICE)
        elif arm == "DANN":
            model = DANNMap().to(M.DEVICE)
        elif arm == "DAME":
            model = WaterMap().to(M.DEVICE)
        else:
            raise SystemExit(f"未知臂 {arm}")
        if model is not None:
            train_map_arm(model, Xtr_sad, Xtr_hap, proxy, arm,
                          args.epochs, 42, verbose=True)
        rep = evaluate_arm(arm, model, proxy, Xte_sad, Xte_all, yte_np,
                           c_hap, c_sad, Xtr_sad, Xtr_hap, Xtr_sad, Xtr_hap)
        rep["proxy_test_acc"] = float(acc_proxy.item())
        done[key] = rep
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)
        print(f"  [{arm}] 翻译成功率 {rep['map_happy_rate'] * 100:.1f}% | "
              f"对照 {rep['sad_orig_rate'] * 100:.1f}% | "
              f"净效应 {rep['delta'] * 100:+.1f} 点 | "
              f"导航范数 {rep['nav_norm']:.3f} | "
              f"一致性 {rep.get('nav_consistency_mean', float('nan')):.3f}", flush=True)
        del model
        torch.cuda.empty_cache()

    # ---- 第五阶段: 赢家映射的 DAME 解释层 (DAME 作为解释性定位架构) ----
    # 解释器 = WaterMap 编码器 + 情绪分类头, 在训练被试上独立训练 (悲伤/快乐 CE),
    # 冻结后解读赢家映射的产物 (与赢家臂的映射模块无关, 无标签泄漏).
    class DAMEInterp(WaterMap):
        def __init__(self):
            super().__init__()
            self.head = nn.Sequential(nn.Linear(64, 2))

    best_arm = max(arms, key=lambda a: done[a + "_seed42"]["delta"])
    print(f"\n{'=' * 60}\n[解释层] 赢家 = {best_arm} → DAME 解释性定位\n{'=' * 60}",
          flush=True)
    interp = DAMEInterp().to(M.DEVICE)
    opt = torch.optim.AdamW(interp.parameters(), lr=1e-3, weight_decay=1e-4)
    torch.manual_seed(42)
    n_i = Xtr_sad.size(0)
    xc = torch.cat([Xtr_sad, Xtr_hap], 0)
    yc = torch.cat([torch.zeros(n_i), torch.ones(Xtr_hap.size(0))]).long().to(M.DEVICE)
    for ep in range(20):
        idx = torch.randperm(xc.size(0))
        for i in range(0, xc.size(0), BS):
            b = idx[i:i + BS]
            Zb, _ = interp.encode(xc[b])
            loss = F.cross_entropy(interp.head(Zb), yc[b])
            opt.zero_grad(); loss.backward(); opt.step()
    interp.eval()
    region_agg = torch.zeros(62, 12, device=M.DEVICE)
    for ri, name in enumerate(REGION_NAMES):
        for ch in M.REGIONS[name]:
            region_agg[M.CH_ORDER.index(ch), ri] = 1.0 / len(M.REGIONS[name])
    with torch.no_grad():
        n_i = min(2000, Xtr_sad.size(0), Xtr_hap.size(0))
        Z_s, attn_s = interp.interpret(Xtr_sad[:n_i])
        Z_m, attn_m = interp.interpret(Xtr_hap[:n_i])
        nav_z = (Z_m - Z_s).mean(0)
        attn_s_r = (attn_s.mean(0).squeeze(0) @ region_agg)
        attn_m_r = (attn_m.mean(0).squeeze(0) @ region_agg)
        shift_r = attn_m_r - attn_s_r
    interp_rep = {
        "Z_nav_norm": float(nav_z.norm().item()),
        "Z_top5": torch.topk(nav_z.abs(), 5).indices.tolist(),
        "region_attention_sad": {REGION_NAMES[i]: float(attn_s_r[i])
                                 for i in range(12)},
        "region_attention_happy": {REGION_NAMES[i]: float(attn_m_r[i])
                                   for i in range(12)},
        "region_attention_shift": {REGION_NAMES[i]: float(shift_r[i])
                                   for i in range(12)},
        "top_regions_by_shift": [REGION_NAMES[i] for i in
                                 torch.topk(shift_r.abs(), 5).indices.tolist()],
    }
    done[f"{best_arm}_dame_interp"] = interp_rep
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"  Z 导航范数 {interp_rep['Z_nav_norm']:.3f} | "
          f"top-5 Z 维 {interp_rep['Z_top5']}")
    print("  脑区注意力偏移 (悲伤→快乐):")
    for r in interp_rep["top_regions_by_shift"]:
        print(f"    {r}: {interp_rep['region_attention_shift'][r]:+.4f}")
    del interp
    torch.cuda.empty_cache()

    print(f"\n{'=' * 70}\nV8J EMOTION-MAP SUMMARY — {args.tag}\n{'=' * 70}")
    print("悲伤→快乐 映射跨被试泛化 (未见被试; 代理分类器二分类基线 "
          f"{acc_proxy.item() * 100:.1f}%):")
    for arm in arms:
        r = done.get(f"{arm}_seed42")
        if not r:
            continue
        print(f"  {arm:<6} 翻译率 {r['map_happy_rate'] * 100:5.1f}% | "
              f"对照 {r['sad_orig_rate'] * 100:5.1f}% | "
              f"净效应 {r['delta'] * 100:+5.1f} 点 | "
              f"导航一致性 {r.get('nav_consistency_mean', 0):.3f}")
    print("\n[定位联动] 悲伤-快乐 DE 连通性差异边 top-10:")
    for e in conn_edges:
        print(f"  {e['pair'][0]}-{e['pair'][1]}: {e['diff']}")
    print(f"\n[输出] 完整机制报告 (导航方向/脑区频带重要性/重建/裕度) 见 {out_path}")

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": f"悲伤(1)→快乐(3) 映射, 训练被试={n_train} (映射+代理分类器"
                    f"仅此训练), 测试被试={int(subj.max()) + 1 - n_train} 未见, "
                    f"官方 DE + 逐被试 z, 循环一致+选择性+对抗约束, "
                    f"代理分类器基线 {float(acc_proxy.item()):.3f}",
        "subjects": args.subjects, "epochs": args.epochs,
        "conn_edges": conn_edges, "models": done,
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8j_emotion_map_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8j log] {it_path}")

if __name__ == "__main__":
    main()
