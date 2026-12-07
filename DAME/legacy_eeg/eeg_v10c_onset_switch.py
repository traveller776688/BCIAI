#!/usr/bin/env python3
"""
EEG v10c — 情绪切换检测延迟曲线 (新试次开头 K 秒 → 预测新情绪, 独立文件)
==================================================================================
动机 (2026-09-01): v10b 定案 — 旧试次尾部 → 下一情绪只有 ~29-31 (T/LOSO),
  天花板 = 下一情绪由排片表决定, 尾部无预期信号 (只有情绪延续). 用户原始直觉:
  "发现很短时间里出现一个动力耦合特征后去预测马上会变成哪种情绪" — 该瞬态特征
  更可能在新试次开头: 大脑一进入新片段, 耦合动力学立刻切换. v10c 把取样窗口
  从"旧试次尾部"换成"新试次头部 K 秒", 预测目标不变 (y_next):
    K = 0.5/1/2/4s → 检测延迟曲线: 切换发生后多快能认出新情绪?
  与 v10b 同标签同折切分 (同种子同 splitter 同数据序) → 跨文件配对 Δ 合法,
  直接回答"转换信息住在旧试次尾部还是新试次头部" (本系列科学核心问题).

基线扩增 (2026-09-01 用户指令 "对比一下其他的基线"):
  static-plv-svc / dyn-plv-svc  sklearn RBF-SVC (标准化后) — 经典强分类器,
      对应用户设想 "耦合动力学后接一个擅长预测标签的小架构" (MLP/GRU 的
      外部对照, 同特征同折同种子).
  raw-cnn                      原始 EEG (62×T_k) 小卷积网 — 完全不用 PLV 的
      强参照: 直接回答 "开头 K 秒的切换信息是否需要耦合表征才能拿到".

自监督 (v10b 同机制): 从新试次开头 K 秒 → 预测完整头部 (前 4s) 静态耦合本征,
  目标 z 标准化, λ_ss=1.0 — 早期动力学 → 完整状态, 试次内连续性可学性
  (v10b 的跨试次版本 engagement 0.89, 本文件预期更低).

两坑规避 (与 v10b 同):
  坑1 试次泄漏: T 协议 StratifiedGroupKFold(5) 按"新试次全局 id"整组切分 —
      同一新试次的窗口绝不跨折 (K 值之间共享同一试次, 切分按试次 id 一次定死,
      不按窗口重切). 特征仅来自新试次开头, 不含旧试次信息.
  坑2 平凡基线: 边际率 (训练集下一标签众数) + 保持率 (猜"和现在一样" ≈20.3).
      模型不吃旧试次情绪输入. 标签纪律: 标签只进最终分类 CE.
  SVC/raw-cnn 同样共享折切分 (配对 Δ 前提).

协议 (与 v10b 完全同构): T = 试次级 GroupKFold(5) × 3 种子; LOSO = 15 折
  (1 种子). 与主表 (LOSO 情绪分类 34.37) 不同任务, 不可并表.

臂 (每 K 值一套; K=0.5s 时 T_c=1, 动态=静态退化声明于此):
  marginal / persist / static-plv-mlp / static-plv-svc / dyn-plv-lstm /
  dyn-plv-svc / dyn-plv-ss / raw-cnn

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; 配对 t 检验
  p 作参考 (折×种子对不独立). 关键裁决:
    1. 各 K 下 dyn-plv-ss vs static-plv-mlp — 动力学表征在切换检测的增益
    2. raw-cnn vs dyn-plv-ss — 原始信号 vs 耦合表征的信息差
    3. v10c(onset, K=4) vs v10b(tail) 同臂同折配对 Δ — 转换信息住在哪
    4. 延迟指标: 最佳臂 acc(K) 达到其 K=4 平台值 90% 的最小 K = 识别延迟
    5. 全部训练臂必须打过 marginal 与 persist
"""
import argparse, json, os, sys, time, warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v10c-onset-switch] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)                 # 12 脑区
PI, PJ = M.make_pairs(R)                 # 66 区对
P = len(PI)
NB = M.N_BANDS                           # 5 频带
D_IN = NB * P                            # 330
BS = 128
N_CLS = 4
LAM_SS = 1.0
FS = M.FS_TARGET                         # 200 Hz
KSEC = [0.5, 1.0, 2.0, 4.0]              # 检测延迟扫描

ARMS = ["marginal", "persist", "static-plv-mlp", "static-plv-svc",
        "dyn-plv-lstm", "dyn-plv-svc", "dyn-plv-ss", "raw-cnn"]


# =========================================================================
# 1. 转换数据集 (与 v10b 同: 复用主文件 pair_idx; 组 = 新试次全局 id)
# =========================================================================
def build_transition_dataset(n_subjects):
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[b_idx, 0] * 100 + wid[b_idx, 1] * 24 + wid[b_idx, 2]).numpy()
    print(f"[v10c-data] {len(a_idx)} 转换对 | 保持率 "
          f"{(y[a_idx] == y[b_idx]).float().mean().item():.3f} | "
          f"下一标签分布 {Counter(y[b_idx].tolist())}", flush=True)
    return (X[a_idx], X[b_idx], y[b_idx].numpy(), y[a_idx].numpy(),
            gid, subj[b_idx].numpy())


# =========================================================================
# 2. 开头 K 秒动态 PLV 预计算 (缓存 key 带 n_subjects)
# =========================================================================
@torch.no_grad()
def precompute_onset_plv(Xb, n_subjects):
    """直接调 M.plv_coupling (T_c 随窗口长自适应) — RegionCouplingV2.forward
    把 T_COUP 写死 8, 截断窗口喂不进去."""
    cache = os.path.join(M.RESULTS_DIR, f"plv_onset_cache_v2_{n_subjects}.npz")  # v2 = hilbert_analytic 修复后口径
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[plv-onset] 缓存命中: {cache}")
        return {k: torch.from_numpy(d[f"k{int(k * 10):02d}"]) for k in KSEC}
    pi, pj = M.make_pairs(R)
    out = {}
    for k in KSEC:
        T_k = int(k * FS)                              # 100/200/400/800
        chunks = []
        t0 = time.time()
        for i in range(0, Xb.size(0), 64):
            x = Xb[i:i + 64, :, :T_k].to(M.DEVICE)     # (B,62,T_k)
            reg = torch.stack([x[:, g].mean(1) for g in M.REGION_GROUPS], dim=1)
            plv, _ = M.plv_coupling(reg, pi, pj)       # (B,F,P,T_c)
            chunks.append(plv.cpu())
        out[k] = torch.cat(chunks)
        print(f"[plv-onset] K={k}s → {out[k].shape} ({time.time() - t0:.0f}s)",
              flush=True)
    torch.cuda.empty_cache()
    np.savez_compressed(cache, **{f"k{int(k * 10):02d}": out[k].numpy()
                                  for k in KSEC})
    print(f"[plv-onset] 缓存写入: {cache}")
    return out


# =========================================================================
# 3. 模型
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))


class DynPLVNet(nn.Module):
    """动态 PLV 序列 (可变长) → GRU → 双头 (软分类 + 自监督完整头部耦合本征)."""

    def __init__(self, d_in=D_IN, h=96, use_ss=True):
        super().__init__()
        self.use_ss = use_ss
        self.proj = nn.Sequential(nn.Linear(d_in, h), nn.ReLU())
        self.gru = nn.GRU(h, h, batch_first=True)
        self.head = nn.Linear(h, N_CLS)
        if use_ss:
            self.plv_dec = nn.Sequential(nn.Linear(h, h), nn.ReLU(),
                                         nn.Linear(h, d_in))

    def forward(self, x):
        z = self.gru(self.proj(x))[0][:, -1]
        logits = self.head(z)
        if self.use_ss:
            return logits, self.plv_dec(z)
        return logits


class RawCNN(nn.Module):
    """原始 EEG (62, T) 小卷积网 — 不用 PLV 的强参照 (EEGNet 精简族)."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(62, 32, kernel_size=25, stride=5), nn.BatchNorm1d(32),
            nn.GELU(), nn.Conv1d(32, 64, kernel_size=9), nn.BatchNorm1d(64),
            nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Linear(64, N_CLS)

    def forward(self, x):
        return self.head(self.conv(x))


def train_torch(model, Xtr, ytr, tgt_z_tr, epochs, seed, use_ss=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    tgt_g = tgt_z_tr.to(M.DEVICE) if use_ss else None
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            if use_ss:
                logits, pred = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1) \
                    + LAM_SS * F.mse_loss(pred, tgt_g[bi])
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb, label_smoothing=0.1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict_torch(model, Xte, use_ss=False):
    model.eval()
    probs, ss_pred = [], []
    for i in range(0, Xte.size(0), 256):
        xb = Xte[i:i + 256].to(M.DEVICE)
        if use_ss:
            logits, pred = model(xb)
            ss_pred.append(pred.cpu())
        else:
            logits = model(xb)
        probs.append(torch.softmax(logits, -1).cpu())
    return torch.cat(probs), (torch.cat(ss_pred) if ss_pred else None)


def fit_svc_proba(Xtr, ytr, Xte):
    """PCA(128) + 标准化 + RBF-SVC (decision 软最大) — 经典强分类器对照.
    不用 predict_proba: libsvm 概率校准内部 5 折 CV, 240 次拟合会拖慢数倍;
    熵诊断用 softmax(decision) 近似 (argmax 不受影响)."""
    n_comp = min(128, Xtr.shape[1], Xtr.shape[0] - 1)
    pca = PCA(n_components=n_comp, random_state=0).fit(Xtr)
    sc = StandardScaler().fit(pca.transform(Xtr))
    clf = SVC(kernel="rbf", C=1.0, gamma="scale", probability=False)
    clf.fit(sc.transform(pca.transform(Xtr)), ytr)
    d = clf.decision_function(sc.transform(pca.transform(Xte)))
    if d.ndim == 1:                        # 二分类退化保护
        d = np.stack([-d, d], axis=1)
    return torch.from_numpy(
        np.exp(d - d.max(1, keepdims=True))
        / np.exp(d - d.max(1, keepdims=True)).sum(1, keepdims=True)).float()


# =========================================================================
# 4. 协议执行 (K 值内层循环)
# =========================================================================
def run_fold(arms, feats, Xb_raw, tgt_full, y_next, y_cur, tr, te, cfg,
             int_seed, epochs, done, save_fn, proto):
    """单折单种子: 全部 (K, 臂) 共享同一切分. feats: {K: (dyn, static)}."""
    res = {}
    tr_t, te_t = torch.from_numpy(tr), torch.from_numpy(te)
    marginal = Counter(y_next[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_next[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}
    ytr = torch.from_numpy(y_next[tr]).long()
    yte = y_next[te]

    for K in KSEC:
        Xdyn, Xstat = feats[K]
        T_k = int(K * FS)
        for arm in arms:
            if arm in ("marginal", "persist"):
                continue
            key = f"{arm}|K{K}|{proto}|{cfg}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                res[(K, arm)] = done[key]
                continue
            t0 = time.time()
            torch.manual_seed(int_seed); np.random.seed(int_seed)
            entry = {}
            if arm in ("static-plv-svc", "dyn-plv-svc"):
                Xf = Xstat if arm == "static-plv-svc" else \
                    Xdyn.reshape(Xdyn.size(0), -1)
                probs = fit_svc_proba(Xf[tr_t].numpy(), ytr.numpy(),
                                      Xf[te_t].numpy())
            elif arm == "raw-cnn":
                Xtr = Xb_raw[tr_t][:, :, :T_k].to(M.DEVICE)
                Xte = Xb_raw[te_t][:, :, :T_k].to(M.DEVICE)
                model = RawCNN().to(M.DEVICE)
                model = train_torch(model, Xtr, ytr, None, epochs, int_seed)
                probs, _ = predict_torch(model, Xte)
                del model
                torch.cuda.empty_cache()
            else:
                Xtr, Xte = (Xstat[tr_t], Xstat[te_t]) if arm == "static-plv-mlp" \
                    else (Xdyn[tr_t], Xdyn[te_t])
                use_ss = (arm == "dyn-plv-ss")
                model = (_mlp(D_IN).to(M.DEVICE) if arm == "static-plv-mlp"
                         else DynPLVNet(use_ss=use_ss).to(M.DEVICE))
                tgt_raw = tgt_full[tr_t]
                mu, sd = tgt_raw.mean(0, keepdim=True), \
                    tgt_raw.std(0, keepdim=True) + 1e-8
                tgt_z = (tgt_raw - mu) / sd
                model = train_torch(model, Xtr, ytr, tgt_z, epochs, int_seed,
                                    use_ss=use_ss)
                probs, ss_pred = predict_torch(model, Xte, use_ss)
                if use_ss:
                    tgt_te_z = (tgt_full[te_t] - mu) / sd
                    n_e = min(256, ss_pred.size(0))
                    entry["ss_mse"] = float(F.mse_loss(
                        ss_pred[:n_e], tgt_te_z[:n_e]).item())
                del model
                torch.cuda.empty_cache()
            pred = probs.argmax(1).numpy()
            entry.update({"acc": float((pred == yte).mean()),
                          "entropy": float(-(probs * probs.clamp(min=1e-12).log())
                                           .sum(-1).mean())})
            save_fn(key, entry)
            res[(K, arm)] = entry
            print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% | "
                  f"H {entry['entropy']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return res


def run_proto(feats, Xb_raw, tgt_full, y_next, y_cur, gid, subj_a, seeds,
              epochs, done, save_fn, proto):
    all_res = defaultdict(list)
    if proto == "T":
        print(f"\n{'=' * 66}\nT 协议 — 试次级 GroupKFold(5) × {len(seeds)} 种子"
              f"\n{'=' * 66}", flush=True)
        for seed in seeds:
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for fi, (tr, te) in enumerate(
                    sgk.split(np.zeros(len(y_next)), y_next, gid)):
                r = run_fold(ARMS, feats, Xb_raw, tgt_full, y_next, y_cur,
                             tr, te, f"{seed}_f{fi}", seed, epochs,
                             done, save_fn, "T")
                for k, v in r.items():
                    all_res[k].append(v)
    else:
        print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试\n{'=' * 66}", flush=True)
        for s in range(int(subj_a.max()) + 1):
            te = subj_a == s
            tr = ~te
            r = run_fold(ARMS, feats, Xb_raw, tgt_full, y_next, y_cur,
                         tr, te, f"L_s{s}", 42, epochs, done, save_fn, "LOSO")
            for k, v in r.items():
                all_res[k].append(v)
    return all_res


# =========================================================================
# 5. 汇总 (延迟曲线 + P6 + 跨文件对比)
# =========================================================================
def summarize(all_res, proto):
    print(f"\n{'=' * 66}\nV10C SUMMARY — {proto} (切换检测延迟曲线)\n{'=' * 66}",
          flush=True)
    acc = {}
    for K in KSEC:
        for arm in ARMS[2:]:
            if all_res.get((K, arm)):
                acc[(K, arm)] = [r["acc"] for r in all_res[(K, arm)]]
    acc["marginal"] = [r["acc"] for r in all_res["marginal"]]
    acc["persist"] = [r["acc"] for r in all_res["persist"]]
    print(f"  基线: marginal {np.mean(acc['marginal']) * 100:.1f} | "
          f"persist {np.mean(acc['persist']) * 100:.1f}", flush=True)
    hdr = "  " + "".join(f"{k:>9.1f}s" for k in KSEC)
    print(hdr, flush=True)
    for arm in ARMS[2:]:
        row = f"  {arm:<15}"
        for K in KSEC:
            v = acc.get((K, arm))
            row += f"{np.mean(v) * 100:9.1f}" if v else f"{'—':>9}"
        print(row, flush=True)
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    for K in KSEC:
        a, b = acc.get((K, "dyn-plv-ss")), acc.get((K, "static-plv-mlp"))
        if a and b:
            c = min(len(a), len(b))
            d = np.mean(np.array(a[:c]) - np.array(b[:c])) * 100
            t, p = ttest_rel(a[:c], b[:c])
            v = "NEUTRAL" if abs(d) < 1.0 else "dyn-plv-ss 胜" if d > 0 else "static 胜"
            print(f"  K={K}s: dyn-plv-ss vs static-plv-mlp Δ={d:+5.1f} 点 "
                  f"(p={p:.3f}) → {v}", flush=True)
    for K in KSEC:                      # 原始信号 vs 耦合表征
        a, b = acc.get((K, "raw-cnn")), acc.get((K, "dyn-plv-ss"))
        if a and b:
            c = min(len(a), len(b))
            d = np.mean(np.array(a[:c]) - np.array(b[:c])) * 100
            t, p = ttest_rel(a[:c], b[:c])
            v = "NEUTRAL" if abs(d) < 1.0 else "raw-cnn 胜" if d > 0 else "dyn-plv-ss 胜"
            print(f"  K={K}s: raw-cnn vs dyn-plv-ss Δ={d:+5.1f} 点 (p={p:.3f}) "
                  f"→ {v} [原始 vs 耦合表征]", flush=True)
    # 延迟指标: 最佳臂 acc(K) 达到其 K=4 平台 90% 的最小 K
    cand = [a for a in ("dyn-plv-ss", "dyn-plv-lstm", "raw-cnn")
            if (4.0, a) in acc]
    for best in cand[:1]:
        curve = [np.mean(acc[(K, best)]) for K in KSEC if (K, best) in acc]
        if len(curve) == len(KSEC):
            thr = 0.9 * curve[-1]
            lat = next((k for k, v in zip(KSEC, curve) if v >= thr), None)
            print(f"  识别延迟: {best} 在 K={lat}s 达到 4s 平台值的 90% "
                  f"(平台 {curve[-1] * 100:.1f}%, 阈值 {thr * 100:.1f}%)", flush=True)
    h1 = [r["entropy"] for r in all_res[(4.0, "dyn-plv-ss")]]
    h2 = [r["entropy"] for r in all_res[(4.0, "dyn-plv-lstm")]]
    print(f"  输出熵诊断 (K=4): ss {np.mean(h1):.3f} vs lstm {np.mean(h2):.3f}",
          flush=True)
    sse = [r["ss_mse"] for r in all_res[(4.0, "dyn-plv-ss")] if "ss_mse" in r]
    if sse:
        print(f"  自监督 engagement (K=4, z 空间 MSE): {np.mean(sse):.3f} "
              f"(≈1=未学, <0.7=咬上; 预期低于 v10b 跨试次的 0.89)", flush=True)
    return acc


def cross_tail_vs_onset(done, acc, proto):
    """与 v10b 同折同种子配对对比: 旧试次尾部 vs 新试次头部 (K=4)."""
    path = os.path.join(M.RESULTS_DIR, "eeg_v10b_lean_transition_results.json")
    if not os.path.exists(path):
        print("  [cross] v10b 结果不存在, 跳过尾部 vs 头部对比", flush=True)
        return
    d10b = json.load(open(path))
    print("--- 跨文件配对 Δ: v10c 头部(onset K=4) vs v10b 尾部(tail) ---", flush=True)
    for arm in ("static-plv-mlp", "dyn-plv-lstm", "dyn-plv-ss"):
        tail_vals, head_vals = [], []
        for k, v in d10b.items():
            if not (isinstance(k, str) and k.startswith(f"{arm}|{proto}|")):
                continue
            cfg = k.split("|", 2)[-1]
            hk = f"{arm}|K4.0|{proto}|{cfg}"
            if hk not in done or not isinstance(done[hk], dict):
                continue
            tail_vals.append(v["acc"])
            head_vals.append(done[hk]["acc"])
        if not tail_vals:
            continue
        d = np.mean(np.array(head_vals) - np.array(tail_vals)) * 100
        t, p = ttest_rel(head_vals, tail_vals)
        verdict = "新试次头部" if d > 1.0 else ("旧试次尾部" if d < -1.0
                                                else "NEUTRAL (两处都有)")
        print(f"  {arm:<15} 头部 vs 尾部 Δ={d:+5.1f} 点 (p={p:.3f}) "
              f"→ 转换信息住在 {verdict}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 5 被试, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="both",
                    choices=["T", "LOSO", "both"])
    ap.add_argument("--tag", type=str, default="v10c_onset_switch")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs, args.seeds = 5, 10, 1
        args.tag += "_quick"
        print("[QUICK MODE] 5 subjects, 10ep, 1 seed (smoke)")

    n_subj = args.subjects
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    t0 = time.time()
    Xa, Xb, y_next, y_cur, gid, subj_a = build_transition_dataset(n_subj)
    plv_onset = precompute_onset_plv(Xb, n_subj)       # {K: (M,5,66,T_k)}
    feats = {}
    for K in KSEC:
        plv = plv_onset[K]
        T_k = plv.size(-1)
        feats[K] = (plv.permute(0, 3, 1, 2).reshape(-1, T_k, D_IN),
                    plv.mean(-1).permute(0, 2, 1).reshape(-1, D_IN))
    tgt_full = plv_onset[4.0].mean(-1).permute(0, 2, 1).reshape(-1, D_IN)
    del Xa, plv_onset
    print(f"[v10c] 特征就绪: K∈{KSEC} | SS目标(完整头部) {tgt_full.shape} | "
          f"prep {time.time() - t0:.0f}s", flush=True)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_proto(feats, Xb, tgt_full, y_next, y_cur, gid, subj_a,
                        list(range(args.seeds)), args.epochs, done, save_fn, "T")
        acc = summarize(res, "T")
        cross_tail_vs_onset(done, acc, "T")
        summaries["T"] = {"acc": {
            f"K{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
        summaries["T"]["marginal"] = (float(np.mean(acc["marginal"])), 0.0)
        summaries["T"]["persist"] = (float(np.mean(acc["persist"])), 0.0)
    if args.protocol in ("LOSO", "both"):
        res = run_proto(feats, Xb, tgt_full, y_next, y_cur, gid, subj_a,
                        None, args.epochs, done, save_fn, "LOSO")
        acc = summarize(res, "LOSO")
        cross_tail_vs_onset(done, acc, "LOSO")
        summaries["LOSO"] = {"acc": {
            f"K{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
        summaries["LOSO"]["marginal"] = (float(np.mean(acc["marginal"])), 0.0)
        summaries["LOSO"]["persist"] = (float(np.mean(acc["persist"])), 0.0)
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "情绪切换检测: 新试次开头 K∈{0.5,1,2,4}s 动态PLV → 新情绪; "
                    "与 v10b 同标签同折切分 (跨文件配对合法); T=试次级"
                    "GroupKFold(5)×seeds, LOSO=15折; 自监督=早期动力学→完整头部"
                    "耦合本征 (z标准化, λ=1.0); 基线扩增: RBF-SVC (静态/动态) "
                    "+ 原始EEG小卷积网; 坑1/坑2 规避与 v10b 同.",
        "subjects": n_subj, "epochs": args.epochs, "seeds_T": args.seeds,
        "keep_rate": float((y_cur == y_next).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10c_onset_switch_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10c log] {it_path}")


if __name__ == "__main__":
    main()
