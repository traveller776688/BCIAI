#!/usr/bin/env python3
"""
EEG v5c — 经典传导式 UDA 全集（迁移学习文献"偷看测试集"的经典写法, 独立文件）
==================================================================================
动机 (2026-08-29 用户指令): 主表直接迁移(不看测试集)天花板 ~40% (DE+LOSO,
  Suo&Li 2026), 主表 DAME 34.37 / DeepCORAL 31.42; 而迁移学习文献的
  72.6–88.2% (MCTL-SLAC 72.6 / Coarse-to-Fine 82.8 / DDSPR 78.0) 全部来自
  "可以偷看测试集"的传导式协议 (transductive: 目标被试的无标签窗口进训练).
  本文件把文献里的经典方法按原版口径搬到我们的数据上, 诚实回答:
  差距到底来自协议(看没看到测试数据), 还是来自方法本身.

与 v5b 的关系: v5b-UDA 对比的是 DAME 原生对齐机制 (Coup/Z/Adv);
  本文件是对外经典方法全集, 两文件互补, 主文件零改动 (只 import 加载器).

协议 (诚实口径, 与主表严格可比):
  - LOSO 折叠、被试划分、测试集与主表完全一致 (M.load_raw_with_pairs 同源);
    唯一区别 = 每折训练额外喂目标被试的**无标签窗口** (标签绝不进损失).
  - 特征 = DE 差分熵 (经典写法, SEED-IV 标准 5 频带 × 62 通道 = 310 维).
    偏差声明: 文献多用 1s 窗 DE; 我们窗口为 4s, 取 4×1s 段内 DE 平均
    (与主表同窗口口径, 牺牲 4× 样本量换取与主表同折可比).
  - 种子/轮数/优化器预算与主表一致: seeds [42,123,789], 15 epochs,
    AdamW lr=2e-4, batch 64.
  - 浅层核方法 (TCA/JDA) 为控制核矩阵规模, 源/目标各采 ≤2000 窗拟合子空间,
    SVC 在子空间上全源训练、全目标测试 (无采样偏差进入最终指标).

方法 (经典写法, 按原论文):
  Shallow (DE + SVC, 特征层对齐):
    NoAdapt-SVC  直接迁移下界 (无偷看, DE 口径的"天花板"锚点)
    TCA          Pan et al., TNN 2011 — MMD + 核主成分 (μ=1, RBF, d=64)
    JDA          Long et al., CVPR 2013 — TCA + 伪标签类 MMD, T=3 迭代
    CORAL        Sun et al., AAAI 2016 — 协方差白化+重着色 (闭式, 全数据)
  Deep (DE → MLP, 对抗/MMD 对齐, 无标签目标批次进训练):
    DANN         Ganin et al., JMLR 2016 — GRL 二分类域判别器, w=0.1
    ADDA         Tzeng et al., CVPR 2017 — 源预训练 + 对抗适配目标编码器
    CDAN         Long et al., CVPR 2018 — 条件对抗 (多线性映射 + 熵加权), w=0.1
    DAN-MMD      Long et al., ICML 2015 — 多核 RBF MMD 对齐倒数第二层, w=0.5
  权重口径: 对抗臂 0.1 = 主文件 DANN 域损失预算; 0.5 = 主文件 DeepCORAL 预算.

判读 (P6 伞条款): 点单位 (Δ×100) vs NoAdapt-SVC, |Δ|<1.0 → NEUTRAL;
  配对 t 检验 p 值作参考; 无论符号一律如实落盘 classic_uda_iterations.jsonl.
"""
import math, json, time, os, sys, warnings
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import linalg
from sklearn.svm import SVC

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v5c-classicUDA] Device: {M.DEVICE}")

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 14),
         "beta": (14, 31), "gamma": (31, 50)}
TCA_BASIS = 2000          # 每侧核基点数 (TCA/JDA 子空间拟合)
TCA_DIM = 64              # 子空间维度
TCA_MU = 1.0              # TCA/JDA 正则 (经典默认)
JDA_ITERS = 3             # JDA 伪标签迭代轮数
MLP_HID = [256, 128]      # 深度臂编码器
ADV_W = 0.1               # 对抗臂域损失预算 (= 主文件 DANN 预算)
MMD_W = 0.5               # DAN-MMD 对齐预算 (= 主文件 DeepCORAL 预算)

# =========================================================================
# 1. DE 特征提取 (经典写法) — 4s 窗 → 4×1s 段 → FFT 频带能量 → DE, 段内平均
#    DE = 0.5·log(2πe·σ²), σ² 由 Parseval 定理用频带能量估计; 缓存到磁盘
# =========================================================================
def compute_de_features(X_np, fs=M.FS_TARGET):
    """X_np: (n, C, 800) → (n, C*5). 分段 FFT, 频带能量 → DE, 段平均."""
    n, C, T = X_np.shape
    nseg = 4
    seg = T // nseg                        # 200 样本 = 1s
    bins = np.fft.rfftfreq(seg, d=1.0 / fs)
    band_idx = {}
    for b, (lo, hi) in BANDS.items():
        band_idx[b] = np.where((bins >= lo) & (bins < hi))[0]
    out = np.empty((n, C * len(BANDS)), dtype=np.float32)
    log2pie = math.log(2 * math.pi * math.e)
    for i in range(0, n, 256):
        blk = X_np[i:i + 256].reshape(-1, C, nseg, seg).astype(np.float64)
        spec = np.abs(np.fft.rfft(blk, axis=3)) ** 2 / seg   # 能量密度
        feats = []
        for b in BANDS:
            e = spec[..., band_idx[b]].sum(axis=3)           # (m,C) 频带能量
            sigma2 = np.clip(e / band_idx[b].size, 1e-12, None)
            de = 0.5 * (log2pie + np.log(sigma2))            # (m,C)
            feats.append(de)
        out[i:i + 256] = np.stack(feats, axis=2).mean(axis=3).reshape(-1, C * len(BANDS))
    return out

def load_de_cached(n_subjects):
    cache = os.path.join(M.RESULTS_DIR, f"de_cache_v5c_{n_subjects}.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[DE] 缓存命中: {cache}")
        return d["X"], d["y"], d["subj"]
    t0 = time.time()
    X, y, subj, _pair, _wid = M.load_raw_with_pairs(n_subjects=n_subjects)
    Xn = X.numpy()
    print(f"[DE] 原始窗口 {Xn.shape}, 提取 DE (310 维)…")
    Xde = compute_de_features(Xn)
    np.savez(cache, X=Xde, y=y.numpy(), subj=subj.numpy())
    print(f"[DE] 完成并缓存 ({time.time() - t0:.0f}s): {cache}")
    return Xde, y.numpy(), subj.numpy()

# =========================================================================
# 2. 浅层经典: TCA / JDA / CORAL
# =========================================================================
def rbf_kernel_chunked(X, Y, sigma):
    """RBF 核, 分块算防止内存爆炸. X:(n,d) Y:(m,d) → (n,m) float64"""
    out = np.empty((len(X), len(Y)), dtype=np.float64)
    for i in range(0, len(X), 512):
        sq = ((X[i:i + 512, None, :] - Y[None, :, :]) ** 2).sum(-1)
        out[i:i + 512] = np.exp(-sq / (2 * sigma ** 2))
    return out

def median_sigma(X, sample=600):
    idx = np.random.RandomState(0).choice(len(X), min(sample, len(X)), replace=False)
    Xs = X[idx]
    d = ((Xs[:, None, :] - Xs[None, :, :]) ** 2).sum(-1)
    m = np.median(d[d > 0]) if (d > 0).any() else 1.0
    return math.sqrt(max(m, 1e-6))

def mmd_matrix(ns, nt):
    """经典 MMD 矩阵 L: 源-源 1/ns², 目标-目标 1/nt², 交叉 -1/(ns·nt)"""
    n = ns + nt
    L = np.zeros((n, n))
    L[:ns, :ns] = 1.0 / (ns * ns)
    L[ns:, ns:] = 1.0 / (nt * nt)
    L[:ns, ns:] = -1.0 / (ns * nt)
    L[ns:, :ns] = -1.0 / (ns * nt)
    return L

def _tca_kernel_solve(K, L, mu):
    """广义特征分解: (K L K + μI) W = K H K W φ, 取最大 d 特征值"""
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    A = K @ H @ K
    B = K @ L @ K + mu * np.eye(n)
    evals, evecs = linalg.eigh(A, B, check_finite=False)
    idx = np.argsort(evals)[::-1][:TCA_DIM]
    return evecs[:, idx]

def coral_fit_transform(Xs, Xt, lambda_=1.0):
    """经典 CORAL: 源白化 + 目标重着色 (Sun et al. 2016 闭式解)"""
    Cs = np.cov(Xs.T) + lambda_ * np.eye(Xs.shape[1])
    Ct = np.cov(Xt.T) + lambda_ * np.eye(Xt.shape[1])
    Ds, Us = np.linalg.eigh(Cs)
    Dt, Ut = np.linalg.eigh(Ct)
    Ws = Us @ np.diag(1.0 / np.sqrt(np.clip(Ds, 1e-12, None))) @ Us.T  # 白化
    Wt = Ut @ np.diag(np.sqrt(np.clip(Dt, 1e-12, None))) @ Ut.T         # 重着色
    return Xs @ Ws @ Wt, Xt          # 源 → 目标空间; 目标原样

# =========================================================================
# 3. 深度经典: 共享编码器 MLP + DANN / ADDA / CDAN / DAN-MMD
# =========================================================================
def build_encoder(d_in=310, d_hid=MLP_HID):
    layers, prev = [], d_in
    for h in d_hid:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.3)]
        prev = h
    return nn.Sequential(*layers), prev

class DANN_MLP(nn.Module):
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = build_encoder(d_in)
        self.task = nn.Linear(self.fd, nc)
        self.disc = nn.Sequential(nn.Linear(self.fd, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 2))
        self._lam = 0.0

    def set_lam(self, lam):
        self._lam = lam

    def forward(self, X, need_f=False):
        f = self.enc(X)
        if need_f:
            return f
        return self.task(f)

    def adv_loss(self, Xs, Xt):
        fs, ft = self.enc(Xs), self.enc(Xt)
        f = torch.cat([fs, ft], dim=0)
        dom = torch.cat([f.new_zeros(fs.size(0), dtype=torch.long),
                         f.new_ones(ft.size(0), dtype=torch.long)])
        return ADV_W * F.cross_entropy(self.disc(M.GradReverse.apply(f, self._lam)), dom)

class ADDA_MLP(nn.Module):
    """ADDA: 源阶段 CE 预训练; 适配阶段目标编码器从源初始化, 与判别器交替两步"""
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = build_encoder(d_in)
        self.task = nn.Linear(self.fd, nc)
        self.disc = nn.Sequential(nn.Linear(self.fd, 64), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(64, 2))

    def forward(self, X):
        return self.task(self.enc(X))

class CDAN_MLP(nn.Module):
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = build_encoder(d_in)
        self.task = nn.Linear(self.fd, nc)
        self.disc = nn.Sequential(nn.Linear(self.fd * nc, 256), nn.ReLU(),
                                  nn.Dropout(0.3), nn.Linear(256, 2))
        self._lam = 0.0

    def set_lam(self, lam):
        self._lam = lam

    def forward(self, X):
        return self.task(self.enc(X))

    def adv_loss(self, Xs, Xt):
        fs, ft = self.enc(Xs), self.enc(Xt)
        gs, gt = self.task(fs), self.task(ft)
        ps, pt = F.softmax(gs, 1), F.softmax(gt, 1)
        # 条件熵加权 (CDAN+E 经典变体)
        H = lambda p: -(p * (p + 1e-12).log()).sum(1)
        ws = (1 + (-H(ps)).exp()).detach()
        wt = (1 + (-H(pt)).exp()).detach()
        # 多线性映射 h = f ⊗ p
        hs = torch.bmm(fs.unsqueeze(2), ps.unsqueeze(1)).flatten(1)
        ht = torch.bmm(ft.unsqueeze(2), pt.unsqueeze(1)).flatten(1)
        h = torch.cat([hs, ht], dim=0)
        dom = torch.cat([h.new_zeros(hs.size(0), dtype=torch.long),
                         h.new_ones(ht.size(0), dtype=torch.long)])
        w = torch.cat([ws, wt])
        loss = F.cross_entropy(self.disc(M.GradReverse.apply(h, self._lam)), dom,
                               reduction="none")
        return ADV_W * (w * loss).mean()

class DANMMD_MLP(nn.Module):
    """DAN: 倒数第二层特征多核 RBF MMD (带宽 2^k·σ, k=-2..2)"""
    def __init__(self, d_in=310, nc=M.N_CLASSES):
        super().__init__()
        self.enc, self.fd = build_encoder(d_in)
        self.task = nn.Linear(self.fd, nc)

    def forward(self, X):
        return self.task(self.enc(X))

    def mmd_loss(self, Xs, Xt):
        fs, ft = self.enc(Xs), self.enc(Xt)
        m, n = fs.size(0), ft.size(0)
        fs, ft = fs.view(m, -1), ft.view(n, -1)
        total = 0.0
        with torch.no_grad():
            cat = torch.cat([fs, ft], dim=0)
            pw = ((cat[:, None] - cat[None, :]) ** 2).sum(-1)
            med = torch.median(pw[pw > 0]) if (pw > 0).any() else torch.tensor(1.0)
            med = med.clamp(min=1e-6)
        for k in range(-2, 3):
            sigma = med * (2.0 ** k)
            gamma = 1.0 / (2 * sigma)
            Kss = (-gamma * ((fs[:, None] - fs[None, :]) ** 2).sum(-1)).exp()
            Ktt = (-gamma * ((ft[:, None] - ft[None, :]) ** 2).sum(-1)).exp()
            Kst = (-gamma * ((fs[:, None] - ft[None, :]) ** 2).sum(-1)).exp()
            total += Kss.mean() + Ktt.mean() - 2 * Kst.mean()
        return MMD_W * total / 5.0

# =========================================================================
# 4. 训练循环 (传导式: 源带标签 + 目标无标签批次)
# =========================================================================
def train_epoch_adv(model, Xs, ys, Xt, opt, bs=M.BATCH_SIZE, kind="dann"):
    model.train()
    n, nt = Xs.size(0), Xt.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, bs):
        bidx = idx[i:i + bs]
        xb, yb = Xs[bidx], ys[bidx]
        ti = torch.randint(0, nt, (xb.size(0),))
        xt = Xt[ti]
        out = model(xb)
        loss = F.cross_entropy(out, yb, label_smoothing=0.1)
        if kind in ("dann", "cdan"):
            loss = loss + model.adv_loss(xb, xt)
        else:                                   # dan-mmd
            loss = loss + model.mmd_loss(xb, xt)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / max(1, int(np.ceil(n / bs)))

def train_adda_fold(model, Xs, ys, Xt, epochs, bs=M.BATCH_SIZE):
    """经典 ADDA 两阶段 (Tzeng 2017):
    Phase1 源 CE 预训练 (编码器+分类器);
    Phase2 目标编码器从源初始化, 判别器与目标编码器交替两步对抗,
    分类器冻结. 返回总损失均值 (Phase2 判别器损失)."""
    n, nt = Xs.size(0), Xt.size(0)
    # ---- Phase 1: 源 CE ----
    opt1 = torch.optim.AdamW(list(model.enc.parameters()) +
                             list(model.task.parameters()),
                             lr=M.LR, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, bs):
            bidx = idx[i:i + bs]
            out = model(Xs[bidx])
            loss = F.cross_entropy(out, ys[bidx], label_smoothing=0.1)
            opt1.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt1.step()
    # ---- Phase 2: 对抗适配 (目标编码器副本, 分类器冻结) ----
    enc_t, _ = build_encoder()
    enc_t.load_state_dict(model.enc.state_dict())
    enc_t = enc_t.to(M.DEVICE)
    opt_g = torch.optim.AdamW(enc_t.parameters(), lr=M.LR, weight_decay=1e-4)
    opt_d = torch.optim.AdamW(model.disc.parameters(), lr=M.LR, weight_decay=1e-4)
    tot = 0.0
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, bs):
            bidx = idx[i:i + bs]
            xb, yb = Xs[bidx], ys[bidx]
            ti = torch.randint(0, nt, (xb.size(0),))
            xt = Xt[ti]
            # 判别器步 (两个编码器都冻结)
            opt_d.zero_grad()
            fs = model.enc(xb).detach()
            ft = enc_t(xt).detach()
            ld = F.cross_entropy(model.disc(fs), fs.new_zeros(fs.size(0), dtype=torch.long)) + \
                 F.cross_entropy(model.disc(ft), ft.new_ones(ft.size(0), dtype=torch.long))
            ld.backward(); opt_d.step()
            # 生成器步 (目标编码器骗过判别器; 源侧 CE 不参与 Phase2)
            opt_g.zero_grad()
            ft2 = enc_t(xt)
            lg = F.cross_entropy(model.disc(ft2), ft2.new_zeros(ft2.size(0), dtype=torch.long))
            lg.backward()
            torch.nn.utils.clip_grad_norm_(enc_t.parameters(), 1.0)
            opt_g.step()
            tot += lg.item()
    model.enc_t = enc_t        # 供评测: task(enc_t(Xt))
    return tot / max(1, int(np.ceil(n / bs)) * epochs)

def lam_schedule(ep, epochs):
    return min(1.0, 2.0 * ep / max(epochs - 1, 1))

# =========================================================================
# 5. LOSO 驱动器 (每折: 源带标签 + 目标无标签; 测试集与主表一致)
# =========================================================================
ARMS = {
    "NoAdapt-SVC": "shallow_none",
    "TCA":         "shallow_tca",
    "JDA":         "shallow_jda",
    "CORAL":       "shallow_coral",
    "DANN":        "deep_dann",
    "ADDA":        "deep_adda",
    "CDAN":        "deep_cdan",
    "DAN-MMD":     "deep_danmmd",
}

def _svc_train_eval(Zs, ys, Zt, yt, seed):
    svc = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    svc.fit(Zs, ys)
    pred = svc.predict(Zt)
    return (pred == yt).mean(), pred

def _standardize(Xs, Xt):
    mu, sd = Xs.mean(0, keepdims=True), Xs.std(0, keepdims=True) + 1e-8
    return (Xs - mu) / sd, (Xt - mu) / sd, (mu, sd)

def run_shallow_arm(arm, Xde, y, subj, seeds, done, save_fn, verbose=True):
    Ns = int(subj.max()) + 1
    for seed in seeds:
        for s in range(Ns):
            key = f"{arm}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s
            Xs, ys = Xde[~tm], y[~tm]
            Xt, yt = Xde[tm], y[tm]
            Zs, Zt, _ = _standardize(Xs, Xt)
            t0 = time.time()
            if arm == "NoAdapt-SVC":
                acc, pred = _svc_train_eval(Zs, ys, Zt, yt, seed)
            elif arm == "CORAL":
                Zs_c, Zt_c = coral_fit_transform(Zs, Zt)
                acc, pred = _svc_train_eval(Zs_c, ys, Zt_c, yt, seed)
            else:  # TCA / JDA
                do_jda = (arm == "JDA")
                Zs_t, Zt_t, info = _shallow_uda(Zs, Zt, ys, do_jda, seed)
                acc, pred = _svc_train_eval(Zs_t, ys, Zt_t, yt, seed)
                print(f"    [{arm}] {info}", flush=True)
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
            save_fn(key, acc)

def _shallow_uda(Xs_full, Xt_full, ys_full, do_jda, seed):
    """TCA / JDA 完整实现 (含 JDA 伪标签迭代). 核基 = 源/目标各 ≤TCA_BASIS
    随机采样; 子空间拟合在基上, 投影覆盖全源全目标 (分块核, 无采样偏差进指标)."""
    rng = np.random.RandomState(seed)
    ns_f, nt_f = len(Xs_full), len(Xt_full)
    nb = min(TCA_BASIS, ns_f, nt_f)
    si = rng.choice(ns_f, nb, replace=False)
    ti = rng.choice(nt_f, nb, replace=False)
    Xb = np.vstack([Xs_full[si], Xt_full[ti]])
    ys_b = ys_full[si]
    sigma = median_sigma(Xb)
    K = rbf_kernel_chunked(Xb, Xb, sigma)
    L = mmd_matrix(nb, nb)
    W = _tca_kernel_solve(K, L, TCA_MU)
    if do_jda:
        for it in range(JDA_ITERS):
            Zb = K @ W
            svc = SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
            svc.fit(Zb[:nb], ys_b)
            yt_hat = svc.predict(Zb[nb:])
            # 类 MMD 矩阵 Mc: 每个类上源真标签 / 目标伪标签 分布差异
            Mc = np.zeros_like(L)
            for c in range(M.N_CLASSES):
                sc = np.where(ys_b == c)[0]
                tc = nb + np.where(yt_hat == c)[0]
                if len(sc) == 0 or len(tc) == 0:
                    continue
                e_s = np.zeros(2 * nb); e_s[sc] = 1.0 / len(sc)
                e_t = np.zeros(2 * nb); e_t[tc] = 1.0 / len(tc)
                v = e_s - e_t
                Mc += np.outer(v, v)
            W = _tca_kernel_solve(K, L + Mc, TCA_MU)
    Zs_full_p = rbf_kernel_chunked(Xs_full, Xb, sigma) @ W
    Zt_full_p = rbf_kernel_chunked(Xt_full, Xb, sigma) @ W
    label = f"JDA(T={JDA_ITERS})" if do_jda else "TCA"
    return Zs_full_p, Zt_full_p, {"method": label, "sigma": round(sigma, 2)}

def run_deep_arm(arm, Xde, y, subj, seeds, epochs, done, save_fn, verbose=True):
    Ns = int(subj.max()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"{arm}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            tm = subj == s
            Xs_raw, ys = Xde[~tm], y[~tm]
            Xt_raw, yt = Xde[tm], y[tm]
            Xs_n, Xt_n, _ = _standardize(Xs_raw, Xt_raw)
            Xs = torch.from_numpy(Xs_n).float().to(M.DEVICE)
            Xt = torch.from_numpy(Xt_n).float().to(M.DEVICE)
            ys_t = torch.from_numpy(ys).long().to(M.DEVICE)
            yt_t = torch.from_numpy(yt).long()

            kind = ARMS[arm].split("_")[1]
            model = DANN_MLP() if kind == "dann" else \
                    ADDA_MLP() if kind == "adda" else \
                    CDAN_MLP() if kind == "cdan" else DANMMD_MLP()
            model = model.to(M.DEVICE)

            t0 = time.time()
            if kind == "adda":
                # 经典两阶段整体在 train_adda_fold 内 (2×epochs), 独立调度
                loss = train_adda_fold(model, Xs, ys_t, Xt, epochs)
                model.eval()
                preds = []
                with torch.no_grad():
                    for i in range(0, Xt.size(0), 256):
                        preds.append(model.task(model.enc_t(Xt[i:i + 256])).argmax(1).cpu())
                pred = torch.cat(preds)
                acc = (pred == yt_t).float().mean().item()
                print(f"    [ADDA] Phase2 判别损失={loss:.3f}", flush=True)
            else:
                opt = torch.optim.AdamW(model.parameters(), lr=M.LR,
                                        weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                    opt, T_0=10, T_mult=2)
                for ep in range(epochs):
                    if kind in ("dann", "cdan"):
                        model.set_lam(lam_schedule(ep, epochs))
                    loss = train_epoch_adv(model, Xs, ys_t, Xt, opt, kind=kind)
                    sched.step()
                    if verbose and (ep % 5 == 4 or ep == epochs - 1):
                        acc, _ = M.evaluate(model, Xt, yt_t)
                        print(f"    [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                              f"val_acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
                acc, pred = M.evaluate(model, Xt, yt_t)
            per_class = {c: (pred == c).float().mean().item() for c in range(M.N_CLASSES)}
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"per_class={per_class} ({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)
            del model
            if kind != "adda":
                del opt
            torch.cuda.empty_cache()

# =========================================================================
# 6. Main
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
    ap.add_argument("--tag", type=str, default="v5c_classic")
    ap.add_argument("--models", type=str, default=None,
                    help="逗号分隔, 默认全部 8 臂: " + ",".join(ARMS))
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
    arms = args.models.split(",") if args.models else list(ARMS)
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"未知臂 {a}; 可选: {list(ARMS)}")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    Xde, y, subj = load_de_cached(args.subjects)

    def save_fn(key, acc):
        done[key] = float(acc)          # 统一 Python float, 防 numpy 标量污染 JSON
        json.dump(done, open(out_path, "w"), indent=2)

    for name in arms:
        kind = ARMS[name]
        print(f"\n{'=' * 60}\nARM: {name} ({kind})\n{'=' * 60}", flush=True)
        if kind.startswith("shallow"):
            run_shallow_arm(name, Xde, y, subj, seeds, done, save_fn)
        else:
            run_deep_arm(name, Xde, y, subj, seeds, args.epochs, done, save_fn)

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

    print(f"\n{'=' * 70}\nCLASSIC UDA SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"transductive, DE 310d)\n{'=' * 70}")
    for name in arms:
        if name not in stats:
            continue
        s = stats[name]
        print(f"{name:<14} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} (n={s['n_folds']})")

    # ---- 配对裁决 vs NoAdapt-SVC (点单位, P6 伞条款 |Δ|<1.0 → NEUTRAL) ----
    noa = stats.get("NoAdapt-SVC")
    paired = {}
    if noa and noa["n_folds"]:
        print("\n配对 Δ vs NoAdapt-SVC (同折同种子, 点单位):")
        for name in arms:
            if name == "NoAdapt-SVC" or name not in stats:
                continue
            deltas, wins, n_pairs = [], 0, 0
            for k in sorted(done):
                if not k.startswith(name + "_"):
                    continue
                bk = k.replace(name, "NoAdapt-SVC", 1)
                if bk in done:
                    d = float(done[k] - done[bk]) * 100
                    deltas.append(d); n_pairs += 1
                    wins += int(d > 0)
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
        print("\n(无 NoAdapt-SVC 结果, 跳过配对裁决)")

    # ---- 落盘 (回溯) ----
    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "transductive-UDA-LOSO (经典方法全集: TCA/JDA/CORAL/DANN/"
                    "ADDA/CDAN/DAN-MMD; DE 310d; 目标无标签窗口进训练; "
                    "测试集与主表一致)",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": stats, "paired_vs_noadapt": paired,
    }
    it_path = os.path.join(M.RESULTS_DIR, "classic_uda_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[classic log] {it_path}")

if __name__ == "__main__":
    main()
