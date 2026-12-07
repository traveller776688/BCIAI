#!/usr/bin/env python3
"""
EEG v13a — Round 1 输入信息消融 (Codex 任务 1/2): 功率支路 + PLV 时间尺度
================================================================================
问题: 当前主场 4 分类 LOSO 的 PLV 空间仅水循环 ≈36.6%, DE 空间 ≈45.2 —
  36% 里有多少来自输入信息被限制 (功率被压弱 / PLV 估计窗口过短)?

设计 (复用 v10h 主场 harness: build_hometurf 折切分/DE/raw 对齐/种子/缓存键):
  P0 组 (仅水循环参照, 同预算 50ep):
    plv-mlp-T0   区域 PLV(0.5s×8) → MLP
    plv-vib-T0   同上 + VIB 瓶颈(K=32, β 预热) = "仅耦合+水循环" 骨架
  P1 = v10h de-full-mlp 45.19 (现有缓存, load_ref 配对)
  P2 组 (耦合+功率, 无水 — Codex 表: 测量两种表示互补性):
    fusion-mlp-T0/T1/T2   [LN(MLP(PLV)); LN(MLP(DE))] → MLP → 4
  P3 = fusion-vib-T2 (P2 + 水循环瓶颈, 检查瓶颈是否仍提供增益)

PLV 时间尺度 (Codex 任务 2, 初始候选值):
  T0 = 全频段 0.5s×8 子窗池化 (当前口径)  T1 = 全频段 4s×1
  T2 = 频段分窗 δ4s θ2s α2s β1s γ1s (每频段多子窗池化, 不复制伪装动态)

协议: LOSO 15 折 × 零校准 × 试次级无泄漏 × 种子42 × 50ep × 同折切分
  (与 v10h FULL|LOSO 完全一致 → 跨文件配对合法). --val 打开源域验证折
  (每折再留一个源被试: 13 训 1 验 1 测, Codex 任务 0 筛选协议, 仅开发用).
缓存: results/eeg_v13a_input_results.json; --quick 独立 tag (v5f 教训).
"""
import argparse, json, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"C:\Users\LENOVO\Desktop\DAME科研过程")
import eeg_v10h_dame_de as V10
import eeg_v5_coupling_experiment as C5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v13a-input] Device: {C5.DEVICE}")

FS = C5.FS_TARGET                    # 200
T_RAW = C5.WINDOW_SAMPLES            # 800
BANDS = C5.BANDS
BAND_NAMES = C5.BAND_NAMES
REGION_GROUPS = C5.REGION_GROUPS
PAIR_I, PAIR_J = C5.make_pairs(len(REGION_GROUPS))
P_PAIRS = len(PAIR_I)                # 66
D_PLV = len(BANDS) * P_PAIRS         # 330
D_DE = 310
D_HID = 128
K_LAT = 32
EPOCHS = 50
BS = 128
LR = 1e-3
BETA_MAX = 0.2                       # KL 每维平均后的强度 (与 v5 的 0.008×32维总和同量级)
WARM_FRAC = 1 / 3                    # β 预热覆盖前 1/3 训练
SEGS = {                             # 各频段子窗秒数
    "T0": {"delta": 0.5, "theta": 0.5, "alpha": 0.5, "beta": 0.5, "gamma": 0.5},
    "T1": {"delta": 4.0, "theta": 4.0, "alpha": 4.0, "beta": 4.0, "gamma": 4.0},
    "T2": {"delta": 4.0, "theta": 2.0, "alpha": 2.0, "beta": 1.0, "gamma": 1.0},
}
ARMS = ["plv-mlp-T0", "plv-vib-T0",
        "fusion-mlp-T0", "fusion-mlp-T1", "fusion-mlp-T2",
        "fusion-vib-T2"]


# =========================================================================
# 1. 区域 PLV: 任意时间尺度 (频段分窗 → 子窗池化)
# =========================================================================
def region_signal(Xraw):
    """(B,62,800) → (B,R,800) 区域均值信号."""
    return torch.stack([Xraw[:, g, :].mean(1) for g in REGION_GROUPS], 1)


def plv_timescale(reg, segs, chunk=64):
    """reg (B,R,T) → 特征 (B, F*P): 每频段按 segs[b] 秒切子窗, 逐子窗 PLV 后池化."""
    B, R, T = reg.shape
    out = []
    for bname in BAND_NAMES:
        lo, hi = BANDS[bname]
        step = int(segs[bname] * FS)
        nwin = max(1, T // step)
        xb = C5.bandpass_fft(reg, lo, hi)
        ph = torch.angle(C5.hilbert_analytic(xb))
        feats = []
        for k in range(nwin):
            s = slice(k * step, min((k + 1) * step, T))
            ph_k = ph[..., s]
            plv_k = []
            for c in range(0, P_PAIRS, chunk):
                i1 = PAIR_I[c:c + chunk]
                i2 = PAIR_J[c:c + chunk]
                d = ph_k[:, i1, :] - ph_k[:, i2, :]
                plv_k.append(torch.sqrt(torch.cos(d).mean(-1) ** 2
                                        + torch.sin(d).mean(-1) ** 2))
            feats.append(torch.cat(plv_k, 1))
        out.append(torch.stack(feats, -1).mean(-1))    # (B,P) 池化
    return torch.cat(out, -1)                          # (B, F*P)


# =========================================================================
# 2. 模型: MLP / VIB 融合 (Codex 任务 1/3 骨架)
# =========================================================================
class VIB(nn.Module):
    """VIB 瓶颈: [..] → μ,σ → z (K 维), 输出 z 与每维平均 KL."""
    def __init__(self, d_in, k=K_LAT):
        super().__init__()
        self.mu = nn.Linear(d_in, k)
        self.logvar = nn.Linear(d_in, k)

    def forward(self, h):
        mu, lv = self.mu(h), self.logvar(h)
        if self.training:
            z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        else:
            z = mu
        kl_per_dim = 0.5 * (mu ** 2 + lv.exp() - lv - 1.0).mean(0).mean()
        return z, kl_per_dim


class FusionModel(nn.Module):
    """fusion-mlp / fusion-vib / plv-* 共用骨架.
    use_de: 是否拼接 DE 支路; use_vib: 是否过 VIB 瓶颈."""
    def __init__(self, use_de=True, use_vib=False):
        super().__init__()
        self.use_de = use_de
        self.use_vib = use_vib
        self.plv_enc = nn.Sequential(nn.Linear(D_PLV, D_HID), nn.GELU())
        self.de_enc = nn.Sequential(nn.Linear(D_DE, D_HID), nn.GELU()) \
            if use_de else None
        d_in = (2 if use_de else 1) * D_HID
        self.vib = VIB(d_in) if use_vib else None
        d_f = K_LAT if use_vib else d_in
        self.head = nn.Sequential(
            nn.LayerNorm(d_f), nn.Linear(d_f, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, 4))

    def forward(self, h_plv, x_de=None):
        hp = self.plv_enc(h_plv)
        parts = [hp]
        if self.use_de:
            parts.append(self.de_enc(x_de))
        h = torch.cat(parts, -1)
        kl = torch.tensor(0.0, device=h.device)
        if self.use_vib:
            h, kl = self.vib(h)
        return self.head(h), kl


def beta_of(ep, total):
    return BETA_MAX * min(1.0, ep / max(1, int(total * WARM_FRAC)))


def train_fusion(model, Ptr, Dtr, ytr, epochs, seed):
    """Ptr: (B,330) PLV 特征; Dtr: (B,310) DE 均值 (可 None); CE + β(t)KL."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    n = Ptr.size(0)
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(n)
        beta = beta_of(ep, epochs)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            pb = Ptr[bi].to(C5.DEVICE)
            db = Dtr[bi].to(C5.DEVICE) if Dtr is not None else None
            yb = ytr[bi].to(C5.DEVICE)
            logits, kl = model(pb, db)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.1) + beta * kl
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def predict_fusion(model, Pte, Dte, bs=256):
    outs = []
    for i in range(0, Pte.size(0), bs):
        pb = Pte[i:i + bs].to(C5.DEVICE)
        db = Dte[i:i + bs].to(C5.DEVICE) if Dte is not None else None
        outs.append(F.softmax(model(pb, db)[0], -1).cpu())
    return torch.cat(outs)


# =========================================================================
# 3. 折驱动 (v10h 同构: 同折同种子, 键 |FULL|LOSO|cfg)
# =========================================================================
def run_fold(Xmean, Xraw, y, subj, tr, te, cfg, int_seed, epochs, done,
             save_fn, val_mode=False):
    ytr = torch.from_numpy(y[tr]).long()
    yte = y[te]
    Dtr = Xmean[tr].float()
    Dte = Xmean[te].float()
    # 源域验证折 (Task 0 筛选协议): 训练源被试里留 id 最大者作 val
    val_idx = None
    if val_mode:
        tr_ids = np.unique(subj[tr])
        val_subj = tr_ids.max()
        vmask = np.zeros(tr.sum(), dtype=bool)
        vmask[subj[tr] == val_subj] = True
        val_idx = vmask
        tr_mask = ~vmask
        Dtr_train, Dtr_val = Dtr[tr_mask], Dtr[val_idx]
        ytr_train = ytr[tr_mask]
    else:
        Dtr_train, Dtr_val, ytr_train = Dtr, None, ytr

    with torch.no_grad():
        reg = region_signal(Xraw.to(C5.DEVICE))
        Ptr = {t: plv_timescale(reg[tr], SEGS[t]).cpu() for t in SEGS}
        Pte = {t: plv_timescale(reg[te], SEGS[t]).cpu() for t in SEGS}
    del reg
    torch.cuda.empty_cache()

    for arm in ARMS:
        key = f"{arm}|FULL|LOSO|{cfg}"
        if key in done:
            print(f"  [skip] {key} (done)", flush=True)
            continue
        t0 = time.time()
        torch.manual_seed(int_seed)
        np.random.seed(int_seed)
        use_de = arm.startswith("fusion")
        use_vib = "vib" in arm
        ttag = arm.split("-")[-1]
        model = FusionModel(use_de=use_de, use_vib=use_vib).to(C5.DEVICE)
        train_fusion(model, Ptr[ttag], Dtr_train if use_de else None,
                     ytr_train, epochs, int_seed)
        probs = predict_fusion(model, Pte[ttag], Dte if use_de else None)
        pred = probs.argmax(1).numpy()
        entry = {"acc": float((pred == yte).mean())}
        if val_mode:
            vp = predict_fusion(model, Ptr[ttag][val_idx],
                                Dtr_val if use_de else None)
            entry["val_acc"] = float((vp.argmax(1).numpy()
                                      == ytr[val_idx].numpy()).mean())
        save_fn(key, entry)
        print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% "
              f"{('val ' + str(round(entry.get('val_acc', 0) * 100, 1))) if val_mode else ''}"
              f" | {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()


def summarize(done, cfg):
    print(f"\n{'=' * 70}\nV13A INPUT ABLATION ({cfg})\n{'=' * 70}")
    for arm in ARMS:
        entries = [v for k_, v in done.items()
                   if k_.startswith(f"{arm}|FULL|LOSO|{cfg}")]
        if entries:
            accs = np.array([e["acc"] for e in entries]) * 100
            vals = ([e.get("val_acc") for e in entries if "val_acc" in e])
            vstr = (f" val={np.mean(vals) * 100:.1f}"
                    if vals else "")
            print(f"  {arm:<16} {accs.mean():6.2f} ± {accs.std(ddof=1):.2f} "
                  f"(n={len(accs)}){vstr}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0,
                    help="ALL_SEEDS=[42,123,789] 起点索引")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--val", action="store_true",
                    help="源域验证折 (Task 0 筛选协议: 13训/1验/1测)")
    ap.add_argument("--tag", type=str, default="v13a")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.epochs = 2, 3
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 3 epochs")
    if args.fast:
        args.subjects = args.fast
    seeds = C5.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")

    Xseq, lens, Xmean, y, subj, Xraw = V10.build_hometurf(args.subjects)
    out_path = os.path.join(C5.RESULTS_DIR, f"eeg_{args.tag}_input_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    for seed in seeds:
        for s in range(args.subjects):
            te = subj == s
            tr = ~te
            cfg = f"{args.tag}_s{s}_seed{seed}"   # 折号+种子入键
            run_fold(Xmean, Xraw, y, subj, tr, te, cfg, seed, args.epochs,
                     done, save_fn, val_mode=args.val)
    summarize(done, args.tag)


if __name__ == "__main__":
    main()
