#!/usr/bin/env python3
"""
EEG v8i — DAME 先验松绑版 (三件套, 传导式 LOSO, 独立文件)
==================================================================================
动机 (2026-08-31 用户指令): 用户诊断 DAME 的"护城河"在宽松 UDA 下变成"枷锁",
  三个原因: ①冻结 DSP 入口 (α 漂移无法适应) ②VIB 强制丢包 (32 维挤不下
  联合流形) ③静态 W_mutual (不随目标被试拓扑漂移重估). 本文件三件套松绑,
  协议 = 传导式 LOSO (文献 UDA 标准: 目标无标签可见, 标签绝不进损失):
    A. 可学习频带: 5 个高斯频带滤波器 (中心/宽度可学习), 初始化为标准频带,
       中心夹在 [0.5, 45]Hz, 宽度 softplus 保正 — 尺子可微调, 先验可解释
    B. 瓶颈放松: K=64 (32→64) + KL 权重 warmup 后随训练退火下降 50%
       (传导式下允许保留更多个体差异; 直接迁移时仍可用高 KL)
    C. 目标邻接重估: plv_adj = 0.5·iCOH(源) + 0.5·iCOH(目标无标签) —
       社会拓扑随目标被试更新 (传导式, 无标签使用)
  另含 v8h 已建的: iCOH 耦合 (1s 重叠积分窗, 抗容积传导) / 核实式水循环
  (预测编码, 功能收敛) / 类原型锚定 (仅训练期) / 互助社会.
  传导式损失: CE(源标签) + 0.1·CORAL(融合特征源 vs 目标) — 与 v5c 传导式
  臂同口径 (目标无标签进训练, 标签绝不进损失).

诚实口径:
  - 目标无标签窗口 (含测试窗口) 参与训练 = 传导式协议, 与主表 DAME 34.37
    (直接迁移, 无目标数据) 不同 — 锚点: DeepCORAL 31.42 (主表, 带目标),
    v5c 经典 UDA ≈32 (传导式). 口径差异如实标注.
  - 折内邻接/pair 仅用对应集合 (源集无目标标签; 目标集无任何标签).
  - 默认 30ep (主表 2×), --epochs 可扩 50; 1 种子起步, --seeds 可扩.
  - done 缓存只认名字不认口径 (v5f 教训): --quick 自动加 _quick 后缀.
"""
import argparse, json, math, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as M
import eeg_v5g_pipeline_fix as G5
import eeg_v8h_dame_upgrade as H8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8i-dame-unfreeze] Device: {M.DEVICE}")

K_UNFREEZE = 64        # 瓶颈 32 → 64 (松绑 B)
CORAL_T_W = 0.1        # 传导式目标对齐权重 (v5c 口径)
ADJ_BLEND = 0.5        # 邻接混合: 0.5·源 + 0.5·目标 (松绑 C)
KL_DECAY = 0.5         # KL 退火下限比例 (松绑 B)

# =========================================================================
# A. 可学习频带前端 (高斯频带滤波器, 中心/宽度可学习, 小方差先验)
# =========================================================================
class LearnableBands(nn.Module):
    def __init__(self, bands=M.BANDS, fs=M.FS_TARGET):
        super().__init__()
        self.fs = fs
        self.f_lo, self.f_hi = 0.5, fs / 2 - 1.0
        centers, widths = [], []
        for (lo, hi) in bands.values():
            centers.append((lo + hi) / 2.0)
            widths.append((hi - lo) / 2.0)
        # 反向解出 raw 初值, 使初始滤波器 = 标准频带
        c_scale = 10.0
        t = (torch.tensor(centers) - self.f_lo) / (self.f_hi - self.f_lo)
        self.centers_raw = nn.Parameter(
            c_scale * torch.logit(t.clamp(1e-3, 1 - 1e-3)))
        w_init = torch.tensor(widths) - 0.5
        self.widths_raw = nn.Parameter(
            torch.log(torch.expm1(w_init.clamp(min=1e-3))))

    def centers(self):
        return self.f_lo + torch.sigmoid(self.centers_raw / 10.0) * \
            (self.f_hi - self.f_lo)

    def widths(self):
        return 0.5 + F.softplus(self.widths_raw)

    def filter_masks(self, freqs):
        """freqs: (F,) → masks (n_bands, F) 高斯频带."""
        c = self.centers().unsqueeze(-1)
        w = self.widths().unsqueeze(-1)
        return torch.exp(-((freqs.unsqueeze(0) - c) ** 2) / (2 * w ** 2))

def icoh_coupling_learned(reg, pair_i, pair_j, bands, chunk=64):
    """与 H8.icoh_coupling 同构, 频带掩码改为可学习高斯 (松绑 A)."""
    B, R, T = reg.shape
    P = len(pair_i)
    T_c = T // M.SUB_WIN
    freqs = torch.fft.rfftfreq(T, d=1.0 / M.FS_TARGET).to(reg.device)
    masks = bands.filter_masks(freqs)                     # (F, nfreq)
    icoh_all, pow_all = [], []
    for bi in range(masks.size(0)):
        Xf = torch.fft.rfft(reg, dim=-1)
        xb = torch.fft.irfft(
            Xf * masks[bi].view(*([1] * (Xf.dim() - 1)), -1), n=T, dim=-1)
        xseg = H8._segments_1s(xb, T_c, M.SUB_WIN)
        pw = (xseg ** 2).mean(-1)
        pow_all.append(torch.log(pw + 1e-8))
        X = torch.fft.rfft(xseg, dim=-1)
        pxx = (X.real ** 2 + X.imag ** 2).sum(-1)
        denom = pxx[:, pair_i, :] * pxx[:, pair_j, :]
        cross = X[:, pair_i, :, :] * X[:, pair_j, :, :].conj()
        im_sum = cross.imag.sum(-1)
        icoh_pairs = []
        for c in range(0, P, chunk):
            icoh_pairs.append(
                im_sum[:, c:c + chunk, :] /
                (denom[:, c:c + chunk, :].sqrt() + 1e-8))
        icoh_all.append(torch.cat(icoh_pairs, dim=1))
    return torch.stack(icoh_all, dim=1), torch.stack(pow_all, dim=1)

class RegionCouplingV4(nn.Module):
    """H8.RegionCouplingV3 的可学习频带版 (其余同构)."""

    def __init__(self, groups, D=M.D_MODEL):
        super().__init__()
        self.groups = groups
        self.R = len(groups)
        self.pair_i, self.pair_j = M.make_pairs(self.R)
        P = len(self.pair_i)
        self.bands = LearnableBands()
        self.coup_proj = nn.Sequential(
            nn.Linear(M.N_BANDS * P, D), nn.LayerNorm(D), nn.GELU(),
            nn.Linear(D, D))
        self.pow_proj = nn.Sequential(
            nn.Linear(M.N_BANDS * self.R, M.D_POW), nn.LayerNorm(M.D_POW),
            nn.GELU())
        self.pos_embed = nn.Parameter(torch.randn(1, M.T_COUP, D) * 0.02)

    def forward(self, x):
        B, C, T = x.shape
        reg = torch.stack([x[:, g].mean(1) for g in self.groups], dim=1)
        icoh, logpow = icoh_coupling_learned(reg, self.pair_i, self.pair_j,
                                             self.bands)
        coup_feat = icoh.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)
        pow_feat = logpow.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)
        H_coup = self.coup_proj(coup_feat) + self.pos_embed
        H_pow = self.pow_proj(pow_feat)
        return H_coup, H_pow, icoh, logpow

# =========================================================================
# B+C. 松绑版 DAME (K=64, KL 退火, 目标邻接混合)
# =========================================================================
class DAME_Unfreeze(nn.Module):
    def __init__(self, groups=M.REGION_GROUPS, D=M.D_MODEL, plv_adj=None):
        super().__init__()
        self.groups = groups
        self.R = len(groups)
        self.coupling = RegionCouplingV4(groups, D)
        self.water = H8.WaterCycleV2_Verify(D, K_UNFREEZE,
                                           max_iter=3, verify_iters=2)
        self.mutual = M.MutualSocietyV3(N=self.R, D=D, d_mem=M.D_MEM,
                                        n_communities=4, plv_adj=plv_adj)
        self.mutual._bind_pair_indices(self.coupling.pair_i,
                                       self.coupling.pair_j)
        self.reg_evid = nn.Linear(M.N_BANDS, D)
        self.protos = nn.Parameter(torch.randn(M.N_CLASSES, K_UNFREEZE) * 0.1)
        self.n_terms = 3
        self.proj_pool = nn.Linear(D, D)
        self.proj_z = nn.Linear(K_UNFREEZE, D)
        self.proj_pow = nn.Linear(M.D_POW, D)
        self.proj_w = nn.Linear(D, self.n_terms)
        self.clf = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, M.N_CLASSES))
        self._current_epoch = 0

    def set_epoch(self, epoch, total_epochs=None):
        self._current_epoch = epoch
        progress = min(1.0, epoch / max(M.TEMP_ANNEAL_EPOCHS, 1))
        self.mutual.set_temp(M.TEMP_INIT + (M.TEMP_FINAL - M.TEMP_INIT) * progress)
        if epoch >= 3:
            self.mutual.reassign_communities()

    def kl_weight(self):
        """warmup 后 KL 退火至 KL_DECAY 比例 (松绑 B: 传导式保留个体差异)."""
        if M.KL_WARMUP_EPOCHS <= 0:
            return M.KL_W * KL_DECAY
        warmup = min(1.0, (self._current_epoch + 1) / M.KL_WARMUP_EPOCHS)
        anneal = min(1.0, (self._current_epoch + 1) / 30.0)
        return M.KL_W * warmup * (1.0 - (1.0 - KL_DECAY) * anneal)

    def proto_loss(self, Z, labels):
        z = F.normalize(Z, dim=-1)
        p = F.normalize(self.protos, dim=-1)
        sim = z @ p.T
        pos = sim.gather(1, labels.unsqueeze(1)).mean()
        neg = torch.logsumexp(
            sim + (F.one_hot(labels, M.N_CLASSES).float() * (-1e9)), dim=1).mean()
        return -pos + neg

    def forward(self, X):
        H_coup, H_pow, icoh, logpow = self.coupling(X)
        H_pow_pooled = H_pow.mean(dim=1)
        H_pool = H_coup.mean(dim=1)
        reg_feat = logpow.permute(0, 2, 1, 3).mean(-1)
        H_regions = self.reg_evid(reg_feat)
        Z, A, kl, kl_w, convergence, Z_init, reflux_mag = \
            self.water(H_coup, H_regions)
        O, gates, share_mask, kl_mod, omega = self.mutual(icoh)
        w_soc = F.softmax(self.proj_w(O), dim=-1)
        terms = [self.proj_z(Z), self.proj_pool(H_pool),
                 self.proj_pow(H_pow_pooled)]
        T = torch.stack(terms, dim=1)
        f = (w_soc.unsqueeze(-1) * T).sum(dim=1)
        return {
            "logits": self.clf(f), "kl_loss": kl, "kl_mod": kl_mod,
            "Z_star": Z, "Z_init": Z_init, "O": O, "A": A, "gates": gates,
            "convergence": convergence, "reflux_mag": reflux_mag,
            "plv": icoh, "H_pow": H_pow_pooled, "omega": omega, "f": f,
        }

    def compute_loss(self, out, labels):
        loss = F.cross_entropy(out["logits"], labels, label_smoothing=0.1)
        loss = loss + self.kl_weight() * out["kl_loss"]
        loss = loss + H8.PROT_W * self.proto_loss(out["Z_star"], labels)
        gates = out["gates"]
        loss = loss + M.ORTHO_W * self.mutual.ortho_loss()
        loss = loss + M.MUTUAL_W * self.mutual.mutual_loss()
        loss = loss + M.SPEC_W * self.mutual.specialization_loss(gates)
        loss = loss + M.GATE_ENTROPY_W * self.mutual.gate_entropy_loss(gates)
        return loss

# =========================================================================
# 传导式 LOSO 驱动器 (源标签 + 目标无标签; 标签绝不进损失)
# =========================================================================
def train_epoch_trans(model, Xs, ys, Xt, opt):
    model.train()
    BS = 128                                  # 速度优化: 批大小 64 → 128
    n = Xs.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    steps = max(1, int(np.ceil(n / BS)))
    for i in range(0, n, BS):
        bidx = idx[i:i + BS]
        out_s = model(Xs[bidx])
        loss = model.compute_loss(out_s, ys[bidx])
        # 传导式对齐: 目标无标签批 → CORAL (f 融合特征); 每 2 步一次 (速度优化)
        if i % (2 * BS) == 0:
            tbidx = torch.randint(0, Xt.size(0), (BS // 2,), device=Xt.device)
            out_t = model(Xt[tbidx])
            loss = loss + CORAL_T_W * M.DeepCORAL_Raw.coral_loss(
                out_s["f"][:BS // 2], out_t["f"])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / steps

def run_loso_trans(X, y, subj, seeds, epochs, done, save_fn, verbose=True):
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed); np.random.seed(seed)
        for s in range(Ns):
            key = f"LSOtrans-DAME_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)")
                continue
            t0 = time.time()
            te = subj == s
            Xs_cpu, ys_cpu = X[~te], y[~te]
            Xt_cpu, yt_cpu = X[te], y[te]
            # 逐被试 z (传导式, 无标签; v5g 官方 DE 口径同款做法)
            for arr in (Xs_cpu, Xt_cpu):
                mu = arr.mean(0, keepdims=True)
                sd = arr.std(0, keepdims=True) + 1e-8
                arr.sub_(mu).div_(sd)
            # 松绑 C: 邻接 = 0.5·源 + 0.5·目标 (均无标签依赖)
            adj_s = H8.compute_icoh_adjacency(M.REGION_GROUPS, Xs_cpu)
            adj_t = H8.compute_icoh_adjacency(M.REGION_GROUPS, Xt_cpu)
            plv_adj = ADJ_BLEND * adj_s + (1 - ADJ_BLEND) * adj_t
            Xs = Xs_cpu.to(M.DEVICE)
            Xt = Xt_cpu.to(M.DEVICE)
            ys = ys_cpu.to(M.DEVICE)
            yt = yt_cpu
            model = DAME_Unfreeze(plv_adj=plv_adj).to(M.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)
            for ep in range(epochs):
                model.set_epoch(ep, epochs)
                loss = train_epoch_trans(model, Xs, ys, Xt, opt)
                sched.step()
                if verbose and (ep % 5 == 4 or ep == epochs - 1):
                    acc, _ = M.evaluate(model, Xt_cpu, yt_cpu, is_dame=True)
                    print(f"  [{s + 1}/{Ns}] ep{ep + 1}: loss={loss:.3f} "
                          f"val_acc={acc:.3f} ({time.time() - t0:.0f}s)", flush=True)
            model.mutual.calibrate_omega()
            acc, _ = M.evaluate(model, Xt_cpu, yt_cpu, is_dame=True)
            print(f"  [{s + 1}/{Ns}] seed{seed} acc={acc:.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            save_fn(key, acc)
            # 诊断: 频带漂移 (松绑 A 是否 engage)
            with torch.no_grad():
                c = model.coupling.bands.centers().cpu().tolist()
                w = model.coupling.bands.widths().cpu().tolist()
            print(f"    频带中心: " + " ".join(f"{x:.1f}" for x in c) +
                  f" | 宽度: " + " ".join(f"{x:.1f}" for x in w), flush=True)
            del model, opt
            torch.cuda.empty_cache()

# =========================================================================
# Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=15,
                    help="与主表 DAME 同预算; 可扩 50")
    ap.add_argument("--tag", type=str, default="v8i_dame_unfreeze")
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")

    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")

    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, acc):
        done[key] = float(acc)
        json.dump(done, open(out_path, "w"), indent=2)

    X, y, subj, pair_idx, wid = G5.load_raw_offwin(args.subjects)
    print(f"[Raw-offwin] {X.shape[0]} 窗, classes={dict(Counter(y.tolist()))}")

    run_loso_trans(X, y, subj, seeds, args.epochs, done, save_fn)

    print(f"\n{'=' * 70}\nV8I DAME-UNFREEZE SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"传导式 LOSO, 可学习频带+KL退火+目标邻接, iCOH+核实水循环+原型+社会)\n{'=' * 70}")
    vals = [v for k, v in done.items()
            if k.startswith("LSOtrans-DAME_") and isinstance(v, float)]
    if vals:
        print(f"LSOtrans-DAME   {np.mean(vals) * 100:>6.2f}±"
              f"{np.std(vals, ddof=1) * 100:.2f} (n={len(vals)})")
    else:
        print("(无结果)")
    print("\n锚点 (跨被试 LOSO):")
    print("  主表 DAME 34.37 (直接迁移, 无目标数据) — 本文件为传导式, 口径不同")
    print("  主表 DeepCORAL 31.42 (带目标数据, 传导式)")
    print("  v5c 经典 UDA ≈32 (传导式)")

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "传导式 LOSO (目标无标签可见, 标签绝不进损失), 可学习高斯频带"
                    "(初始化=标准频带), K=64 + KL 退火, 邻接=0.5·源+0.5·目标, "
                    "CORAL 对齐权重 0.1, 逐被试 z (传导式). "
                    "与主表直接迁移 34.37 口径不同, 如实标注.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": {"mean": float(np.mean(vals)) if vals else None,
                   "n_folds": len(vals)},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8i_dame_unfreeze_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8i log] {it_path}")

if __name__ == "__main__":
    main()
