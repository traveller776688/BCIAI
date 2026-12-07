#!/usr/bin/env python3
"""
EEG v8h — DAME 完整升级版 (独立文件, 主文件零改动)
==================================================================================
动机 (2026-08-31 用户指令): 汇总今日全部诊断的修复, 完整版 DAME:
  v8b 管线无罪 / v8c PLV 路径 iid 弱 (42.5) / v8d 朴素 DE+MLP 58.6 为王 /
  v8e 功率 DE 化无效 / v8f DE+水循环垫底 (37.8) → 结构拖累 + PLV 信噪比低.
  升级清单 (与讨论逐项对应):
   ① PLV → iCOH (虚部相干, 逐 0.5s 子窗 FFT 可微): 消灭零滞后容积传导伪耦合,
      保留 Tc=8 时间 token (社会与水循环依赖; 4s 整窗积分会杀死时间结构,
      故不采用 — 方差损失由水循环的核实机制补偿)
   ② 功率支路 DE 化 (log 带功率) 保留
   ③ 核实式降水 (预测编码): 每次回流后 Z 向 12 区预期投影, 区域残差校正 Z;
      收敛判据从几何 cos 改为功能判据"校正量趋于零" (max_iter 封顶)
   ④ 类原型锚定: 4 个可学习类原型, 训练期对比损失拉 Z 向本类/推离他类;
      原型不进推理, 测试无标签使用
   ⑤ 互助社会回归: MutualSocietyV3 原样复用, W_mutual 由 iCOH 邻接初始化,
      融合权重由社会策略调制 (Z/池化/功率三路, 权重训练自决)
   ⑥ 水循环保留 (蒸馏 + KL 信息瓶颈)
   ⑦ 被试对抗: 本文件不写 — 被试内协议下训练样本同被试, 对抗项无意义;
      LOSO 版另行加入 (此处 docstring 留档)
  协议: 默认会话依赖被试内 (每被试 2 训 1 测 × 3 旋转, v5e/v5g W 同折结构,
    锚点 v5e SVC 35.48 / NoPL 37.40 / v5g SVC-Tune-W) — 有真实会话偏移,
    是机制的正确试验场; --protocol T/W 可切 v8b/v8d 擂台.

诚实口径:
  - iCOH 与 PLV 不同度量, 与 v5g DAME-W (PLV 版) 的 Δ 混合了度量+机制两个因素,
    如实标注; 原始窗官方 4s/1s stride, 折内 pair/PLV 邻接仅训练集.
  - 类原型仅训练期正则, 无测试泄漏.
  - done 缓存只认名字不认口径 (v5f 教训): --quick 自动加 _quick 后缀.
"""
import argparse, json, math, os, sys, time, warnings
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import StratifiedKFold, GroupKFold

import eeg_v5_coupling_experiment as M
import eeg_v5g_pipeline_fix as G5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v8h-dame-upgrade] Device: {M.DEVICE}")

I_COH_CHUNK = 64      # 区对分块 (同主文件 plv_coupling chunk)
PROT_W = 0.05         # 类原型对比损失权重

# =========================================================================
# 1. 前端: iCOH 耦合 (虚部相干) + log 功率 — 逐 0.5s 子窗可微
# =========================================================================
def _segments_1s(xb, T_c, sub_win):
    """1s 重叠积分窗 (0.5s hop): 8 段 × 200 点, 末段右对齐 [600:800].
    每估计样本数 2× → 相位估计方差减半; Tc=8 时间结构保留 (方差修复)."""
    B, R, T = xb.shape
    return torch.stack([xb[:, :, min(t * sub_win, T - 2 * sub_win):
                           min(t * sub_win, T - 2 * sub_win) + 2 * sub_win]
                        for t in range(T_c)], dim=2)          # (B,R,Tc,200)

def icoh_coupling(reg, pair_i, pair_j, chunk=I_COH_CHUNK):
    """reg: (B, R, T) → icoh (B, F, P, Tc), logpow (B, F, R, Tc).
    iCOH_c = Σ Im(X_i·conj(X_j)) / sqrt(Σ|X_i|² · Σ|X_j|²) (频带内求和,
    逐 1s 重叠积分窗 rfft). 零滞后相位贡献 Im=0 → 容积传导伪耦合被抑制."""
    B, R, T = reg.shape
    P = len(pair_i)
    T_c = T // M.SUB_WIN
    icoh_all, pow_all = [], []
    for (lo, hi) in M.BANDS.values():
        xb = M.bandpass_fft(reg, lo, hi)                      # (B,R,T)
        xseg = _segments_1s(xb, T_c, M.SUB_WIN)               # (B,R,Tc,200)
        pw = (xseg ** 2).mean(-1)
        pow_all.append(torch.log(pw + 1e-8))                  # DE 化
        X = torch.fft.rfft(xseg, dim=-1)                      # (B,R,Tc,101)
        pxx = (X.real ** 2 + X.imag ** 2).sum(-1)             # (B,R,Tc)
        denom = pxx[:, pair_i, :] * pxx[:, pair_j, :]         # (B,P,Tc)
        cross = X[:, pair_i, :, :] * X[:, pair_j, :, :].conj()  # (B,P,Tc,101)
        im_sum = cross.imag.sum(-1)                           # (B,P,Tc)
        icoh_pairs = []
        for c in range(0, P, chunk):
            icoh_pairs.append(
                im_sum[:, c:c + chunk, :] /
                (denom[:, c:c + chunk, :].sqrt() + 1e-8))
        icoh_all.append(torch.cat(icoh_pairs, dim=1))
    return torch.stack(icoh_all, dim=1), torch.stack(pow_all, dim=1)

class RegionCouplingV3(nn.Module):
    """62ch raw → H_coup (B,Tc,D) [iCOH token] / H_pow (B,Tc,64) [log 功率] /
    icoh (B,F,P,Tc) [供社会/邻接/诊断, 接口形状与主文件 plv 相同]. """

    def __init__(self, groups, D=M.D_MODEL, use_coupling=True):
        super().__init__()
        self.groups = groups
        self.R = len(groups)
        self.use_coupling = use_coupling
        self.pair_i, self.pair_j = M.make_pairs(self.R)
        P = len(self.pair_i)
        d_coup = M.N_BANDS * P if use_coupling else M.N_BANDS * self.R
        self.coup_proj = nn.Sequential(
            nn.Linear(d_coup, D), nn.LayerNorm(D), nn.GELU(), nn.Linear(D, D))
        self.pow_proj = nn.Sequential(
            nn.Linear(M.N_BANDS * self.R, M.D_POW), nn.LayerNorm(M.D_POW), nn.GELU())
        self.pos_embed = nn.Parameter(torch.randn(1, M.T_COUP, D) * 0.02)

    def forward(self, x):
        B, C, T = x.shape
        reg = torch.stack([x[:, g].mean(1) for g in self.groups], dim=1)  # (B,R,T)
        icoh, logpow = icoh_coupling(reg, self.pair_i, self.pair_j)
        coup_feat = icoh.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)     # (B,Tc,F*P)
        pow_feat = logpow.permute(0, 3, 1, 2).reshape(B, M.T_COUP, -1)    # (B,Tc,F*R)
        if self.use_coupling:
            H_coup = self.coup_proj(coup_feat) + self.pos_embed
        else:
            H_coup = self.coup_proj(pow_feat) + self.pos_embed
        H_pow = self.pow_proj(pow_feat)
        return H_coup, H_pow, icoh, logpow

@torch.no_grad()
def compute_icoh_adjacency(groups, X_sub, bs=128, max_win=256):
    """(R,R) iCOH 邻接 (镜像主文件 compute_plv_adjacency, PLV→iCOH)."""
    front = RegionCouplingV3(groups).to(M.DEVICE)
    R = front.R
    adj = torch.zeros(R, R, device=M.DEVICE)
    pi, pj = front.pair_i, front.pair_j
    n = min(X_sub.size(0), max_win)
    for i in range(0, n, bs):
        xb = X_sub[i:i + bs].to(M.DEVICE)
        _, _, icoh, _ = front(xb)
        icoh_mean = icoh.mean(dim=(1, 3))                     # (B, P)
        for k in range(len(pi)):
            adj[pi[k], pj[k]] += icoh_mean[:, k].sum()
    adj = adj + adj.T
    adj /= adj.max().clamp(min=1e-8)
    del front
    torch.cuda.empty_cache()
    return adj.cpu()

# =========================================================================
# 2. 核实式水循环 (预测编码): 回流 + 区域残差校正, 功能收敛判据
# =========================================================================
class WaterCycleV2_Verify(M.WaterCycleV2):
    """forward 复制自主文件并在每次回流后插入核实步:
      Z → w_down → 各区预期; 残差 = 预期 − 各区证据; Z += w_up(残差均值);
      收敛 = 残差能量下降停滞 (功能不动点, 替代几何 cos 判据)."""

    def __init__(self, D=M.D_MODEL, K=M.K_LATENT, max_iter=5,
                 converge_thresh=1e-3, verify_iters=3):
        super().__init__(D, K, max_iter=max_iter, converge_thresh=0.98)
        self.w_down = nn.Linear(K, D)
        self.w_up = nn.Linear(D, K)
        self.verify_scale = nn.Parameter(torch.tensor(0.1))
        self.verify_iters = verify_iters
        self.verify_thresh = converge_thresh

    def verify(self, Z, H_regions):
        """H_regions: (B, R, D) 各区情绪证据 (功率支路聚合)."""
        pred = self.w_down(Z).unsqueeze(1)                    # (B,1,D)
        resid = pred - H_regions                              # (B,R,D)
        energy = resid.pow(2).mean()
        corr = self.w_up(resid.mean(1)) * self.verify_scale   # (B,K)
        return Z + corr, energy

    def forward(self, H_seq, H_regions):
        R_pooled = H_seq.mean(dim=1)
        Z_init, _, _, kl = self.evaporate(R_pooled)
        A, attn = self.precipitate(Z_init, H_seq)
        Z_current = Z_init
        convergence, energies = [], []
        min_iters = 2
        for t in range(self.max_iter):
            Z_new = self.reflux_step(Z_current, R_pooled)
            # ---- 核实步: 各区证据校正精华 (预测编码) ----
            for _ in range(self.verify_iters):
                Z_new, res_energy = self.verify(Z_new, H_regions)
            energies.append(res_energy.item())
            cos_sim = F.cosine_similarity(
                Z_current.flatten(1), Z_new.flatten(1), dim=-1).mean()
            convergence.append(cos_sim.item())
            # 功能判据: 残差能量不再下降 → 各区已核实完毕
            if t >= min_iters and len(energies) >= 2 and \
                    energies[-1] >= energies[-2] - self.verify_thresh:
                break
            Z_current = Z_new
        reflux_mag = (Z_current - Z_init).norm() / (Z_init.norm() + 1e-8)
        kl_weight = torch.exp(self.log_kl_w)
        return Z_current, A, kl, kl_weight, convergence, Z_init, reflux_mag

# =========================================================================
# 3. 完整升级版 DAME (iCOH 前端 + 核实水循环 + 类原型 + 互助社会回归)
# =========================================================================
class DAME_Upgraded(nn.Module):
    def __init__(self, groups=M.REGION_GROUPS, D=M.D_MODEL, plv_adj=None,
                 n_communities=4):
        super().__init__()
        self.groups = groups
        self.R = len(groups)
        self.coupling = RegionCouplingV3(groups, D)
        self.water = WaterCycleV2_Verify(D, M.K_LATENT)
        self.mutual = M.MutualSocietyV3(N=self.R, D=D, d_mem=M.D_MEM,
                                        n_communities=n_communities,
                                        plv_adj=plv_adj)
        self.mutual._bind_pair_indices(self.coupling.pair_i,
                                       self.coupling.pair_j)
        # 各区情绪证据 (核实步输入): 5 维带剖面 → D
        self.reg_evid = nn.Linear(M.N_BANDS, D)
        # 类原型 (训练期锚定, 不进推理标签路径)
        self.protos = nn.Parameter(torch.randn(M.N_CLASSES, M.K_LATENT) * 0.1)
        # 融合: Z / 池化 / 功率 三路, 权重由社会策略调制 (社会回归)
        self.n_terms = 3
        self.proj_pool = nn.Linear(D, D)
        self.proj_z = nn.Linear(M.K_LATENT, D)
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

    def proto_loss(self, Z, labels):
        z = F.normalize(Z, dim=-1)
        p = F.normalize(self.protos, dim=-1)
        sim = z @ p.T                                     # (B, nc)
        pos = sim.gather(1, labels.unsqueeze(1)).mean()
        neg = torch.logsumexp(
            sim + (F.one_hot(labels, M.N_CLASSES).float() * (-1e9)), dim=1).mean()
        return -pos + neg

    def forward(self, X, subject_ids=None):
        H_coup, H_pow, icoh, logpow = self.coupling(X)
        H_pow_pooled = H_pow.mean(dim=1)                  # (B, 64)
        H_pool = H_coup.mean(dim=1)                       # (B, D)
        # 各区情绪证据 (B,R,D): 频带功率 → 逐区投影
        reg_feat = logpow.permute(0, 2, 1, 3).mean(-1)    # (B,R,F)
        H_regions = self.reg_evid(reg_feat)               # (B,R,D)
        Z, A, kl, kl_w, convergence, Z_init, reflux_mag = \
            self.water(H_coup, H_regions)
        O, gates, share_mask, kl_mod, omega = self.mutual(icoh)
        w_soc = F.softmax(self.proj_w(O), dim=-1)         # (B, 3) 社会策略调制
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

    def compute_loss(self, out, labels, y_next=None, plv_next=None):
        loss = F.cross_entropy(out["logits"], labels, label_smoothing=0.1)
        warmup = min(1.0, (self._current_epoch + 1) / max(M.KL_WARMUP_EPOCHS, 1))
        loss = loss + M.KL_W * warmup * out["kl_loss"]
        loss = loss + PROT_W * self.proto_loss(out["Z_star"], labels)
        gates = out["gates"]
        loss = loss + M.ORTHO_W * self.mutual.ortho_loss()
        loss = loss + M.MUTUAL_W * self.mutual.mutual_loss()
        loss = loss + M.SPEC_W * self.mutual.specialization_loss(gates)
        loss = loss + M.GATE_ENTROPY_W * self.mutual.gate_entropy_loss(gates)
        return loss

# =========================================================================
# 4. 训练循环 + 折驱动器
# =========================================================================
def train_epoch(model, X, y, opt):
    model.train()
    n = X.size(0)
    idx = torch.randperm(n)
    tot = 0.0
    for i in range(0, n, M.BATCH_SIZE):
        bidx = idx[i:i + M.BATCH_SIZE]
        out = model(X[bidx])
        loss = model.compute_loss(out, y[bidx])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item()
    return tot / max(1, int(np.ceil(n / M.BATCH_SIZE)))

def train_fold(X_train, y_train, X_test, y_test, plv_adj, epochs, seed, verbose=False):
    torch.manual_seed(seed)
    X_train = X_train.to(M.DEVICE)
    y_train = y_train.to(M.DEVICE)
    model = DAME_Upgraded(plv_adj=plv_adj).to(M.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
    t0 = time.time()
    for ep in range(epochs):
        model.set_epoch(ep, epochs)
        loss = train_epoch(model, X_train, y_train, opt)
        sched.step()
    model.mutual.calibrate_omega()
    acc, _ = M.evaluate(model, X_test, y_test, is_dame=True)
    if verbose:
        print(f"    ep{epochs}: loss={loss:.3f} acc={acc:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    return acc, model

def run_protocol(X, y, subj, pair_idx, wid, seeds, epochs, protocol,
                 done, save_fn, verbose=True):
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        for s in range(Ns):
            sm = (subj == s)
            glob_idx = torch.nonzero(sm).flatten().tolist()
            if protocol == "sess":
                folds = []
                for sess_test in [1, 2, 3]:
                    te = sm & (wid[:, 1] == sess_test)
                    tr = sm & ~te
                    if te.sum() == 0 or tr.sum() == 0:
                        continue
                    folds.append((f"sess{sess_test}",
                                  torch.nonzero(tr).flatten().tolist(),
                                  torch.nonzero(te).flatten().tolist()))
            elif protocol == "T":
                ys_np = y[sm].numpy()
                groups = ((wid[sm][:, 1] - 1) * 24 + wid[sm][:, 2]).numpy()
                splits = list(GroupKFold(n_splits=5).split(ys_np, ys_np, groups))
                folds = [(f"f{fi}", [glob_idx[i] for i in tri],
                          [glob_idx[i] for i in vai])
                         for fi, (tri, vai) in enumerate(splits)]
            else:  # W
                ys_np = y[sm].numpy()
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
                splits = list(skf.split(ys_np, ys_np))
                folds = [(f"f{fi}", [glob_idx[i] for i in tri],
                          [glob_idx[i] for i in vai])
                         for fi, (tri, vai) in enumerate(splits)]
            accs = []
            for fname, trg, vag in folds:
                key = f"{protocol}-DAME_s{s}_{fname}_seed{seed}"
                if key in done:
                    accs.append(done[key]); continue
                X_train, y_train = X[trg], y[trg]
                X_test, y_test = X[vag], y[vag]
                plv_adj = compute_icoh_adjacency(M.REGION_GROUPS, X_train)
                acc, model = train_fold(X_train, y_train, X_test, y_test,
                                        plv_adj, epochs, seed, verbose)
                accs.append(acc)
                save_fn(key, acc)
                if verbose:
                    print(f"  [{protocol}] s{s + 1}/{Ns} {fname} seed{seed} "
                          f"acc={acc:.4f}", flush=True)
                del model
                torch.cuda.empty_cache()
            print(f"  [{protocol}] s{s + 1}/{Ns} seed{seed} "
                  f"mean={np.mean(accs):.4f}", flush=True)

# =========================================================================
# 5. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke test: 2 subjects, 1 seed, 2 epochs (tag 自动加 _quick)")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="sess",
                    help="sess=会话依赖被试内(默认,机制试验场) / T=试次级 / W=窗口级")
    ap.add_argument("--tag", type=str, default="v8h_dame_upgrade")
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs (smoke)")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")
    if args.protocol not in ("sess", "T", "W"):
        raise SystemExit("--protocol 只支持 sess / T / W")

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

    run_protocol(X, y, subj, pair_idx, wid, seeds, args.epochs, args.protocol,
                 done, save_fn)

    print(f"\n{'=' * 70}\nV8H DAME-UPGRADED SUMMARY — {args.tag} "
          f"({args.subjects}subj x {args.seeds}seed x {args.epochs}ep, "
          f"protocol={args.protocol}, iCOH+核实水循环+类原型+互助社会)\n{'=' * 70}")
    prefix = f"{args.protocol}-DAME_"
    vals = [v for k, v in done.items() if k.startswith(prefix) and isinstance(v, float)]
    if vals:
        per_s = []
        for s in range(int(subj.max().item()) + 1):
            a = [v for k, v in done.items()
                 if k.startswith(f"{prefix}s{s}_") and isinstance(v, float)]
            if a:
                per_s.append(np.mean(a))
        print(f"{prefix[:-1]:<14} {np.mean(vals) * 100:>6.2f}±"
              f"{np.std(vals, ddof=1) * 100:.2f} (n={len(vals)})  "
              f"per-subject: " + " ".join(f"{x * 100:4.1f}" for x in per_s))
    else:
        print("(无结果)")
    print("\n锚点 (同协议结构):")
    if args.protocol == "sess":
        print("  v5e 被试内会话依赖: SVC 35.48 / NoPL 37.40 (自算DE, 15ep)")
        print("  v5g SVC-Tune-W / MLP-W (官方DE): 部分运行")
    elif args.protocol == "T":
        print("  v8d: DANN 59.37 / MLP 58.55 / DeepCORAL 58.49 / SVC 54.59 / T-DAME 42.51")
    else:
        print("  v8b W-Fix (SVC, 官方DE): 88.76 / v8c W-DAME 62.99")

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": f"被试内 {args.protocol} (sess=会话依赖 2训1测×3旋转 / "
                    f"T=试次级 GroupKFold / W=窗口级 StratifiedKFold), "
                    f"iCOH 耦合 + log 功率 + 核实式水循环(预测编码, 功能收敛) + "
                    f"类原型锚定(仅训练期) + 互助社会回归(iCOH 邻接初始化), "
                    f"折内 pair/邻接仅训练集. 与主表 LOSO 不配对.",
        "subjects": args.subjects, "seeds": args.seeds, "epochs": args.epochs,
        "models": {"mean": float(np.mean(vals)) if vals else None,
                   "n_folds": len(vals)},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v8h_dame_upgrade_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v8h log] {it_path}")

if __name__ == "__main__":
    main()
