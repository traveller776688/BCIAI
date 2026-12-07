#!/usr/bin/env python3
"""
EEG v9b — 漂移模型主体版: 何凯明漂移框架 × DE-MLP 编码器 (用户 spec 重做)
==================================================================================
用户 spec (2026-09-01 深夜, 纠正 v9 的理解偏差):
  ① 漂移的主体 = 何凯明漂移模型 ("Generative Modeling via Drifting"), 不是
     CNN + 校准小插件;
  ② 两个要对齐的分布 = 源域 ⇄ 目标域 (v9 的 MMD 只对齐了源被试内部, 缺主轴);
  ③ 残差两项 = 全局本征 (z_global, 吸引力) + 被试个体特征 (δ_k, 排斥力),
     即 z(x, k) = z_global(x) + α_k·δ_k, 从纯泛化点 (α=0,δ=0) 出发漂移;
  ④ 同时实现 域泛化 DG (零校准, 全局本征跨被试) 和 域适应 DA (N-shot 校准,
     被试个体特征), 两个数字都要报;
  ⑤ 编码器选型 (用户选定): DE-MLP (310→256→128, v5c build_encoder, 与
     v10h 的 DANN/MLP 完全同款) → 同特征同编码器, 唯一差异 = 漂移两场机制.

机制映射 (忠实何凯明框架的结构类比, 非严格数学等价 — 声明于此):
  吸引场 V+ = 源-目标 MMD 梯度 + 校准任务梯度 (把 z 拉向"对齐且可解码"流形)
  排斥场 V- = 被试中心 mean-shift 互斥 (目标被试适应中心 vs 其他被试全局中心,
     防全部被试塌缩进同一共性 — 用户 spec 的"被试个体特征互斥")
  固定点项  = λ_fp·‖V+ − V-‖² → 两场平衡时该项→0, 适应自熄 (原文 q=p 时 V=0
     的训练自熄结构类比)

归因纪律 (用户"平等设计"指令延伸): drift 的源-目标 MMD 用目标被试**无标签**
  分布 (传导式 — DA 的方法本体), 对照臂全归纳式. 为归因"赢是因为机制还是因为
  用了目标分布", 设 drift-ind 消融臂 (去掉目标 MMD, 吸引场仅剩校准任务梯度).
  与 v10h 完全同折同种子同测试定义 (LOSO 15 折, seed 42; 零校准测试集 = 目标
  被试全部试次, 校准后测试集 = 全试次 − N-shot 校准窗) → 跨文件配对合法,
  可直接引用 v10h 已落盘的 de-full-mlp / dann-de 作对照.

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; t 检验 p 参考.
  硬裁决 (机制必须做加法):
    1. drift vs ce-reg: 校准后 Δ ≥ +1.0 点 (两场机制对已知配方做加法)
    2. drift vs drift-ind: Δ ≥ +1.0 (源-目标对齐主轴有贡献, 归因实锤)
    3. drift vs drift-norepel: Δ ≥ +1.0 (排斥场防塌缩有贡献)
    4. engagement: α_s 终值 > 0.05 的折占比 ≥ 0.5 且 δ 范数 > 0.1
    5. forgetting: finetune-all 源探针 Δ < 0 (灾难遗忘对照)
  缓存纪律 (v5f 教训): 键带 n{subj}, --quick 自动加 _quick 后缀.
"""
import argparse, json, os, sys, time, warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel

import eeg_v5_coupling_experiment as M
import eeg_v5c_classic_uda as C5
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v9b-drift] Device: {M.DEVICE}")

D_DE = 310
D_Z = 128                                  # build_encoder 输出维 (310→256→128)
BS = 128
N_CLS = 4
EPOCHS = 50                                # 阶段一 (与 v10h 同预算)
STEPS = 50                                 # 阶段二全批步数
N_SHOTS = 10                               # 每类校准窗数
LAM_MMD = 0.5                              # 吸引场: 源-目标 MMD 权重
LAM_REPEL = 1.0                            # 排斥场: 被试中心互斥权重
LAM_FP = 0.1                               # 固定点项权重
TAU = 1.0                                  # 排斥场温度
BETA_REG = 1e-3                            # ‖δ‖² 容量上限 (正则, 非排斥场)
LR_P1 = 1e-3
LR_P2 = 1e-3
ARMS = ["noadapt", "ce-reg", "drift", "drift-ind", "drift-norepel",
        "finetune-all"]


# =========================================================================
# 1. 数据 — 整试次 DE 均值 (与 v10h de-full 口径完全一致)
# =========================================================================
def build_de_trials(n_subjects):
    """官方 DE → 每试次全部窗均值 (310 维) + 逐被试 z (v8k 口径).
    → X (B,310), y, subj. 与 v10h build_hometurf 的 Xmean 同源同口径."""
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    keys = np.unique(np.stack([subj, sess, trial], 1), axis=0)
    Xmean, ys, sids = [], [], []
    for k in keys:
        m = (subj == k[0]) & (sess == k[1]) & (trial == k[2])
        Xmean.append(X[m].mean(0).astype(np.float32))
        ys.append(y[m][0])
        sids.append(k[0])
    print(f"[v9b-data] {len(keys)} 试次 | 标签分布 {dict(zip(*np.unique(ys, return_counts=True)))}",
          flush=True)
    return (torch.from_numpy(np.stack(Xmean)), np.array(ys), np.array(sids))


def draw_calibration(y_t, shots, s, seed):
    """目标被试内每类抽 shots 窗. numpy 独立随机源 (与 v9 同款纪律)."""
    rng = np.random.default_rng(1000 + seed * 131 + s * 17)
    picks = []
    for c in range(N_CLS):
        idx_c = torch.nonzero(torch.from_numpy(y_t) == c, as_tuple=False) \
            .flatten().numpy()
        k = min(shots, len(idx_c))
        picks.append(rng.choice(idx_c, size=k, replace=False))
    return np.concatenate(picks) if picks else np.array([], dtype=np.int64)


# =========================================================================
# 2. 漂移网络 — 全局本征 + 被试个体特征
# =========================================================================
class DriftNet(nn.Module):
    """z_global = enc(x) (全局本征, 吸引力作用的流形);
    z(x,k) = z_global + α_k·δ_k(x) (被试个体特征, 排斥力防塌缩).
    δ_k = 每被试小 MLP (随机初始化) — 若 δ 是零初始化直接参数, (α=0,δ=0) 处
    两个方向梯度都是零 = 死鞍点, 机制永远不启动 (2026-09-01 quick 实证);
    随机 MLP 保住了 α=0 起点 (z=z_global 纯泛化点) 且 α 梯度 ≠ 0 可启动."""

    def __init__(self, d_in=D_DE, n_subj=15, hidden=64):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)      # 310→256→128
        self.clf = nn.Sequential(
            nn.LayerNorm(self.fd), nn.Linear(self.fd, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))
        self.subj_nets = nn.ModuleList([
            nn.Sequential(nn.Linear(self.fd, hidden), nn.GELU(),
                          nn.Linear(hidden, self.fd))
            for _ in range(n_subj)])                    # δ_k(x) 被试个体特征
        self.alpha = nn.Parameter(torch.zeros(n_subj))  # α_k 漂移幅度 (零起点)

    def z_global(self, x):
        return self.enc(x)

    def delta_of(self, x, k):
        return self.subj_nets[k](x)

    def z_drift(self, x, k):
        z = self.enc(x)
        return z + self.alpha[k] * self.subj_nets[k](z)

    def logits(self, z):
        return self.clf(z)


def rbf_mmd2(zs, zt, sigma=None):
    """无偏 MMD² (RBF, median sigma). zs/zt: (n,d)/(m,d) z_global 池."""
    n, m = zs.size(0), zt.size(0)
    with torch.no_grad():
        if sigma is None:
            cat = torch.cat([zs, zt], 0)
            pd = torch.pdist(cat, p=2)
            sigma = pd.median().clamp(min=1e-3) if pd.numel() > 0 \
                else torch.tensor(1.0, device=zs.device)
    def K(a, b):
        return torch.exp(-((a.unsqueeze(1) - b.unsqueeze(0))
                           .pow(2).sum(-1)) / (2.0 * sigma ** 2))
    kss, ktt, kst = K(zs, zs), K(zt, zt), K(zs, zt)
    return (kss.sum() - kss.diag().sum()) / max(n * (n - 1), 1) \
        - 2.0 * kst.mean() \
        + (ktt.sum() - ktt.diag().sum()) / max(m * (m - 1), 1)


# =========================================================================
# 3. 阶段一 — 纯域泛化 (吸引场不参与; ≡ v10h de-full-mlp)
# =========================================================================
def train_phase1(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR_P1, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            xb = Xtr[idx[i:i + BS]].to(M.DEVICE)
            yb = ytr[idx[i:i + BS]].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model.logits(model.z_global(xb)), yb,
                                   label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


# =========================================================================
# 4. 阶段二 — 漂移: 吸引场(源-目标MMD+任务梯度) + 排斥场(被试中心互斥) + 固定点
# =========================================================================
@torch.no_grad()
def subject_global_centers(model, Xtr, subj_tr, n_subj):
    """μ_k = 各源被试 z_global 中心 (排斥场参照点, 冻结)."""
    zs = model.z_global(Xtr.to(M.DEVICE))
    out = []
    for k in range(n_subj):
        m = subj_tr == k
        out.append(zs[m].mean(0) if m.any() else torch.zeros(D_Z,
                                                             device=zs.device))
    return torch.stack(out)


def repeller_field(mu_t, centers):
    """V- = 被试中心 mean-shift 互斥: 目标被试适应中心 vs 其他被试全局中心.
    w_k = softmax(−‖μ_t−μ_k‖²/τ) → 远离近邻中心 (防塌缩进共性)."""
    d2 = ((mu_t.unsqueeze(0) - centers).pow(2).sum(-1))
    w = F.softmax(-d2 / TAU, dim=0)
    v = (w.unsqueeze(-1) * (mu_t.unsqueeze(0) - centers)).sum(0)
    return v / (v.norm() + 1e-8), -torch.sum(w * d2)


def adapt_drift(model, arm, k, z_src_pool, Xtgt_unlab, Xcal, ycal, centers,
                steps=STEPS, lr=LR_P2):
    """冻结 enc/clf, 只训 net_k/α_k. arm: drift / drift-ind / drift-norepel /
    ce-reg. 力学 (2026-09-01 修复): MMD 对**目标漂移表示** z_drift 求导 —
    对冻结 z_global 求导无梯度 (enc 冻结无 grad_fn, quick 实证)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in model.subj_nets[k].parameters():
        p.requires_grad = True
    model.alpha.requires_grad = True
    opt = torch.optim.Adam([*model.subj_nets[k].parameters(), model.alpha],
                           lr=lr)
    use_mmd = arm in ("drift", "drift-norepel")
    use_repel = arm in ("drift", "drift-ind")
    use_fp = arm in ("drift", "drift-ind", "drift-norepel")
    diag = {"mmd": 0.0, "fp": 0.0}
    for _ in range(steps):
        z0_c = model.z_global(Xcal).detach()
        d_c = model.subj_nets[k](z0_c)
        zd_c = z0_c + model.alpha[k] * d_c
        ce = F.cross_entropy(model.logits(zd_c), ycal, label_smoothing=0.1)
        loss = ce + BETA_REG * (d_c ** 2).mean()
        if use_mmd or use_repel or use_fp:
            z0_t = model.z_global(Xtgt_unlab).detach()
            d_t = model.subj_nets[k](z0_t)
            zd_t = z0_t + model.alpha[k] * d_t
            g_ce = torch.autograd.grad(ce, zd_c, create_graph=True)[0].mean(0)
            if use_mmd:
                mmd = rbf_mmd2(z_src_pool, zd_t)     # 源池冻结, 目标漂移
                g_mmd = torch.autograd.grad(mmd, zd_t, create_graph=True)[0] \
                    .mean(0)
                diag["mmd"] = float(mmd.item())
                loss = loss + LAM_MMD * mmd
            else:
                g_mmd = torch.zeros_like(g_ce)
            v_plus = -(g_mmd + g_ce)
            v_plus = v_plus / (v_plus.norm() + 1e-8)
            mu_t = zd_t.mean(0)                      # 被试适应中心
            v_minus, repel_pot = repeller_field(mu_t, centers)
            if use_repel:
                loss = loss + LAM_REPEL * repel_pot
            if use_fp:
                fp = ((v_plus - v_minus) ** 2).mean()
                loss = loss + LAM_FP * fp
                diag["fp"] = float(fp.item())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [*model.subj_nets[k].parameters(), model.alpha], 1.0)
        opt.step()
    diag.update({"alpha": float(model.alpha[k].item()),
                 "delta_norm": float(d_c.norm(dim=1).mean().item())})
    return model, diag


def adapt_finetune(model, Xcal, ycal, steps=STEPS, lr=LR_P2):
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        opt.zero_grad()
        loss = F.cross_entropy(model.logits(model.z_global(Xcal)), ycal,
                               label_smoothing=0.1)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()


@torch.no_grad()
def eval_acc(model, X, y, k=None, bs=256):
    preds = []
    for i in range(0, X.size(0), bs):
        xb = X[i:i + bs].to(M.DEVICE)
        z = model.z_drift(xb, k) if k is not None else model.z_global(xb)
        preds.append(model.logits(z).argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 5. LOSO 驱动 — 零校准 (DG) + 校准后 (DA) 双报告
# =========================================================================
def run_loso(X, y, subj, shots, epochs, steps, arms, done, save_fn, tag,
             n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        test_glob = torch.nonzero(torch.from_numpy(tm),
                                  as_tuple=False).flatten()
        calib_loc = draw_calibration(y[tm], shots, s, seed)
        calib_glob = test_glob[calib_loc].tolist()
        test_mask = np.ones(len(y), dtype=bool)
        test_mask[calib_glob] = False
        test_final = np.where(tm & test_mask)[0]

        Xsrc = X[~tm].to(M.DEVICE)
        ysrc = torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        subj_src = subj[~tm]
        Xtgt_unlab = X[test_final].to(M.DEVICE)      # 目标无标签 (传导式对齐池)
        Xcal = X[calib_glob].to(M.DEVICE)
        ycal = torch.from_numpy(y[calib_glob]).long().to(M.DEVICE)
        Xtest = X[test_final]
        ytest = y[test_final]
        Xtest_full = X[tm]                           # 零校准测试集 = v10h 定义
        ytest_full = y[tm]
        probe_glob = np.where(subj == (s + 1) % Ns)[0]
        Xprobe, yprobe = X[probe_glob], y[probe_glob]

        missing = [a for a in arms
                   if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                   not in done]
        if not missing:
            print(f"  [skip] n{n_subjects} s{s} (all arms done)", flush=True)
            continue

        # 阶段一 (全臂共享) — 纯 DG 主干
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = DriftNet(n_subj=n_subjects).to(M.DEVICE)
        train_phase1(model, Xsrc, ysrc, epochs, seed)
        centers = subject_global_centers(model, Xsrc, subj_src, n_subjects)
        with torch.no_grad():
            z_src_pool = model.z_global(Xsrc)   # 源池冻结 (MMD 参照分布)
        zs_acc = eval_acc(model, Xtest_full, ytest_full)   # 零校准 = DG 数字
        src_before = eval_acc(model, Xprobe, yprobe)
        print(f"  [fold] n{n_subjects} s{s}: zero-shot={zs_acc * 100:.1f}% "
              f"calib={len(calib_glob)} test={len(test_final)}", flush=True)

        for arm in missing:
            key = f"{tag}_{arm}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
            torch.manual_seed(seed * 100 + ARMS.index(arm))
            t0 = time.time()
            entry = {"zero_shot": zs_acc, "src_before": src_before}
            if arm == "noadapt":
                acc = zs_acc
                entry.update(acc=zs_acc, alpha=0.0, delta_norm=0.0)
            elif arm in ("ce-reg", "drift", "drift-ind", "drift-norepel"):
                model, diag = adapt_drift(model, arm, s, z_src_pool,
                                          Xtgt_unlab, Xcal, ycal, centers,
                                          steps)
                acc = eval_acc(model, Xtest, ytest, k=s)    # 校准后 = DA 数字
                entry.update(acc=acc, alpha=diag["alpha"],
                             delta_norm=diag["delta_norm"],
                             mmd=diag["mmd"], fp=diag["fp"])
            elif arm == "finetune-all":
                adapt_finetune(model, Xcal, ycal, steps)
                acc = eval_acc(model, Xtest, ytest)
                src_after = eval_acc(model, Xprobe, yprobe)
                entry.update(acc=acc, src_after=src_after,
                             alpha=0.0, delta_norm=0.0)
            if arm != "finetune-all":
                src_after = eval_acc(model, Xprobe, yprobe)
                entry["src_after"] = src_after
            save_fn(key, entry)
            print(f"    [{arm:<14}] acc={acc * 100:.2f}% "
                  f"α={entry['alpha']:+.3f} ‖δ‖={entry['delta_norm']:.3f} "
                  f"mmd={entry.get('mmd', 0):.4f} fp={entry.get('fp', 0):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)
            # 每被试的 net_k 只在本折被训练 (LOSO 各折目标被试互不重叠),
            # 无需重置; 各臂均从同一 α=0 纯泛化点出发
        del model
        torch.cuda.empty_cache()


# =========================================================================
# 6. 汇总 — 配对 Δ + 机制 engage + 归因裁决
# =========================================================================
def load_v10h_ref(n_subj):
    fname = ("eeg_v10h_dame_de_quick_results.json" if n_subj < 15
             else "eeg_v10h_dame_de_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print("  [ref] v10h 结果不存在 — 对照引用跳过", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)
    for k, v in d.items():
        if not (isinstance(k, str) and k.startswith(("de-full-mlp|", "dann-de|"))
                and isinstance(v, dict) and "acc" in v):
            continue
        arm, _, proto, cfg = k.split("|")
        if proto == "LOSO":
            ref[arm][cfg] = v["acc"]
    print(f"  [ref] v10h 对照载入: "
          f"{', '.join(f'{a}:{len(c)}折' for a, c in ref.items())}", flush=True)
    return ref


def summarize(done, tag, arms, n_subjects, shots, v10h_ref):
    from scipy.stats import ttest_rel
    stats = {}
    for arm in arms:
        entries = [v for k, v in done.items()
                   if k.startswith(f"{tag}_{arm}_n{n_subjects}_")
                   and isinstance(v, dict)]
        if not entries:
            continue
        accs = [e["acc"] for e in entries]
        stats[arm] = dict(mean=float(np.mean(accs)),
                          std=float(np.std(accs, ddof=1)) if len(accs) > 1
                          else 0.0, n=len(accs), entries=entries)
    print(f"\n{'=' * 80}\nV9B DRIFT SUMMARY — {tag} "
          f"({n_subjects}subj x {shots}shot, LOSO)\n{'=' * 80}")
    print(f"  {'零校准(DG) 全局本征:':<24}"
          f"{np.mean([e['zero_shot'] for e in stats['noadapt']['entries']]) * 100:6.2f}%")
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        print(f"  {arm:<14} 校准后(DA) {s['mean'] * 100:6.2f}±{s['std'] * 100:.2f}"
              f" (n={s['n']})")
    for arm, cfg_acc in v10h_ref.items():
        name = {"de-full-mlp": "de-full-mlp(v10h)", "dann-de": "DANN(v10h,归纳式)"}[arm]
        print(f"  {name:<14} {'':8}{np.mean(list(cfg_acc.values())) * 100:6.2f}"
              f" (n={len(cfg_acc)}, v10h 同折引用)")
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; p 参考) ---", flush=True)
    base = stats.get("noadapt", {}).get("entries", [])
    ce_reg = stats.get("ce-reg", {}).get("entries", [])
    drift = stats.get("drift", {}).get("entries", [])
    drift_ind = stats.get("drift-ind", {}).get("entries", [])
    drift_nr = stats.get("drift-norepel", {}).get("entries", [])
    ft = stats.get("finetune-all", {}).get("entries", [])

    def paired(a, b):
        c = min(len(a), len(b))
        d = np.mean(np.array([x["acc"] for x in a[:c]])
                    - np.array([x["acc"] for x in b[:c]])) * 100
        _, p = ttest_rel([x["acc"] for x in a[:c]], [x["acc"] for x in b[:c]]) \
            if c > 1 else (None, float("nan"))
        return d, p

    verdicts = {}
    if drift and ce_reg:
        d, p = paired(drift, ce_reg)
        verdicts["drift>ce-reg"] = d >= 1.0
        print(f"  drift vs ce-reg: Δ={d:+.2f} (p={p:.3f}) "
              f"[两场机制对已知配方做加法]", flush=True)
    if drift and drift_ind:
        d, p = paired(drift, drift_ind)
        verdicts["drift>ind"] = d >= 1.0
        print(f"  drift vs drift-ind: Δ={d:+.2f} (p={p:.3f}) "
              f"[源-目标对齐主轴归因]", flush=True)
    if drift and drift_nr:
        d, p = paired(drift, drift_nr)
        verdicts["drift>norepel"] = d >= 1.0
        print(f"  drift vs drift-norepel: Δ={d:+.2f} (p={p:.3f}) "
              f"[排斥场防塌缩归因]", flush=True)
    if drift and base:
        d, p = paired(drift, base)
        print(f"  drift vs noadapt(零校准): Δ={d:+.2f} (p={p:.3f}) "
              f"[漂移对纯 DG 的净加法]", flush=True)
    if ft:
        d, p = paired(ft, base)
        print(f"  finetune-all vs noadapt: Δ={d:+.2f} (p={p:.3f}) "
              f"[全参微调对照]", flush=True)
    engage = float(np.mean([e["alpha"] > 0.05 and e["delta_norm"] > 0.1
                            for e in drift])) if drift else 0.0
    dnorm = float(np.mean([e["delta_norm"] for e in drift])) if drift else 0.0
    fp_last = float(np.mean([e["fp"] for e in drift])) if drift else 0.0
    ft_src = float(np.mean([e["src_after"] - e["src_before"] for e in ft])) * 100 \
        if ft else 0.0
    verdicts["engage"] = engage >= 0.5
    verdicts["forgetting"] = ft_src < 0.0
    print(f"\n机制诊断: α engage={engage:.2f} (‖δ‖={dnorm:.3f}) | "
          f"固定点终值 fp={fp_last:.4f} | ft 源探针 Δ={ft_src:+.2f}pt")
    verdict = "PASS" if all(verdicts.values()) else "FAIL"
    print(f"硬裁决: {verdict}  " +
          " ".join(f"{k}={'✓' if v else '✗'}" for k, v in verdicts.items()))
    with open(os.path.join(M.RESULTS_DIR, "v9b_drift_iterations.jsonl"),
              "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects, "shots": shots,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
            "verdicts": verdicts, "engage": engage, "delta_norm": dnorm,
            "fp_last": fp_last, "ft_src_delta_pt": ft_src,
            "verdict": verdict,
        }, ensure_ascii=False) + "\n")
    print("[iter log] v9b_drift_iterations.jsonl")


# =========================================================================
# 7. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 被试, 1 种子, 2 epochs, 5 shots, 20 steps")
    ap.add_argument("--fast", type=int, default=0, help="前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--n-shots", type=int, default=N_SHOTS)
    ap.add_argument("--adapt-steps", type=int, default=STEPS)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v9b_drift")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.n_shots, args.adapt_steps = 5, 20
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs, 5 shots, 20 steps")
    if args.fast:
        args.subjects = args.fast
        print(f"[FAST MODE] {args.fast} subjects (iteration)")
    seeds = M.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    models = args.models.split(",") if args.models else ARMS
    unknown = [m for m in models if m not in ARMS]
    if unknown:
        raise SystemExit(f"未知臂: {unknown} (可选 {ARMS})")

    X, y, subj = build_de_trials(args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    v10h_ref = load_v10h_ref(args.subjects)
    for seed in seeds:
        run_loso(X, y, subj, args.n_shots, args.epochs, args.adapt_steps,
                 models, done, save_fn, args.tag, args.subjects, seed)
    summarize(done, args.tag, models, args.subjects, args.n_shots, v10h_ref)


if __name__ == "__main__":
    main()
