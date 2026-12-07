#!/usr/bin/env python3
"""
EEG v9 — Drift-DG/DA: 漂移模型(吸引/排斥两场)启发的域泛化-适应统一框架 (新文件)
==================================================================================
动机 (2026-08-31 用户指令): 把 He 团队漂移模型 "Generative Modeling via Drifting"
  (arXiv:2602.04770) 的吸引场/排斥场结构迁移到 BCI 跨被试问题:
  - 吸引场 (V+): 阶段一 MMD 对齐多源域表征 (泛化); 阶段二任务梯度场把表征拉向
    "可正确解码流形" (适应).
  - 排斥场 (V-): 阶段二目标被试试次之间的 mean-shift 互斥 — 原文防模式塌缩的
    忠实对应物 (q 样本互推), 此处防适应表征塌缩到类质心/过拟合校准试次.
    注意: β‖δ‖² 只是容量上限 (正则), 不是排斥场.
  - 平衡条件: 固定点项 ‖V+ − V-‖² → 两场平衡时该项趋于零, 适应在此意义上自熄
    (结构类比原文 q=p 时 V=0 的训练自熄, 非严格反称性等价 — 声明于此).
  - 残差结构: z_final = z_shared + α·δ; 阶段二冻结主干 E_shared 与解码器 D,
    只训每被试残差 E_ind^(k) + 标量 α (初始化 0, 从纯泛化点出发漂移).

框架 vs 已知配方的定位 (诚实口径):
  - 冻结主干 + 小残差适配 = LoRA/Adapter 已知配方. 本文件的贡献假设 = 两场机制
    (任务梯度吸引 + 试次互斥 + 固定点平衡) 在同等预算下优于普通 CE+L2 微调 —
    所以 ce-reg (CE+L2) 与 lora (LoRA 基线) 都是对照臂, 不是新方法组成部分.
  - 与主表不可比声明: 主干 = 紧凑 CNN (主文件 DeepCORAL 同族特征网), 非
    DAME-C5 — 数字与主表 34.37 不可比. 本文件可比性唯一来源 = 各臂共享同一
    阶段一主干、同折同种子同校准切分同测试集 (配对 Δ).
  - 原文短板警惕: 漂移模型依赖预训练特征编码器 (本框架对应 = 阶段一预训练主干,
    这是 DG→DA 设定本身的常态, 不算额外作弊); 与已有方法关系需由对照臂回答.

协议 (诚实口径):
  - LOSO 折叠/种子与主表一致 (同一被试划分). 测试集 = 目标被试全部窗口
    **减去 N-shot 校准窗口** (BCI 校准协议: 校准窗训练、其余窗测试; 与主表
    测试集定义的偏差声明于此). n_shots=0 时测试集 = 主表定义.
  - 校准切分在 (折, 种子, shots) 上只抽一次, 全部臂共享 (配对 Δ 前提).
  - 标签只进阶段二监督适应损失 — 校准适应本来就是监督 DA 协议, 与 v5b/v5c
    传导式 UDA 的 "标签绝不进损失" 口径互不冲突 (本文件不声称 UDA).
  - 阶段一: 标签只来自源被试 (LOSO 标准).

臂 (全部共享同一阶段一主干, 只差阶段二):
  noadapt         δ≡0, α≡0 — 纯域泛化下界 (本文件配对基线)
  ce-noreg        冻结主干+D, CE 训 E_ind+α (无正则)
  ce-reg          CE + β‖δ‖² (已知配方对照 = 旧设计"把 L2 当排斥")
  drift           CE + λfp·‖V+−V-‖² + β‖δ‖² (完整两场+固定点, α 可学习)
  drift-norepel   CE + λfp·‖V+‖² + β‖δ‖² (消融: 去排斥场 — 两场叙事的命门)
  drift-fixalpha  drift 但 α≡1 固定 (消融: 可学习 α 的贡献)
  lora            冻结主干, LoRA(r) 挂 z_proj/D 线性层, CE (外部强基线)
  finetune-all    全参数微调 (灾难遗忘对照: 源探针 Δ 必须为负)

遗忘探针: 每折阶段二前后各评一次源被试 (s+1)%N 的窗口. 冻结臂前后必相等
  (兼校验冻结纪律, 防意外 unfreeze bug); finetune-all 必掉.

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先于 ±0.5 名义
  标注; 配对 t 检验 p 作参考 (折×种子对不独立, 仅参考); 无论符号一律如实落盘
  results/v9_drift_iterations.jsonl. 硬裁决 (机制必须做加法, v5d 阈值教训):
    1. drift vs ce-reg 配对 Δ ≥ +1.0 点 → 两场机制对已知配方做加法
    2. engagement: drift 臂 α 终值 >0.05 的折占比 ≥ 0.5 (残差机制激活)
    3. forgetting: finetune-all 源探针 Δ < 0 且冻结臂 ≈ 0 (主从结构防遗忘)

缓存纪律 (v5f 教训): 键永远带 n{subj} — 2 被试 smoke 不会冒充同折全量;
  --quick 自动给 tag 加 _quick 后缀, 与全量结果隔离.
"""
import copy, json, math, os, random, sys, time, warnings
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import eeg_v5_coupling_experiment as M

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v9-drift] Device: {M.DEVICE}")

# =========================================================================
# 常数
# =========================================================================
D_Z = 256            # 共享表征维度 (两场作用的空间)
N_CLASSES = 4
LR_STAGE1 = 2e-4     # 与主表同预算
EPOCHS_STAGE1 = 15
BS = 64
LAM_MMD = 0.5        # 吸引场强度 (与主表 DeepCORAL 的 CORAL 权重 0.5 同调参预算)
RESID_HIDDEN = 64    # E_ind 隐层维度 (参数量 ≈ 主干 1/9, 运行时打印实测值)
BETA_REG = 1e-3      # β‖δ‖² 容量上限 (正则, 不是排斥场!)
LAM_FP = 0.1         # 固定点项权重
LAM_REPEL = 1.0      # 排斥场在场空间内的相对强度
TAU_REPEL = 1.0      # mean-shift 互斥温度
LR_STAGE2 = 1e-3
STEPS_STAGE2 = 50    # 阶段二更新步数 (全批 GD, 校准窗 ≤ 40)
N_SHOTS = 10         # 每类校准窗数
LORA_R = 8
ARMS = ["noadapt", "ce-noreg", "ce-reg", "drift", "drift-norepel",
        "drift-fixalpha", "lora", "finetune-all"]


# =========================================================================
# 1. 主干 E_shared + D — 紧凑 CNN (主文件 DeepCORAL 同族) → z (D_Z) → 4类
# =========================================================================
class SharedBackbone(nn.Module):
    """forward 返回 dict{logits, z, f}. z = 共享表征 (两场作用空间),
    f = 卷积特征 (诊断/未来把残差挂这里用)."""

    def __init__(self, D_z=D_Z):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Conv2d(1, 32, (1, 33), padding=(0, 16)), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 64, (1, 33), padding=(0, 16)), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 8)))
        with torch.no_grad():
            fd = self.feature(torch.zeros(1, 1, 62, M.WINDOW_SAMPLES)).numel()
        self.fd = fd
        self.z_proj = nn.Sequential(
            nn.Linear(fd, D_z), nn.LayerNorm(D_z), nn.GELU(), nn.Linear(D_z, D_z))
        self.clf = nn.Sequential(
            nn.LayerNorm(D_z), nn.Linear(D_z, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLASSES))

    def forward(self, x):
        f = self.feature(x.unsqueeze(1)).flatten(1)
        z = self.z_proj(f)
        return {"logits": self.clf(z), "z": z, "f": f}

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


# =========================================================================
# 2. 阶段一损失: 吸引场 = CE + MMD 跨源域对齐
# =========================================================================
def rbf_kernel(a, b, sigma):
    d2 = (a.unsqueeze(1) - b.unsqueeze(0)).pow(2).sum(-1)
    return torch.exp(-d2 / (2.0 * sigma ** 2))


def mmd2_subject_pairs(z, sids):
    """无偏 MMD² 对 batch 内出现的被试对求平均 (吸引场). 单被试 batch 返回标量0."""
    uniq = torch.unique(sids)
    if uniq.numel() < 2:
        return torch.tensor(0.0, device=z.device)
    with torch.no_grad():
        pd = torch.pdist(z.detach(), p=2)
        sigma = pd.median().clamp(min=1e-3) if pd.numel() > 0 \
            else torch.tensor(1.0, device=z.device)
    total, pairs = 0.0, 0
    for i in range(uniq.numel()):
        for j in range(i + 1, uniq.numel()):
            zi, zj = z[sids == uniq[i]], z[sids == uniq[j]]
            n, m = zi.size(0), zj.size(0)
            if n < 2 or m < 2:
                continue
            kxx, kyy, kxy = rbf_kernel(zi, zi, sigma), rbf_kernel(zj, zj, sigma), \
                rbf_kernel(zi, zj, sigma)
            mmd2 = (kxx.sum() - kxx.diag().sum()) / (n * (n - 1)) \
                - 2.0 * kxy.mean() \
                + (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
            total += mmd2
            pairs += 1
    return total / max(pairs, 1)


def train_stage1(model, X, y, subj, epochs, mmd_w, bs=BS, verbose=True):
    """阶段一 (吸引场): CE + λ·MMD 跨源域对齐. 残差不参与此阶段."""
    opt = torch.optim.AdamW(model.parameters(), lr=LR_STAGE1, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2)
    model.train()
    n = X.size(0)
    t0 = time.time()
    for ep in range(epochs):
        try:  # 看门狗心跳 (主文件同款, 防 GPU 挂起)
            import faulthandler as _fh
            _fh.cancel_dump_traceback_later()
            _fh.dump_traceback_later(600, exit=True)
        except Exception:
            pass
        idx = torch.randperm(n)
        tl, nb, mmd_avg = 0.0, 0, 0.0
        for i in range(0, n, bs):
            bidx = idx[i:i + bs]
            xb = X[bidx].to(M.DEVICE)
            yb = y[bidx].to(M.DEVICE)
            sb = subj[bidx].to(M.DEVICE)
            out = model(xb)
            loss = F.cross_entropy(out["logits"], yb, label_smoothing=0.1)
            if mmd_w > 0:
                mmd = mmd2_subject_pairs(out["z"], sb)
                loss = loss + mmd_w * mmd
                mmd_avg += mmd.item()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tl += loss.item()
            nb += 1
        sched.step()
        if verbose and (ep % 5 == 4 or ep == epochs - 1):
            print(f"      [stage1] ep{ep + 1}: loss={tl / max(nb, 1):.3f} "
                  f"mmd={mmd_avg / max(nb, 1):.4f} ({time.time() - t0:.0f}s)",
                  flush=True)


# =========================================================================
# 3. 阶段二组件: 残差适配器 + 两场 + 固定点项
# =========================================================================
class ResidualAdapter(nn.Module):
    """E_ind^(k): 每被试残差编码器 z → δ. α 可学习, 初始化 0 (从纯泛化点漂移).
    fix_alpha=True → α≡1 (消融臂 drift-fixalpha)."""

    def __init__(self, D_z=D_Z, hidden=RESID_HIDDEN, fix_alpha=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_z, hidden), nn.GELU(), nn.Linear(hidden, D_z))
        self.fix_alpha = fix_alpha
        self.alpha = None if fix_alpha else nn.Parameter(torch.zeros(()))
        self._last_alpha = 0.0
        self._last_dnorm = 0.0

    def forward(self, z):
        d = self.net(z)
        a = 1.0 if self.fix_alpha else self.alpha
        return z + a * d, d


def attractor_field(ce_loss, z):
    """V+ = −∇_z CE (单位化) — 把表征拉向可正确解码流形.
    create_graph=True → 固定点项梯度可穿过场回到 δ/α (双重反传, 小批开销可忽略)."""
    g = torch.autograd.grad(ce_loss, z, create_graph=True)[0]
    return -g / (g.norm(dim=1, keepdim=True) + 1e-8)


def repeller_field(z, tau=TAU_REPEL):
    """V− = mean-shift 互斥 (原文防模式塌缩的忠实对应物): 近邻试次互相推开.
    p_ij = softmax(−‖z_i−z_j‖²/τ), 去自项; 单位化后与 V+ 同尺度."""
    B = z.size(0)
    d2 = (z.unsqueeze(1) - z.unsqueeze(0)).pow(2).sum(-1)          # (B,B)
    w = F.softmax(-d2 / tau, dim=1)
    w = w * (1.0 - torch.eye(B, device=z.device))
    V = (w.unsqueeze(-1) * (z.unsqueeze(1) - z.unsqueeze(0))).sum(1)  # (B,D)
    return V / V.norm(dim=1, keepdim=True).clamp(min=1e-8)


def adapt_residual(model, arm, calib_idx, X, y, steps=STEPS_STAGE2,
                   lr=LR_STAGE2):
    """冻结主干+D, 训 E_ind + α. arm 控制损失组合 (见文件头臂表).
    固定点项: λfp·‖V+ − λr·V-‖² — 两场平衡时该项→0, 适应自熄 (结构类比,
    非严格等价; 保留 CE 主项保证解码质量)."""
    model.eval()  # 关 Dropout: 吸引场/解码路径确定性; 残差网络无 BN/Dropout
    adapter = ResidualAdapter(D_Z, RESID_HIDDEN,
                              fix_alpha=(arm == "drift-fixalpha")).to(M.DEVICE)
    opt = torch.optim.AdamW(adapter.parameters(), lr=lr)
    xb = X[calib_idx].to(M.DEVICE)
    yb = y[calib_idx].to(M.DEVICE)
    use_fp = arm in ("drift", "drift-norepel", "drift-fixalpha")
    use_repel = arm in ("drift", "drift-fixalpha")
    for _ in range(steps):
        with torch.no_grad():
            z_sh = model(xb)["z"]
        zf, d = adapter(z_sh)
        ce = F.cross_entropy(model.clf(zf), yb, label_smoothing=0.1)
        loss = ce + BETA_REG * (d ** 2).mean()
        if use_fp:
            vp = attractor_field(ce, zf)
            vr = repeller_field(zf) if use_repel else torch.zeros_like(zf)
            loss = loss + LAM_FP * ((vp - LAM_REPEL * vr) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        opt.step()
    with torch.no_grad():
        _, d = adapter(model(xb)["z"])
        adapter._last_alpha = float(adapter.alpha) if adapter.alpha is not None else 1.0
        adapter._last_dnorm = float(d.norm(dim=1).mean())
    return adapter


# =========================================================================
# 4. 阶段二对照臂: LoRA (已知配方基线) / 全参微调 (遗忘对照)
# =========================================================================
class LoRALinear(nn.Module):
    """冻结 W/b, 只训 A(out×r), B(r×in): y = Wx + b + s·A(Bx).
    初始化 B=0 → 起始与基座逐位一致."""

    def __init__(self, lin, r=LORA_R, s=1.0):
        super().__init__()
        out_d, in_d = lin.weight.shape
        self.r = min(r, out_d, in_d)
        self.W = lin.weight.detach()          # 冻结引用, 非参数
        self.b = lin.bias.detach() if lin.bias is not None else None
        self.A = nn.Parameter(torch.randn(out_d, self.r) * 0.02)
        self.B = nn.Parameter(torch.zeros(self.r, in_d))
        self.s = s

    def forward(self, x):
        base = F.linear(x, self.W, self.b)
        return base + self.s * (x @ self.B.T @ self.A.T)


def make_lora_model(model, r=LORA_R):
    """深拷贝主干, 在 z_proj 两个线性层与 clf 第一个线性层挂 LoRA
    (clf 输出层 128×4 秩不足, 不挂). 除 LoRA 参数外全部冻结."""
    m2 = copy.deepcopy(model)
    zl = m2.z_proj
    m2.z_proj = nn.Sequential(LoRALinear(zl[0], r), zl[1], zl[2], LoRALinear(zl[3], r))
    cl = m2.clf
    m2.clf = nn.Sequential(cl[0], LoRALinear(cl[1], r), cl[2], cl[3], cl[4])
    for p in m2.parameters():
        p.requires_grad = False
    for mod in m2.modules():
        if isinstance(mod, LoRALinear):
            mod.A.requires_grad = True
            mod.B.requires_grad = True
    return m2


def adapt_lora(model, calib_idx, X, y, steps=STEPS_STAGE2, lr=LR_STAGE2, r=LORA_R):
    m2 = make_lora_model(model, r).to(M.DEVICE)
    m2.eval()
    opt = torch.optim.AdamW([p for p in m2.parameters() if p.requires_grad], lr=lr)
    xb = X[calib_idx].to(M.DEVICE)
    yb = y[calib_idx].to(M.DEVICE)
    for _ in range(steps):
        loss = F.cross_entropy(m2(xb)["logits"], yb, label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt.step()
    return m2


def adapt_finetune(model, calib_idx, X, y, steps=STEPS_STAGE2, lr=LR_STAGE2):
    m2 = copy.deepcopy(model).to(M.DEVICE)
    m2.train()
    opt = torch.optim.AdamW(m2.parameters(), lr=lr)
    xb = X[calib_idx].to(M.DEVICE)
    yb = y[calib_idx].to(M.DEVICE)
    for _ in range(steps):
        loss = F.cross_entropy(m2(xb)["logits"], yb, label_smoothing=0.1)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m2.parameters(), 1.0)
        opt.step()
    return m2


# =========================================================================
# 5. 评估
# =========================================================================
@torch.no_grad()
def eval_logits(fn, X, y, bs=64):
    """fn: xb -> logits tensor. 返回 (acc, pred).
    bs=64: 全分辨率卷积在 bs=256 时激活值 ~5GB 逼近 8GB 显存换页危险区
    (2026-09-01 GPU 挂起审查修复, 与本机 TSception 崩溃同族)."""
    preds = []
    for i in range(0, X.size(0), bs):
        preds.append(fn(X[i:i + bs].to(M.DEVICE)).argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean()), pred


# =========================================================================
# 6. 校准切分 — (折, 种子, shots) 只抽一次, 全臂共享 (配对 Δ 前提)
# =========================================================================
def draw_calibration(y_t, shots, s, seed):
    """在目标被试内每类抽 shots 窗. 独立于 torch 随机源 (numpy 固定种子),
    保证同折同种子下所有臂拿到同一校准集."""
    rng = np.random.default_rng(1000 + seed * 131 + s * 17)
    picks = []
    for c in range(N_CLASSES):
        idx_c = torch.nonzero(y_t == c, as_tuple=False).flatten().numpy()
        k = min(shots, len(idx_c))
        picks.append(rng.choice(idx_c, size=k, replace=False))
    return np.concatenate(picks) if picks else np.array([], dtype=np.int64)


# =========================================================================
# 7. LOSO 驱动 — 阶段一全臂共享, 阶段二按臂分叉
# =========================================================================
def drift_loso(X, y, subj, seeds, epochs, shots, steps, arms, done, save_fn,
               tag, n_subjects, mmd_w):
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        for s in range(Ns):
            tm = subj == s
            test_glob = torch.nonzero(tm, as_tuple=False).flatten()
            calib_loc = draw_calibration(y[tm], shots, s, seed)
            calib_glob = test_glob[calib_loc].tolist()
            test_mask = torch.ones_like(tm)
            test_mask[calib_glob] = False
            test_glob_final = torch.nonzero(test_mask & tm, as_tuple=False).flatten()
            X_train, y_train, subj_train = X[~tm], y[~tm], subj[~tm]
            X_test, y_test = X[test_glob_final], y[test_glob_final]
            probe_glob = torch.nonzero(subj == (s + 1) % Ns, as_tuple=False).flatten()
            X_probe, y_probe = X[probe_glob], y[probe_glob]

            missing = [a for a in arms
                       if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                       not in done]
            if not missing:
                print(f"  [skip] n{n_subjects} s{s} seed{seed} (all arms done)")
                continue

            # ---- 阶段一 (全臂共享同一主干) ----
            model = SharedBackbone().to(M.DEVICE)
            train_stage1(model, X_train, y_train, subj_train, epochs, mmd_w)
            model.eval()
            n_backbone = model.n_params()
            src_before, _ = eval_logits(
                lambda xb, m=model: m(xb)["logits"], X_probe, y_probe)
            print(f"  [fold] n{n_subjects} s{s} seed{seed}: "
                  f"src_probe={src_before:.4f} calib={len(calib_glob)} "
                  f"test={X_test.size(0)} backbone={n_backbone}params", flush=True)

            # ---- 阶段二 ----
            for arm in missing:
                key = f"{tag}_{arm}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                torch.manual_seed(seed * 100 + ARMS.index(arm))
                t0 = time.time()
                entry = {"src_before": src_before, "src_after": src_before,
                         "n_backbone": n_backbone}
                if arm == "noadapt":
                    acc, _ = eval_logits(
                        lambda xb, m=model: m(xb)["logits"], X_test, y_test)
                    entry.update(acc=acc, alpha=0.0, delta_norm=0.0, n_adapt=0)
                elif arm in ("ce-noreg", "ce-reg", "drift", "drift-norepel",
                             "drift-fixalpha"):
                    adapter = adapt_residual(model, arm, calib_glob, X, y, steps)
                    acc, _ = eval_logits(
                        lambda xb, m=model, a=adapter: m.clf(a(m(xb)["z"])[0]),
                        X_test, y_test)
                    entry.update(acc=acc, alpha=adapter._last_alpha,
                                 delta_norm=adapter._last_dnorm,
                                 n_adapt=sum(p.numel() for p in adapter.parameters()))
                    del adapter
                elif arm == "lora":
                    m2 = adapt_lora(model, calib_glob, X, y, steps)
                    acc, _ = eval_logits(
                        lambda xb, m=m2: m(xb)["logits"], X_test, y_test)
                    entry.update(acc=acc, alpha=0.0, delta_norm=0.0,
                                 n_adapt=sum(p.numel() for p in m2.parameters()
                                             if p.requires_grad))
                    del m2
                elif arm == "finetune-all":
                    m2 = adapt_finetune(model, calib_glob, X, y, steps)
                    m2.eval()
                    acc, _ = eval_logits(
                        lambda xb, m=m2: m(xb)["logits"], X_test, y_test)
                    src_after, _ = eval_logits(
                        lambda xb, m=m2: m(xb)["logits"], X_probe, y_probe)
                    entry.update(acc=acc, alpha=0.0, delta_norm=0.0,
                                 n_adapt=sum(p.numel() for p in m2.parameters()),
                                 src_after=src_after)
                    del m2
                if arm != "finetune-all":
                    # 冻结臂源探针实测 (不是假设): 若适应污染了主干, 这里立刻现形
                    src_after, _ = eval_logits(
                        lambda xb, m=model: m(xb)["logits"], X_probe, y_probe)
                    entry["src_after"] = src_after
                save_fn(key, entry)
                print(f"    [{arm:<14}] acc={acc:.4f} "
                      f"alpha={entry.get('alpha', 0.0):+.3f} "
                      f"‖δ‖={entry['delta_norm']:.3f} "
                      f"srcΔ={entry['src_after'] - entry['src_before']:+.4f} "
                      f"n_adapt={entry['n_adapt']} ({time.time() - t0:.0f}s)",
                      flush=True)
            del model
            torch.cuda.empty_cache()


# =========================================================================
# 8. 汇总 — P6 伞条款配对 Δ + 机制 engage + 遗忘
# =========================================================================
def summarize(done, tag, arms, n_subjects, shots, out_it):
    from scipy.stats import ttest_rel
    stats = {}
    for arm in arms:
        entries = [v for k, v in done.items()
                   if k.startswith(f"{tag}_{arm}_n{n_subjects}_") and isinstance(v, dict)]
        if not entries:
            continue
        accs = [e["acc"] for e in entries]
        stats[arm] = dict(mean=float(np.mean(accs)),
                          std=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                          n=len(accs), entries=entries)

    base_map = {k[len(tag) + 1:].split("_", 1)[1]: v["acc"]
                for k, v in done.items() if k.startswith(f"{tag}_noadapt_")}
    print(f"\n{'=' * 80}\nV9 DRIFT SUMMARY — {tag} "
          f"({n_subjects}subj x {shots}shot)\n{'=' * 80}")
    verdicts = {}
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        line = f"{arm:<16} {s['mean'] * 100:>6.2f}±{s['std'] * 100:.2f} (n={s['n']})"
        if arm != "noadapt":
            deltas, base_accs = [], []
            for k, v in done.items():
                if not k.startswith(f"{tag}_{arm}_") or not isinstance(v, dict):
                    continue
                suf = k[len(tag) + 1:].split("_", 1)[1]
                if suf in base_map:
                    deltas.append(v["acc"] - base_map[suf])
                    base_accs.append(base_map[suf])
            d_mean = float(np.mean(deltas)) * 100
            _, p = ttest_rel([d + b for d, b in zip(deltas, base_accs)], base_accs) \
                if len(deltas) > 1 else (None, float('nan'))
            label = "NEUTRAL" if abs(d_mean) < 1.0 else (
                "POS" if d_mean > 0 else "NEG")   # P6: 点单位, |Δ|<1.0 优先 NEUTRAL
            verdicts[arm] = label
            line += f"  Δvs-noadapt={d_mean:+.2f}pt [{label}] (t-p={p:.3f})"
        print(line)

    # 机制 engage 检查 (v5d 教训: 机制必须激活)
    drift_entries = [v for k, v in done.items()
                     if k.startswith(f"{tag}_drift_") and isinstance(v, dict)]
    engage = float(np.mean([e["alpha"] > 0.05 for e in drift_entries])) \
        if drift_entries else 0.0
    dnorm = float(np.mean([e["delta_norm"] for e in drift_entries])) \
        if drift_entries else 0.0
    ft_entries = [v for k, v in done.items()
                  if k.startswith(f"{tag}_finetune-all_") and isinstance(v, dict)]
    ft_src_d = float(np.mean([e["src_after"] - e["src_before"]
                              for e in ft_entries])) * 100 if ft_entries else 0.0
    frozen_keys = [k for k in done
                   if isinstance(done[k], dict) and (
                       k.startswith(f"{tag}_drift_") or k.startswith(f"{tag}_ce-")
                       or k.startswith(f"{tag}_lora_"))]
    frozen_src_d = (float(np.mean([done[k]["src_after"] - done[k]["src_before"]
                                   for k in frozen_keys])) * 100
                    if frozen_keys else 0.0)

    def paired_delta(arm):
        keys = [k for k in done if isinstance(done[k], dict)
                and k.startswith(f"{tag}_{arm}_")
                and k[len(tag) + 1:].split("_", 1)[1] in base_map]
        if not keys:
            return 0.0
        return float(np.mean([done[k]["acc"]
                              - base_map[k[len(tag) + 1:].split("_", 1)[1]]
                              for k in keys])) * 100

    ce_reg_d = paired_delta("ce-reg")
    drift_d = paired_delta("drift")

    checks = {
        "drift>ce-reg +1.0pt": drift_d - ce_reg_d >= 1.0,
        "alpha engage>=0.5": engage >= 0.5,
        "ft forgetting<0": ft_src_d < 0.0,
        "frozen arms srcΔ≈0": abs(frozen_src_d) < 0.01,
    }
    verdict = "PASS" if all(checks.values()) else "FAIL"
    print(f"\n机制诊断: drift Δ={drift_d:+.2f}pt vs ce-reg Δ={ce_reg_d:+.2f}pt | "
          f"α engage={engage:.2f} (‖δ‖={dnorm:.3f}) | "
          f"ft 源探针 Δ={ft_src_d:+.2f}pt | 冻结臂 srcΔ={frozen_src_d:+.4f}")
    print(f"硬裁决: {verdict}  " +
          " ".join(f"{k}={'✓' if v else '✗'}" for k, v in checks.items()))

    with open(out_it, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects, "shots": shots,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
            "deltas": verdicts, "drift_delta": drift_d, "ce_reg_delta": ce_reg_d,
            "alpha_engage": engage, "delta_norm": dnorm,
            "ft_src_delta_pt": ft_src_d, "frozen_src_delta": frozen_src_d,
            "verdict": verdict, "checks": checks,
        }, ensure_ascii=False) + "\n")
    print(f"[iter log] {out_it}")


# =========================================================================
# 9. Main
# =========================================================================
def main():
    global LAM_MMD, LAM_FP, LAM_REPEL
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 subjects, 1 seed, 2 epochs, 5 shots, 20 steps")
    ap.add_argument("--fast", type=int, default=0,
                    help="fast iteration: 前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS_STAGE1,
                    help="阶段一 epochs (主表同预算 15)")
    ap.add_argument("--n-shots", type=int, default=N_SHOTS,
                    help="每类校准窗数 (0=纯泛化, 只跑 noadapt, 测试集=主表定义)")
    ap.add_argument("--adapt-steps", type=int, default=STEPS_STAGE2)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v9_drift")
    ap.add_argument("--mmd-weight", type=float, default=LAM_MMD)
    ap.add_argument("--fp-weight", type=float, default=LAM_FP)
    ap.add_argument("--repel-weight", type=float, default=LAM_REPEL)
    args = ap.parse_args()

    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.n_shots, args.adapt_steps = 5, 20
        args.tag += "_quick"   # v5f 教训: smoke 必须独立 tag, 防 done-cache 冒充
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs, 5 shots, 20 steps "
              "(tag 自动加 _quick)")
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
    if args.n_shots == 0:
        models = ["noadapt"]
        print("[n-shots=0] 纯泛化模式: 只跑 noadapt (测试集=主表 LOSO 定义)")

    LAM_MMD, LAM_FP, LAM_REPEL = args.mmd_weight, args.fp_weight, args.repel_weight
    print(f"[config] mmd_w={LAM_MMD} fp_w={LAM_FP} repel_w={LAM_REPEL} "
          f"shots={args.n_shots} steps={args.adapt_steps} arms={models}")

    X, y, subj, _pair_idx, _wid = M.load_raw_with_pairs(n_subjects=args.subjects)
    out_path = os.path.join(M.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    drift_loso(X, y, subj, seeds, epochs=args.epochs, shots=args.n_shots,
               steps=args.adapt_steps, arms=models, done=done, save_fn=save_fn,
               tag=args.tag, n_subjects=args.subjects, mmd_w=args.mmd_weight)
    summarize(done, args.tag, models, args.subjects, args.n_shots,
              os.path.join(M.RESULTS_DIR, "v9_drift_iterations.jsonl"))


if __name__ == "__main__":
    main()
