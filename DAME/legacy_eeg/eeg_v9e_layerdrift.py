#!/usr/bin/env python3
"""
EEG v9e — 逐层漂移 (Layer-drift): LoRA 式每域适配器 × 输运自洽约束
==================================================================================
动机 (2026-09-02, 跨数据集收敛证据): v9d (z 层漂移) 与 NLP 玩具基准双双证明 —
  z 空间的"装修"赢不了全参微调的"重建": EEG 上 drift-cc 51.9 vs finetune 64.2;
  NLP 合成数据上所有 z 层臂钉死 33.33 (表征塌缩) vs finetune 86.6. 结论:
  机制的作用层必须在编码器内部, 而非编码器之后. 本文件 = 最后一根杠杆.

设计:
  - 每域每层 LoRA 适配器: h_l = W_l h_{l-1} + α_d · B_d^l A_d^l h_{l-1}
    (r=32; B 零初始化 → 起点逐位 = 基座 = 纯泛化点; A 随机初始化)
  - α_d 每域标量, **初始化为 1.0**: B=0 保证起点纯泛化, α=1 保证 B 的梯度
    通路畅通 — 同时满足"从纯泛化点出发"和"无死鞍点" (v9b 教训), 无需预热;
  - 输运自洽约束 (v9d 同款): L = CE(校准) + λ‖zd − T(zd)‖², T = 核平滑
    OT 梯度流 K=3 步; drift-cc = 校准窗类条件输运;
  - 容量: 2 层 × 2 LoRA × r=32 ≈ 60k ≈ 全参微调量级 — 容量对等后, 若
    drift-cc 仍输 finetune-all, 则机制约束被判负 (收线信号).

协议/口径: 与 v9c/v9d/v10h 完全一致 (LOSO 15 折 seed 42, 10 校准窗/类,
  零校准+校准后双报告, 同折同种子 → 跨文件配对合法).
判读 (P6 伞条款): 关键裁决 = drift-cc vs finetune-all (容量对等下打赢全参
  微调 = 机制约束贡献实锤); 机制报告 = MMD 收缩 + 场范数自熄.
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

print(f"[v9e-layerdrift] Device: {M.DEVICE}")

D_DE = 310
BS = 128
N_CLS = 4
EPOCHS = 100
STEPS = 150
N_SHOTS = 10
LORA_R = 32
K_FLOW = 3
ETA = 0.3
TAU = 1.0
LAM_ALIGN = 1.0
BETA_REG = 1e-3
LR_P1 = 1e-3
LR_P2 = 1e-3
LR_ALPHA = 3e-3
ARMS = ["noadapt", "ce-reg", "drift", "drift-cc", "drift-noncons",
        "finetune-all"]


# =========================================================================
# 1. 数据 (与 v9c/v9d 完全一致)
# =========================================================================
def build_de_trials(n_subjects):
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
    print(f"[v9e-data] {len(keys)} 试次", flush=True)
    return (torch.from_numpy(np.stack(Xmean)), np.array(ys), np.array(sids))


def draw_calibration(y_t, shots, s, seed):
    rng = np.random.default_rng(1000 + seed * 131 + s * 17)
    picks = []
    for c in range(N_CLS):
        idx_c = torch.nonzero(torch.from_numpy(y_t) == c,
                              as_tuple=False).flatten().numpy()
        k = min(shots, len(idx_c))
        picks.append(rng.choice(idx_c, size=k, replace=False))
    return np.concatenate(picks) if picks else np.array([], dtype=np.int64)


# =========================================================================
# 2. 逐层漂移网络 — LoRA 式每域适配器
# =========================================================================
class LoRA(nn.Module):
    """y = α·B(A x). B 零初始化 → 起点逐位 = 基座; A 随机打破对称."""

    def __init__(self, d_in, d_out, r=LORA_R):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, d_in) * 0.02)
        self.B = nn.Parameter(torch.zeros(d_out, r))
        self.r = r

    def forward(self, x, alpha):
        return alpha * (x @ self.A.T @ self.B.T)


class LayerDriftEncoder(nn.Module):
    """基座 = v5c 同款 (310→256→128); 每域每层一个 LoRA 适配器."""

    def __init__(self, d_in=D_DE, n_dom=15, r=LORA_R):
        super().__init__()
        self.l1 = nn.Linear(d_in, 256)
        self.l2 = nn.Linear(256, 128)
        self.fd = 128
        self.ads = nn.ModuleList([
            nn.ModuleList([LoRA(d_in, 256, r), LoRA(256, 128, r)])
            for _ in range(n_dom)])

    def forward(self, x, d=None, alpha=None):
        if d is None:                        # 基座模式 (阶段一/零校准)
            h = F.relu(F.dropout(self.l1(x), 0.3, self.training))
            return self.l2(h)
        h = F.relu(F.dropout(self.l1(x) + self.ads[d][0](x, alpha), 0.3,
                             self.training))
        return self.l2(h) + self.ads[d][1](h, alpha)


class DriftNet(nn.Module):
    """z_global = 基座; z_drift(x,d) = 逐层适配器输出 (α_d 门控)."""

    def __init__(self, d_in=D_DE, n_dom=15):
        super().__init__()
        self.enc = LayerDriftEncoder(d_in, n_dom)
        self.fd = self.enc.fd
        self.clf = nn.Sequential(
            nn.LayerNorm(self.fd), nn.Linear(self.fd, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))
        self.alpha = nn.Parameter(torch.ones(n_dom))   # 1.0: B=0 保起点纯泛化

    def z_global(self, x):
        return self.enc(x, None, None)

    def z_drift(self, x, k):
        return self.enc(x, k, self.alpha[k])

    def logits(self, z):
        return self.clf(z)


def rbf_mmd2(zs, zt):
    n, m = zs.size(0), zt.size(0)
    with torch.no_grad():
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


def transport_field(zd, z_pool, tau=TAU, class_mask=None):
    d2 = ((zd.unsqueeze(1) - z_pool.unsqueeze(0)).pow(2).sum(-1))
    if class_mask is not None:
        logits = (-d2 / tau).masked_fill(~class_mask, float("-inf"))
        w = F.softmax(logits, dim=1)
    else:
        w = F.softmax(-d2 / tau, dim=1)
    return (w.unsqueeze(-1) * (z_pool.unsqueeze(0) - zd.unsqueeze(1))).sum(1)


def transport_map(zd, z_pool, class_mask=None):
    out = zd
    for _ in range(K_FLOW):
        out = out + ETA * transport_field(out, z_pool, TAU, class_mask)
    return out


# =========================================================================
# 3. 阶段一 (基座 + clf, 100ep)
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
# 4. 阶段二 — 逐层漂移 + 输运自洽 (无预热: α=1 起点无死鞍点)
# =========================================================================
def adapter_params(model, k):
    return [*model.enc.ads[k][0].parameters(), *model.enc.ads[k][1].parameters()]


def adapt_layerdrift(model, arm, k, z_pool, y_pool, Xtgt_unlab, Xcal, ycal,
                     steps=STEPS, lr=LR_P2):
    for p in model.parameters():
        p.requires_grad = False
    model.alpha.requires_grad = True
    for p in adapter_params(model, k):
        p.requires_grad = True
    opt = torch.optim.Adam([
        {"params": [model.alpha], "lr": LR_ALPHA},
        {"params": adapter_params(model, k), "lr": lr}], lr=lr)
    use_align = arm in ("drift", "drift-cc")
    use_cc = (arm == "drift-cc")
    diag = {"mmd0": 0.0, "mmdT": 0.0, "vnorm": 0.0}
    first = True
    for step in range(steps):
        zd_c = model.z_drift(Xcal, k)
        zd_t = model.z_drift(Xtgt_unlab, k)
        ce = F.cross_entropy(model.logits(zd_c), ycal, label_smoothing=0.1)
        reg = sum((p ** 2).mean() for p in adapter_params(model, k))
        loss = ce + BETA_REG * reg
        if use_align:
            cm = (ycal.unsqueeze(1) == y_pool.unsqueeze(0)) if use_cc else None
            hat_c = transport_map(zd_c, z_pool, cm).detach()
            hat_t = transport_map(zd_t, z_pool, None).detach()
            loss = loss + LAM_ALIGN * (
                ((zd_c - hat_c) ** 2).mean() + ((zd_t - hat_t) ** 2).mean())
            if first:
                diag["mmd0"] = float(rbf_mmd2(z_pool, zd_t).item())
                first = False
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [model.alpha, *adapter_params(model, k)], 1.0)
        opt.step()
    with torch.no_grad():
        zd_t = model.z_drift(Xtgt_unlab, k)
        zd_t = transport_map(zd_t, z_pool, None)
        diag["mmdT"] = float(rbf_mmd2(z_pool, zd_t).item())
        diag["vnorm"] = float(
            transport_field(zd_t, z_pool, TAU, None).norm(dim=1).mean().item())
    diag.update({"alpha": float(model.alpha[k].item()),
                 "delta_norm": float(
                     sum(p.norm() for p in adapter_params(model, k)).item())})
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
def eval_acc(model, X, y, k=None, z_pool=None, bs=256):
    preds = []
    for i in range(0, X.size(0), bs):
        xb = X[i:i + bs].to(M.DEVICE)
        z = model.z_drift(xb, k) if k is not None else model.z_global(xb)
        if z_pool is not None:
            z = transport_map(z, z_pool, None)
        preds.append(model.logits(z).argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 5. LOSO 驱动 (与 v9d 同构)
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
        Xtgt_unlab = X[test_final].to(M.DEVICE)
        Xcal = X[calib_glob].to(M.DEVICE)
        ycal = torch.from_numpy(y[calib_glob]).long().to(M.DEVICE)
        Xtest = X[test_final]
        ytest = y[test_final]
        Xtest_full = X[tm]
        ytest_full = y[tm]
        probe_glob = np.where(subj == (s + 1) % Ns)[0]
        Xprobe, yprobe = X[probe_glob], y[probe_glob]

        missing = [a for a in arms
                   if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}_shot{shots}"
                   not in done]
        if not missing:
            print(f"  [skip] n{n_subjects} s{s} (all arms done)", flush=True)
            continue

        torch.manual_seed(seed)
        np.random.seed(seed)
        model = DriftNet(n_dom=n_subjects).to(M.DEVICE)
        train_phase1(model, Xsrc, ysrc, epochs, seed)
        with torch.no_grad():
            z_pool = model.z_global(Xsrc)
            y_pool = ysrc
        zs_acc = eval_acc(model, Xtest_full, ytest_full)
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
                entry.update(acc=zs_acc, alpha=1.0, delta_norm=0.0)
            elif arm in ("ce-reg", "drift", "drift-cc", "drift-noncons"):
                model, diag = adapt_layerdrift(model, arm, s, z_pool, y_pool,
                                               Xtgt_unlab, Xcal, ycal, steps)
                acc = eval_acc(model, Xtest, ytest, k=s, z_pool=z_pool)
                entry.update(acc=acc, alpha=diag["alpha"],
                             delta_norm=diag["delta_norm"],
                             mmd0=diag["mmd0"], mmdT=diag["mmdT"],
                             vnorm=diag["vnorm"])
            elif arm == "finetune-all":
                adapt_finetune(model, Xcal, ycal, steps)
                acc = eval_acc(model, Xtest, ytest)
                src_after = eval_acc(model, Xprobe, yprobe)
                entry.update(acc=acc, src_after=src_after,
                             alpha=1.0, delta_norm=0.0)
            if arm != "finetune-all":
                src_after = eval_acc(model, Xprobe, yprobe)
                entry["src_after"] = src_after
            save_fn(key, entry)
            print(f"    [{arm:<14}] acc={acc * 100:.2f}% "
                  f"α={entry['alpha']:+.3f} ‖δ‖={entry['delta_norm']:.2f} "
                  f"mmd {entry.get('mmd0', 0):.3f}→{entry.get('mmdT', 0):.3f} "
                  f"‖v‖={entry.get('vnorm', 0):.3f} ({time.time() - t0:.0f}s)",
                  flush=True)
        del model
        torch.cuda.empty_cache()


# =========================================================================
# 6. 汇总 (v9d 同构, 关键裁决 = drift-cc vs finetune-all)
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
    print(f"\n{'=' * 80}\nV9E LAYER-DRIFT SUMMARY — {tag} "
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
        name = {"de-full-mlp": "de-full-mlp(v10h)",
                "dann-de": "DANN(v10h,归纳式)"}[arm]
        print(f"  {name:<14} {'':8}{np.mean(list(cfg_acc.values())) * 100:6.2f}"
              f" (n={len(cfg_acc)}, v10h 同折引用)")
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; p 参考) ---", flush=True)
    base = stats.get("noadapt", {}).get("entries", [])
    ce_reg = stats.get("ce-reg", {}).get("entries", [])
    drift = stats.get("drift", {}).get("entries", [])
    drift_cc = stats.get("drift-cc", {}).get("entries", [])
    drift_nc = stats.get("drift-noncons", {}).get("entries", [])
    ft = stats.get("finetune-all", {}).get("entries", [])

    def paired(a, b):
        c = min(len(a), len(b))
        d = np.mean(np.array([x["acc"] for x in a[:c]])
                    - np.array([x["acc"] for x in b[:c]])) * 100
        _, p = ttest_rel([x["acc"] for x in a[:c]], [x["acc"] for x in b[:c]]) \
            if c > 1 else (None, float("nan"))
        return d, p

    verdicts = {}
    for a, b, key, label in (
            ("drift", "ce-reg", "drift>ce-reg", "输运约束对已知配方做加法"),
            ("drift-cc", "drift", "cc>drift", "类条件输运加法"),
            ("drift", "drift-noncons", "cons>noncons", "输运自洽项归因"),
            ("drift-cc", "finetune-all", "cc>finetune", "容量对等下打赢全参微调 (关键裁决)"),
            ("drift-cc", "noadapt", "cc>noadapt", "逐层漂移对纯 DG 净加法")):
        va, vb = stats.get(a, {}).get("entries", []), \
            stats.get(b, {}).get("entries", [])
        if va and vb:
            d, p = paired(va, vb)
            verdicts[key] = d >= 1.0
            print(f"  {a} vs {b}: Δ={d:+.2f} (p={p:.3f}) [{label}]", flush=True)
    engage = float(np.mean([abs(e["alpha"] - 1.0) > 0.05
                            and e["delta_norm"] > 0.1
                            for e in drift_cc])) if drift_cc else 0.0
    mmd0 = float(np.mean([e["mmd0"] for e in drift_cc])) if drift_cc else 0.0
    mmdT = float(np.mean([e["mmdT"] for e in drift_cc])) if drift_cc else 0.0
    vnorm = float(np.mean([e["vnorm"] for e in drift_cc])) if drift_cc else 0.0
    ft_src = float(np.mean([e["src_after"] - e["src_before"] for e in ft])) * 100 \
        if ft else 0.0
    verdicts["engage"] = engage >= 0.5
    verdicts["forgetting"] = ft_src < 0.0
    print(f"\n输运机制报告: MMD²(源,目标漂移) {mmd0:.3f}→{mmdT:.3f} "
          f"(→0 = 分布对齐实锤) | 终态场范数 ‖v‖={vnorm:.3f} (→0 = 自熄)")
    print(f"机制诊断: α 偏离 1.0 engage={engage:.2f} | ft 源探针 Δ={ft_src:+.2f}pt")
    verdict = "PASS" if all(verdicts.values()) else "FAIL"
    print(f"硬裁决: {verdict}  " +
          " ".join(f"{k}={'✓' if v else '✗'}" for k, v in verdicts.items()))
    with open(os.path.join(M.RESULTS_DIR, "v9e_layerdrift_iterations.jsonl"),
              "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects, "shots": shots,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
            "verdicts": verdicts, "engage": engage,
            "mmd0": mmd0, "mmdT": mmdT, "vnorm": vnorm,
            "ft_src_delta_pt": ft_src, "verdict": verdict,
        }, ensure_ascii=False) + "\n")
    print("[iter log] v9e_layerdrift_iterations.jsonl")


# =========================================================================
# 7. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 被试, 1 种子, 2 epochs, 5 shots, 30 steps")
    ap.add_argument("--fast", type=int, default=0, help="前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--n-shots", type=int, default=N_SHOTS)
    ap.add_argument("--adapt-steps", type=int, default=STEPS)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v9e_layerdrift")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 2
        args.n_shots, args.adapt_steps = 5, 30
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 2 epochs, 5 shots, 30 steps")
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
