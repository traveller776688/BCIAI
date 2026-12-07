#!/usr/bin/env python3
"""
EEG v9f — 纯域泛化漂移 (Drift-DG): 源域间输运对齐, 零校准零测试适应
==================================================================================
动机 (2026-09-02, 五版本收敛后的最后一仗): v9c/v9d/v9e 证明输运机制在
  40 窗有监督校准协议下净贡献 = 0 (CE 本身已是最强对齐器, 机制成为装饰).
  用户原始直觉 = "让特征分布漂移到一起就实现特征提取" — 其生态位是**零样本
  域泛化**: 没有目标标签, 对齐是唯一抓手. 本文件把机制放回它的舞台:
    阶段一 = CE(源) + 源域间输运自洽对齐 (把各源被试表示漂向全局共性流形
      的不动点); 无阶段二, 无校准窗; 测试 = 零样本直接上未见被试.
  臂: noadapt (CE) / mmd-dg (CE+多源MMD, 已知配方) / drift-dg (CE+输运
    对齐) / drift-dg-cc (CE+类条件输运对齐, 防类别混合).
  三结局: ①drift-dg > DANN(47.6) → 机制在零样本 DG 成立 ②≈mmd-dg →
    漂移≈已知配方 ③全输 → 负结果收线. 无论哪种都干净可写.

协议/口径: LOSO 15 折 seed 42, 零校准, 与 v10h 完全同折同种子 → 跨文件
  配对合法 (直接引用 de-full-mlp 45.2 / DANN 47.6).
判读 (P6 伞条款): 配对 Δ 点单位, |Δ|<1.0 → NEUTRAL; t 检验 p 参考.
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

print(f"[v9f-dg] Device: {M.DEVICE}")

D_DE = 310
BS = 128
N_CLS = 4
EPOCHS = 100
K_FLOW = 3
ETA = 0.3
TAU = 1.0
LAM_ALIGN = 0.5
LAM_MMD = 0.5
LR = 1e-3
ARMS = ["noadapt", "mmd-dg", "drift-dg", "drift-dg-cc"]


# =========================================================================
# 1. 数据 (整试次 DE 均值, 与 v10h/v9c 完全一致)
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
    print(f"[v9f-data] {len(keys)} 试次", flush=True)
    return (torch.from_numpy(np.stack(Xmean)), np.array(ys), np.array(sids))


# =========================================================================
# 2. 编码器 (v5c 同款) + 输运/MMD 对齐组件
# =========================================================================
class DGNet(nn.Module):
    def __init__(self, d_in=D_DE):
        super().__init__()
        self.enc, self.fd = C5.build_encoder(d_in)      # 310→256→128
        self.clf = nn.Sequential(
            nn.LayerNorm(self.fd), nn.Linear(self.fd, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, N_CLS))

    def z(self, x):
        return self.enc(x)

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


def multi_source_mmd(z, sids, y):
    """多源被试间平均 MMD² (已知配方). 单被试 batch 返回 0."""
    uniq = torch.unique(sids)
    if uniq.numel() < 2:
        return torch.tensor(0.0, device=z.device)
    total, pairs = 0.0, 0
    for i in range(uniq.numel()):
        for j in range(i + 1, uniq.numel()):
            zi, zj = z[sids == uniq[i]], z[sids == uniq[j]]
            if zi.size(0) < 2 or zj.size(0) < 2:
                continue
            total = total + rbf_mmd2(zi, zj)
            pairs += 1
    return total / max(pairs, 1)


# =========================================================================
# 3. 训练 (单阶段: CE + 源域间对齐; 无校准无测试适应)
# =========================================================================
def train_dg(model, arm, Xtr, ytr, subj_tr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for ep in range(epochs):
        with torch.no_grad():
            z_pool = model.z(Xtr.to(M.DEVICE))         # 本 epoch 源池 (冻结)
            y_pool = ytr
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            sb = subj_tr[bi].to(M.DEVICE)
            z = model.z(xb)
            loss = F.cross_entropy(model.logits(z), yb, label_smoothing=0.1)
            if arm == "mmd-dg":
                loss = loss + LAM_MMD * multi_source_mmd(z, sb, yb)
            elif arm in ("drift-dg", "drift-dg-cc"):
                if arm == "drift-dg-cc":
                    cm = (yb.unsqueeze(1) == y_pool.unsqueeze(0))
                else:
                    cm = None
                hat = transport_map(z, z_pool, cm).detach()
                loss = loss + LAM_ALIGN * ((z - hat) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()


@torch.no_grad()
def eval_acc(model, X, y, bs=256):
    preds = []
    for i in range(0, X.size(0), bs):
        preds.append(model.logits(model.z(X[i:i + bs].to(M.DEVICE)))
                     .argmax(1).cpu())
    pred = torch.cat(preds)
    return float((pred == y).float().mean())


# =========================================================================
# 4. LOSO 驱动 (纯零样本)
# =========================================================================
def run_loso(X, y, subj, epochs, arms, done, save_fn, tag, n_subjects, seed):
    Ns = int(subj.max()) + 1
    for s in range(Ns):
        tm = subj == s
        Xsrc = X[~tm].to(M.DEVICE)
        ysrc = torch.from_numpy(y[~tm]).long().to(M.DEVICE)
        subj_src = torch.from_numpy(subj[~tm]).long()
        Xtest = X[tm]
        ytest = y[tm]
        missing = [a for a in arms
                   if f"{tag}_{a}_n{n_subjects}_s{s}_seed{seed}" not in done]
        if not missing:
            print(f"  [skip] n{n_subjects} s{s} (all arms done)", flush=True)
            continue
        for arm in missing:
            key = f"{tag}_{arm}_n{n_subjects}_s{s}_seed{seed}"
            torch.manual_seed(seed * 100 + ARMS.index(arm))
            t0 = time.time()
            model = DGNet().to(M.DEVICE)
            train_dg(model, arm, Xsrc, ysrc, subj_src, epochs, seed)
            acc = eval_acc(model, Xtest, ytest)
            save_fn(key, {"acc": acc})
            print(f"    [{arm:<12}] acc={acc * 100:.2f}% "
                  f"({time.time() - t0:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()


# =========================================================================
# 5. 汇总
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


def summarize(done, tag, arms, n_subjects, v10h_ref):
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
    print(f"\n{'=' * 80}\nV9F DRIFT-DG SUMMARY — {tag} "
          f"({n_subjects}subj, 纯零样本 LOSO)\n{'=' * 80}")
    for arm in arms:
        if arm not in stats:
            continue
        s = stats[arm]
        print(f"  {arm:<12} {s['mean'] * 100:6.2f}±{s['std'] * 100:.2f}"
              f" (n={s['n']})")
    for arm, cfg_acc in v10h_ref.items():
        name = {"de-full-mlp": "de-full-mlp(v10h)",
                "dann-de": "DANN(v10h,归纳式)"}[arm]
        print(f"  {name:<12} {np.mean(list(cfg_acc.values())) * 100:6.2f}"
              f" (n={len(cfg_acc)}, v10h 同折引用)")
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; p 参考) ---", flush=True)
    base = stats.get("noadapt", {}).get("entries", [])
    mmd = stats.get("mmd-dg", {}).get("entries", [])
    drift = stats.get("drift-dg", {}).get("entries", [])
    drift_cc = stats.get("drift-dg-cc", {}).get("entries", [])

    def paired(a, b):
        c = min(len(a), len(b))
        d = np.mean(np.array([x["acc"] for x in a[:c]])
                    - np.array([x["acc"] for x in b[:c]])) * 100
        _, p = ttest_rel([x["acc"] for x in a[:c]], [x["acc"] for x in b[:c]]) \
            if c > 1 else (None, float("nan"))
        return d, p

    for a, b, label in (
            ("drift-dg", "noadapt", "输运对齐对纯 CE 做加法"),
            ("drift-dg-cc", "drift-dg", "类条件输运加法 (防类别混合)"),
            ("drift-dg", "mmd-dg", "漂移 vs 已知 MMD 配方")):
        va, vb = stats.get(a, {}).get("entries", []), \
            stats.get(b, {}).get("entries", [])
        if va and vb:
            d, p = paired(va, vb)
            print(f"  {a} vs {b}: Δ={d:+.2f} (p={p:.3f}) [{label}]", flush=True)
    if drift and "dann-de" in v10h_ref:
        d = (np.mean([x["acc"] for x in drift])
             - np.mean(list(v10h_ref["dann-de"].values()))) * 100
        print(f"  drift-dg vs DANN(v10h): Δ={d:+.2f} 点 [零样本同协议, "
              f"三结局裁决]", flush=True)
    with open(os.path.join(M.RESULTS_DIR, "v9f_drift_dg_iterations.jsonl"),
              "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "subjects": n_subjects,
            "stats": {k: {kk: vv for kk, vv in v.items() if kk != "entries"}
                      for k, v in stats.items()},
        }, ensure_ascii=False) + "\n")
    print("[iter log] v9f_drift_dg_iterations.jsonl")


# =========================================================================
# 6. Main
# =========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 2 被试, 1 种子, 5 epochs")
    ap.add_argument("--fast", type=int, default=0, help="前 N 被试")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--models", type=str, default=None, help="逗号分隔臂列表")
    ap.add_argument("--tag", type=str, default="v9f_drift_dg")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 5
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 5 epochs")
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
        run_loso(X, y, subj, args.epochs, models, done, save_fn, args.tag,
                 args.subjects, seed)
    summarize(done, args.tag, models, args.subjects, v10h_ref)


if __name__ == "__main__":
    main()
