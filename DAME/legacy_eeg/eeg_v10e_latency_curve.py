#!/usr/bin/env python3
"""
EEG v10e — 识别延迟完整曲线 (K∈{4,8,16}s + 整试次, 80% 平台交叉点, 独立文件)
==================================================================================
动机 (2026-09-01): v10d 定案 — 60% 破在整试次参照 (de-full T=63.7, LOSO=46.5);
  切换检测延迟曲线 1s/2s/4s = 33/36/41 (T), 信息随时间持续累积, 4s 只拿到
  整试次的 ~64%. 本文件把 K 扫到 8s/16s, 回答: "最早什么时候达到整试次平台
  的 80%?" (T: 63.7×0.8 ≈ 51) — 有明确定义的识别延迟指标.
  参照链 (同标签同 gid 同种子 → 折切分逐位一致, 跨文件配对合法):
    K=1/2/4s 的 de-mlp/fusion 与 de-full 从 v10d json 载入 (不重训);
    本文件只训练 K=8/16s 的 de-mlp 与 fusion (DE 前 K 窗均值 + 动态 PLV 展平).
  8s/16s 动态 PLV 需要超过首窗 (4s) 的原始样本 → 重新切片原始试次前 16s
  (decimate 800→200Hz), 缓存仅存 PLV (raw 不落盘); 试次长度下限声明: 全部
  转换的新试次 ≥ 16s (load_raw_with_pairs 已保证 ≥ 4s, 实际 SEED-IV 片段
  均 ≥ 30s; 若个别试次不足 16s 则其 PLV 用边缘补零 — 数量统计进日志).

两坑规避 (与 v10d 同): 坑1 试次级 GroupKFold(5) 按新试次全局 id 整组切分,
  K 变体共享同一试次绝不跨折; 坑2 边际率/保持率平凡基线. 标签只进分类 CE.

协议: T = 3 种子 × 5 折; LOSO = 15 折. 与 v10c/v10d 完全同构同切分.

判读 (P6 伞条款): 配对 Δ 点单位 (×100), |Δ|<1.0 → NEUTRAL 优先; t 检验 p 参考.
  关键裁决:
    1. fusion vs de-mlp @ K=8/16 — PLV 加法在长窗口是否持续
    2. 识别延迟: 融合曲线最早达到 80% 整试次平台 (0.8×de-full) 的 K
    3. 延迟曲线完整性: 1/2/4/8/16/整试次 的单调性与拐点
    4. LOSO 曲线同指标 (零校准跨被试识别延迟)
"""
import argparse, json, os, sys, time, warnings
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import ttest_rel
from sklearn.model_selection import StratifiedGroupKFold

import eeg_v5_coupling_experiment as M
import eeg_v8b_within_sanity as V8

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v10e-latency] Device: {M.DEVICE}")

R = len(M.REGION_GROUPS)
NB = M.N_BANDS
P = len(M.make_pairs(R)[0])
D_IN = NB * P                            # 330
D_DE = 310
BS = 128
N_CLS = 4
KSEC = [8.0, 16.0]                       # 本文件新训的 K (4 及以下从 v10d 载入)
KSEC_FULL = [1.0, 2.0, 4.0, 8.0, 16.0]   # 完整延迟曲线 (1/2/4 来自 v10d)
FS = M.FS_TARGET

ARMS = ["marginal", "persist", "de-mlp", "fusion"]


# =========================================================================
# 1. 转换数据集 (与 v10d 同)
# =========================================================================
def build_transition_dataset(n_subjects):
    X, y, subj, pair_idx, wid = M.load_raw_with_pairs(n_subjects)
    a_idx = pair_idx[:, 0].long()
    b_idx = pair_idx[:, 1].long()
    gid = (wid[b_idx, 0] * 100 + wid[b_idx, 1] * 24 + wid[b_idx, 2]).numpy()
    info = np.stack([wid[b_idx, 0].numpy(), wid[b_idx, 1].numpy(),
                     wid[b_idx, 2].numpy()], axis=1)      # (subj, sess, trial)
    print(f"[v10e-data] {len(a_idx)} 转换对 | 保持率 "
          f"{(y[a_idx] == y[b_idx]).float().mean().item():.3f}",
          flush=True)
    return (y[b_idx].numpy(), y[a_idx].numpy(), gid,
            subj[b_idx].numpy(), info)


# =========================================================================
# 2. 8s/16s 动态 PLV (重新切片原始试次前 16s, 缓存仅存 PLV)
# =========================================================================
@torch.no_grad()
def precompute_plv_long(Xb_info, n_subjects):
    """Xb_info: (M, 3) = (subj, sess, trial) 新试次. → {8.0: (M,5,66,16),
    16.0: (M,5,66,32)}."""
    cache = os.path.join(M.RESULTS_DIR, f"plv_onset_long_cache_v2_{n_subjects}.npz")  # v2 = hilbert_analytic 修复后口径
    if os.path.exists(cache):
        d = np.load(cache)
        print(f"[plv-long] 缓存命中: {cache}")
        return {k: torch.from_numpy(d[f"k{int(k):02d}"]) for k in KSEC}
    from scipy.io import loadmat
    pi, pj = M.make_pairs(R)
    needed = defaultdict(list)
    for i in range(len(Xb_info)):
        s, sess, t = Xb_info[i]
        needed[(int(s), int(sess))].append((i, int(t)))
    M_out = len(Xb_info)
    out = {k: torch.zeros(M_out, NB, P, int(k * FS) // M.SUB_WIN)
           for k in KSEC}
    n_short = 0
    t0 = time.time()
    for (s, sess), items in needed.items():
        fname = next((f for f in os.listdir(os.path.join(M.RAW_DIR, str(sess)))
                      if f.startswith(f"{s + 1}_") and f.endswith('.mat')), None)
        data = loadmat(os.path.join(M.RAW_DIR, str(sess), fname))
        for i, t in items:
            var = next((k for k in data if not k.startswith('__')
                        and k.endswith(f'_eeg{t + 1}')), None)
            x = M.decimate(np.nan_to_num(data[var]).astype(np.float64), 4,
                           axis=1).astype(np.float32)          # (62, T200)
            T = x.shape[1]
            if T < 3200:
                n_short += 1
                x = np.pad(x, ((0, 0), (0, 3200 - T)))
            for k in KSEC:                        # 逐 K 切片 (T 必须为 SUB_WIN 倍数)
                T_k = int(k * FS)                 # 1600/3200, 整除 SUB_WIN ✓
                reg = torch.stack(
                    [torch.from_numpy(x[g, :T_k].mean(0))
                     for g in M.REGION_GROUPS], dim=0).to(M.DEVICE)
                plv, _ = M.plv_coupling(reg.unsqueeze(0), pi, pj)
                out[k][i] = plv[0].cpu()
    print(f"[plv-long] 完成 ({time.time() - t0:.0f}s) | 不足 16s 试次: {n_short}",
          flush=True)
    np.savez_compressed(cache, **{f"k{int(k):02d}": out[k].numpy()
                                  for k in KSEC})
    print(f"[plv-long] 缓存写入: {cache}")
    return out


def build_de_features(n_subjects, subj_a, sess_a, trial_a, Ks):
    """DE 前 K 窗均值 (310). Ks: {1,2,4,8,16} + FULL."""
    X, y, subj, sess, trial = V8.load_official_de_trial(n_subjects)
    X = X.astype(np.float64)
    for s in np.unique(subj):
        m = subj == s
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-8
        X[m] = (X[m] - mu) / sd
    out = {k: np.zeros((len(subj_a), D_DE), dtype=np.float32) for k in Ks}
    de_full = np.zeros((len(subj_a), D_DE), dtype=np.float32)
    n_missing = 0
    for i in range(len(subj_a)):
        m = (subj == subj_a[i]) & (sess == sess_a[i]) & (trial == trial_a[i])
        win = X[m]
        if len(win) == 0:                              # 旧缓存缺试次保护 (quick)
            n_missing += 1
            continue                                   # 零填充, 仅 smoke 会触发
        for k in Ks:
            out[k][i] = win[:int(k)].mean(0)
        de_full[i] = win.mean(0)
    if n_missing:
        print(f"[v10e-de] 警告: {n_missing} 个转换的 DE 试次缺失 (零填充, "
              f"仅旧 quick 缓存会出现; 全量 15 被试已核实完整)", flush=True)
    print(f"[v10e-de] DE 特征就绪 (K∈{Ks} + 整试次)", flush=True)
    return out, de_full


# =========================================================================
# 3. 模型与协议 (与 v10d 同构)
# =========================================================================
def _mlp(d_in, d_hid=256, n_out=N_CLS):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.ReLU(),
                         nn.Linear(d_hid, d_hid), nn.ReLU(), nn.Linear(d_hid, n_out))


def train_torch(model, Xtr, ytr, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    model.train()
    n = Xtr.size(0)
    for _ in range(epochs):
        idx = torch.randperm(n)
        for i in range(0, n, BS):
            bi = idx[i:i + BS]
            xb = Xtr[bi].to(M.DEVICE)
            yb = ytr[bi].to(M.DEVICE)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model


@torch.no_grad()
def predict_torch(model, Xte):
    model.eval()
    probs = []
    for i in range(0, Xte.size(0), 256):
        probs.append(torch.softmax(model(Xte[i:i + 256].to(M.DEVICE)), -1).cpu())
    return torch.cat(probs)


def run_fold(feats, y_next, y_cur, tr, te, cfg, int_seed, epochs,
             done, save_fn, proto):
    res = {}
    tr_t, te_t = torch.from_numpy(tr), torch.from_numpy(te)
    marginal = Counter(y_next[tr]).most_common(1)[0][1] / len(tr)
    persist = float((y_cur[te] == y_next[te]).mean())
    res["marginal"] = {"acc": marginal}
    res["persist"] = {"acc": persist}
    ytr = torch.from_numpy(y_next[tr]).long()
    yte = y_next[te]
    for K in KSEC:
        for arm in ("de-mlp", "fusion"):
            key = f"{arm}|K{K}|{proto}|{cfg}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                res[(K, arm)] = done[key]
                continue
            t0 = time.time()
            torch.manual_seed(int_seed); np.random.seed(int_seed)
            Xf = feats[K]["de"] if arm == "de-mlp" else feats[K]["fusion"]
            Xtr, Xte = torch.from_numpy(Xf[tr]), torch.from_numpy(Xf[te])
            model = _mlp(Xtr.size(1)).to(M.DEVICE)
            model = train_torch(model, Xtr, ytr, epochs, int_seed)
            probs = predict_torch(model, Xte)
            del model
            torch.cuda.empty_cache()
            pred = probs.argmax(1).numpy()
            entry = {"acc": float((pred == yte).mean()),
                     "entropy": float(-(probs * probs.clamp(min=1e-12).log())
                                      .sum(-1).mean())}
            save_fn(key, entry)
            res[(K, arm)] = entry
            print(f"  [{key}] acc {entry['acc'] * 100:5.1f}% | "
                  f"H {entry['entropy']:.3f} | {time.time() - t0:.0f}s", flush=True)
    return res


def run_proto(feats, y_next, y_cur, gid, subj_a, seeds, epochs,
              done, save_fn, proto):
    all_res = defaultdict(list)
    if proto == "T":
        print(f"\n{'=' * 66}\nT 协议 — 试次级 GroupKFold(5) × {len(seeds)} 种子"
              f"\n{'=' * 66}", flush=True)
        for seed in seeds:
            sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            for fi, (tr, te) in enumerate(
                    sgk.split(np.zeros(len(y_next)), y_next, gid)):
                r = run_fold(feats, y_next, y_cur, tr, te,
                             f"{seed}_f{fi}", seed, epochs, done, save_fn, "T")
                for k, v in r.items():
                    all_res[k].append(v)
    else:
        print(f"\n{'=' * 66}\nLOSO 协议 — 15 折未见被试\n{'=' * 66}", flush=True)
        for s in range(int(subj_a.max()) + 1):
            te = subj_a == s
            tr = ~te
            r = run_fold(feats, y_next, y_cur, tr, te,
                         f"L_s{s}", 42, epochs, done, save_fn, "LOSO")
            for k, v in r.items():
                all_res[k].append(v)
    return all_res


# =========================================================================
# 4. 汇总 (完整延迟曲线 + 80% 平台交叉)
# =========================================================================
def load_v10d_ref(n_subj):
    fname = ("eeg_v10d_onset_fusion_quick_results.json" if n_subj < 15
             else "eeg_v10d_onset_fusion_results.json")
    path = os.path.join(M.RESULTS_DIR, fname)
    if not os.path.exists(path):
        print(f"  [ref] {fname} 不存在", flush=True)
        return {}
    d = json.load(open(path))
    ref = defaultdict(dict)
    for k, v in d.items():
        if not isinstance(k, str):
            continue
        parts = k.split("|")
        if len(parts) != 4:
            continue
        arm, Kstr, proto, cfg = parts
        if arm in ("de-mlp", "fusion"):
            try:
                K = float(Kstr[1:])
            except ValueError:
                K = None
            ref[(K, arm, proto)][cfg] = v["acc"]
        elif arm == "de-full-mlp" and Kstr == "FULL":
            ref[("FULL", "de-full-mlp", proto)][cfg] = v["acc"]
    print(f"  [ref] v10d 参照载入: {sum(len(v) for v in ref.values())} 配置",
          flush=True)
    return ref


def summarize(all_res, v10d_ref, proto):
    print(f"\n{'=' * 66}\nV10E SUMMARY — {proto} (识别延迟完整曲线)\n"
          f"{'=' * 66}", flush=True)
    acc = {}
    acc["marginal"] = [r["acc"] for r in all_res["marginal"]]
    acc["persist"] = [r["acc"] for r in all_res["persist"]]
    for K in KSEC:
        for arm in ("de-mlp", "fusion"):
            if all_res.get((K, arm)):
                acc[(K, arm)] = [r["acc"] for r in all_res[(K, arm)]]
    for (K, arm, pr), cfg_acc in v10d_ref.items():
        if pr == proto and K in ([1.0, 2.0, 4.0] if K is not None else []):
            acc[(K, arm)] = list(cfg_acc.values())
    vfull = list(v10d_ref.get(("FULL", "de-full-mlp", proto), {}).values())
    print(f"  基线: marginal {np.mean(acc['marginal']) * 100:.1f} | "
          f"persist {np.mean(acc['persist']) * 100:.1f} | "
          f"整试次平台 {np.mean(vfull) * 100:.1f} (80% 阈值 "
          f"{0.8 * np.mean(vfull) * 100:.1f})", flush=True)
    print("  " + "".join(f"{k:>7.0f}s" for k in KSEC_FULL) + f"{'整试次':>9}",
          flush=True)
    for arm in ("de-mlp", "fusion"):
        row = f"  {arm:<10}"
        for K in KSEC_FULL:
            v = acc.get((K, arm))
            row += f"{np.mean(v) * 100:7.1f}" if v else f"{'—':>7}"
        row += f"{np.mean(vfull) * 100:9.1f}" if arm == "de-mlp" else f"{'—':>9}"
        print(row, flush=True)
    print("--- 配对 Δ (点单位; |Δ|<1.0 = NEUTRAL; t 检验 p 仅参考) ---", flush=True)
    for K in KSEC:
        va, vb = acc.get((K, "fusion")), acc.get((K, "de-mlp"))
        if va and vb:
            c = min(len(va), len(vb))
            d = np.mean(np.array(va[:c]) - np.array(vb[:c])) * 100
            t, p = ttest_rel(va[:c], vb[:c])
            v = "NEUTRAL" if abs(d) < 1.0 else "fusion 胜" if d > 0 else "de-mlp 胜"
            print(f"  K={K}s: fusion vs de-mlp Δ={d:+5.1f} 点 (p={p:.3f}) → {v} "
                  f"[PLV 加法在长窗口]", flush=True)
    # 识别延迟: 每条曲线最早达到 80% 整试次平台
    if vfull:
        thr = 0.8 * np.mean(vfull)
        for arm in ("de-mlp", "fusion"):
            curve = {K: np.mean(acc[(K, arm)]) for K in KSEC_FULL
                     if (K, arm) in acc}
            lat = next((k for k in KSEC_FULL if curve.get(k, 0) >= thr), None)
            print(f"  识别延迟 [{arm}]: 最早 {lat}s 达 80% 平台"
                  if lat else f"  识别延迟 [{arm}]: 16s 内未达 80% 平台 "
                  f"(最高 {max(curve.values()) * 100:.1f}%)", flush=True)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="smoke: 5 被试, 10ep (tag 加 _quick)")
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--protocol", type=str, default="both",
                    choices=["T", "LOSO", "both"])
    ap.add_argument("--tag", type=str, default="v10e_latency_curve")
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
    y_next, y_cur, gid, subj_a, info = build_transition_dataset(n_subj)
    plv_long = precompute_plv_long(info, n_subj)          # {8,16: (M,5,66,T)}
    de_feats, de_full = build_de_features(
        n_subj, subj_a, info[:, 1], (info[:, 1] - 1) * 24 + info[:, 2],
        [1.0, 2.0, 4.0, 8.0, 16.0])
    feats = {}
    for K in KSEC:
        plv_flat = plv_long[K].permute(0, 3, 1, 2).reshape(-1, D_IN * plv_long[K].size(-1))
        feats[K] = {"de": de_feats[K],
                    "fusion": np.concatenate([de_feats[K], plv_flat.numpy()],
                                             axis=1)}
    del plv_long
    print(f"[v10e] 特征就绪: K∈{KSEC} (fusion 维 {feats[8.0]['fusion'].shape[1]}) "
          f"| prep {time.time() - t0:.0f}s", flush=True)
    v10d_ref = load_v10d_ref(n_subj)

    summaries = {}
    if args.protocol in ("T", "both"):
        res = run_proto(feats, y_next, y_cur, gid, subj_a,
                        list(range(args.seeds)), args.epochs, done, save_fn, "T")
        acc = summarize(res, v10d_ref, "T")
        summaries["T"] = {"acc": {
            f"{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    if args.protocol in ("LOSO", "both"):
        res = run_proto(feats, y_next, y_cur, gid, subj_a,
                        None, args.epochs, done, save_fn, "LOSO")
        acc = summarize(res, v10d_ref, "LOSO")
        summaries["LOSO"] = {"acc": {
            f"{k}_{a}": (float(np.mean(v)), float(np.std(v)))
            for key, v in acc.items() if isinstance(key, tuple)
            for (k, a) in [key]}}
    done["_summaries"] = summaries
    json.dump(done, open(out_path, "w"), indent=2, ensure_ascii=False)

    entry = {
        "tag": args.tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "识别延迟完整曲线: 新试次开头 K∈{8,16}s DE+动态PLV → 新情绪; "
                    "K=1/2/4 与整试次从 v10d 载入 (同折同种子); 80% 平台交叉点"
                    "=识别延迟; T=试次级GroupKFold(5)×seeds, LOSO=15折.",
        "subjects": n_subj, "epochs": args.epochs, "seeds_T": args.seeds,
        "keep_rate": float((y_cur == y_next).mean()),
        "models": {k: v for k, v in done.items() if not k.startswith("_")},
    }
    it_path = os.path.join(M.RESULTS_DIR, "v10e_latency_curve_iterations.jsonl")
    with open(it_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"[v10e log] {it_path}")


if __name__ == "__main__":
    main()
