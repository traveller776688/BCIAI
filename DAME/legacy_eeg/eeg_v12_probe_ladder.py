#!/usr/bin/env python3
"""
EEG v12 — 表示探针阶梯 (Representation Probe Ladder)
================================================================================
背景 (2026-09-05, 用户与 Codex 讨论后定调): 不再问"怎样让模型更强", 改问
  "EEG 表示中哪些信息真正跨被试可迁移, 哪些只是个体特异?" —
  shared/specific 分解假设的第一次诊断测试. 诊断优先 (v8/v9/v10 六连败教训:
  机制优先全死, 诊断优先全活).

设计: DAME-C5 训练完成后 (LOSO 同口径, 主文件零改动), 抽取五层表示:
    raw    原始窗 (B,62,800) → PCA128 (线性探针用)
    plv    PLV 耦合 (B,5,66,8) 展平 2640 维   ← 关系表示
    water  水循环精华 Z_star (B,32)
    soc    互助社会输出 O (B,256)
    fused  融合特征 f (B,256)                  ← 分类器所见
  每层跑线性探针 (sklearn LogReg, 探针只在训练折拟合; 情绪与被试探针严格对称 —
  同折同样本同预算, 仅标签不同, 全部报 Δ = acc − chance, 类别数不同不裸比):
    emo_xs   跨被试情绪: 14 被试训 → 留出被试测 (可迁移性主指标)
    conf     同一留出被试窗口上 14 类探针 softmax 最大概率均值 (被试吸引强度,
             与 emo_xs 完全同样本)
    emo_cs / subj_cs  训练折内 会话{1,2}→{3} 同一样本划分 (对称对, 2D 坐标来源)
    sess     逐被试 3 类 leave-one-session-out 均值

预注册预测 (P6 伞条款, |Δ|<1.0 判 NEUTRAL; Δ = acc − chance):
  P-v12-1: Δ_subj_cs(water) < Δ_subj_cs(raw) − 1.0 (水循环完成去个体化;
           不预设 PLV 层方向 — PLV 若反而升高 = 稳定个体连接指纹, 同样有价值).
  P-v12-2: Δ_emo_cs(water/soc) ≥ Δ_emo_cs(raw) − 1.0 (情绪信息不因精炼而丢失).
  P-v12-3: water 层落 C 型象限 (低 Δ_subj_cs + 保 Δ_emo_cs).
  P-v12-4: 若 P1-P3 全 NEUTRAL → shared/specific 假设在 PLV 空间证伪, 转 DE
           空间重做; 若 P1 PASS 但 P2 FAIL → water = 任务导向压缩器而非
           invariant extractor (同样有论文价值的负结果).
  Q3 (κ→模块价值的预跑预测) 不在本文件 — 属 DEEP 步骤, 只验方向性
  (域差↑ ⇒ 社会边际价值↓), 不预设函数形式.

协议: LOSO 15 折 × 种子42 × 15ep × DAME-C5 (society=mutual, 论文表 3-5 口径),
  训练循环逐行同 loso_v5. 本文件是诊断线, 数字不进 DAME 主表.
缓存: results/eeg_v12_probe_results.json; --quick 独立 tag (v5f 教训).

v12b (2026-09-05): --klw 运行时覆盖 KL_W 剂量 (×1/×3/×10) + --models C5-NoWater
  因果对照臂 (把水循环的 38.8 点去个体化归因于水循环本身). 预注册判据:
  NoWater 臂的 Z 层保留 plv 量级被试结构; Δ_subj(water) 随 KL_W 单调递减.
"""
import argparse, json, os, sys, time, warnings

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import eeg_v5_coupling_experiment as V5

warnings.filterwarnings('ignore')
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

print(f"[v12-probe] Device: {V5.DEVICE}")

STAGES = ["raw", "plv", "water", "soc", "fused"]
PCA_DIM = 128
PROBE_C = 1.0
PROBE_MAX_ITER = 1000
KLW_BASE = V5.KL_W          # v12b 剂量扫描基线 (0.008), --klw 乘数覆盖


# =========================================================================
# 1. 表示抽取 (训练完成后, eval 模式)
# =========================================================================
@torch.no_grad()
def extract_stages(model, X, bs=64):
    model.eval()
    outs = {k: [] for k in STAGES}
    for i in range(0, X.size(0), bs):
        xb = X[i:i + bs].to(V5.DEVICE)
        o = model(xb)
        outs["raw"].append(xb.flatten(1).cpu())
        outs["plv"].append(o["plv"].flatten(1).cpu())
        outs["water"].append(o["Z_star"].cpu())
        outs["soc"].append(o["O"].cpu())
        outs["fused"].append(o["f"].cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


def fit_logreg(ftr, ytr, fte, yte):
    """标准化(仅训练拟合) + 多类 LogReg; 类别不足时返回 nan.
    守卫: 训练标签 <2 类或样本 <10 → nan (quick 模式 1 个训练被试的被试探针)."""
    ytr = np.asarray(ytr)
    if len(np.unique(ytr)) < 2 or len(ftr) < 10:
        return float("nan")
    sc = StandardScaler().fit(ftr)
    clf = LogisticRegression(max_iter=PROBE_MAX_ITER, C=PROBE_C, n_jobs=-1)
    clf.fit(sc.transform(ftr), ytr)
    return float(clf.score(sc.transform(fte), yte))


def _to_labels(t):
    return t.numpy() if isinstance(t, torch.Tensor) else np.asarray(t)


# =========================================================================
# 2. 三探针 (探针只在训练折上拟合 — 协议红线)
# =========================================================================
def probe_emo(Ftr, y_train, Fte, y_test):
    ytr, yte = _to_labels(y_train), _to_labels(y_test)
    res = {}
    for stage in STAGES:
        xte = Fte[stage]
        if stage == "raw":                      # PCA 只在此拟合, 只用训练折
            pca = PCA(PCA_DIM, random_state=0).fit(Ftr[stage])
            xtr = pca.transform(Ftr[stage])
            xte = pca.transform(Fte[stage])
        else:
            xtr = Ftr[stage]
        res[stage] = fit_logreg(xtr, ytr, xte, yte)
    return res


def probe_cs(Ftr, y_train, subj_train, sess_train):
    """对称对: 训练折内 会话{1,2}训 → 会话{3}测 — 情绪(4类)与被试(14类)探针
    同一样本划分、同一预算, 仅标签不同 (2D 坐标的合法来源)."""
    y_n = _to_labels(y_train)
    subj_n = _to_labels(subj_train)
    sess_n = _to_labels(sess_train)
    tr = np.isin(sess_n, [1, 2])
    te = sess_n == 3
    out = {s: {"emo_cs": float("nan"), "subj_cs": float("nan")}
           for s in STAGES}
    if tr.sum() < 20 or te.sum() < 5:
        return out
    for stage in STAGES:
        f = Ftr[stage]
        if stage == "raw":
            pca = PCA(PCA_DIM, random_state=0).fit(f[tr])
            a, b = pca.transform(f[tr]), pca.transform(f[te])
        else:
            a, b = f[tr], f[te]
        out[stage]["emo_cs"] = fit_logreg(a, y_n[tr], b, y_n[te])
        out[stage]["subj_cs"] = fit_logreg(a, subj_n[tr], b, subj_n[te])
    return out


def probe_subj_conf(Ftr, subj_train, sess_train, Fte):
    """留出被试吸引强度: 14 类探针(训练折)在留出被试窗口上的 softmax 最大概率
    均值 — 与 emo_xs 完全同样本, 直接可比."""
    subj_n = _to_labels(subj_train)
    sess_n = _to_labels(sess_train)
    tr = np.isin(sess_n, [1, 2])
    if len(np.unique(subj_n[tr])) < 2 or tr.sum() < 10:
        return {s: float("nan") for s in STAGES}
    res = {}
    for stage in STAGES:
        f = Ftr[stage]
        if stage == "raw":
            pca = PCA(PCA_DIM, random_state=0).fit(f[tr])
            xtr, xte = pca.transform(f[tr]), pca.transform(Fte[stage])
        else:
            xtr, xte = f[tr], Fte[stage]
        sc = StandardScaler().fit(xtr)
        clf = LogisticRegression(max_iter=PROBE_MAX_ITER, C=PROBE_C, n_jobs=-1)
        clf.fit(sc.transform(xtr), subj_n[tr])
        res[stage] = float(clf.predict_proba(sc.transform(xte)).max(1).mean())
    return res


def probe_sess(Ftr, subj_train, sess_train, trial_train):
    """会话可识别性: 逐被试 3 类, 试次奇偶切分 (训=奇数试次, 测=偶数试次 —
    全部会话类都在训练中, 测试为未见试次; 试次级无泄漏, v8b 口径).
    注: 旧版 leave-one-session-out 测的是未见类别 → 恒 0.0, 已修 (2026-09-05)."""
    subj_n = _to_labels(subj_train)
    sess_n = _to_labels(sess_train)
    tr_n = _to_labels(trial_train)
    res = {s: [] for s in STAGES}
    for sid in np.unique(subj_n):
        m = subj_n == sid
        ss, tt = sess_n[m], tr_n[m]
        if len(np.unique(ss)) < 3 or m.sum() < 15:
            continue
        tr = (tt % 2 == 1)
        te = ~tr
        if tr.sum() < 10 or te.sum() < 5:
            continue
        for stage in STAGES:
            f = Ftr[stage][m]
            res[stage].append(fit_logreg(f[tr], ss[tr], f[te], ss[te]))
    return {s: (float(np.mean(v)) if v else float("nan")) for s, v in res.items()}


# =========================================================================
# 3. LOSO 探针驱动 (训练循环逐行同 loso_v5)
# =========================================================================
def run_probe_loso(X, y, subj, pair_idx, wid, seeds, epochs, mname, done,
                   save_fn, tag):
    Ns = int(subj.max().item()) + 1
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        for s in range(Ns):
            key = f"probe_{mname}_s{s}_seed{seed}"
            if key in done:
                print(f"  [skip] {key} (done)", flush=True)
                continue
            tm = subj == s
            trm = ~tm
            X_train, y_train = X[trm], y[trm]
            X_test, y_test = X[tm], y[tm]
            subj_train = subj[trm]
            sess_train = wid[trm, 1]
            trial_train = wid[trm, 2]

            train_glob = torch.nonzero(trm).flatten().tolist()
            g2l = {g: li for li, g in enumerate(train_glob)}
            pair_map = {g2l[a]: g2l[b] for a, b in pair_idx.tolist()
                        if a in g2l and b in g2l}

            t0 = time.time()
            plv_adj = V5.compute_plv_adjacency(V5.REGION_GROUPS, X_train)
            model = V5.MODEL_SPECS[mname]["fn"](plv_adj).to(V5.DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=V5.LR,
                                    weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                opt, T_0=10, T_mult=2)
            for ep in range(epochs):
                model.set_epoch(ep, epochs)
                loss = V5.train_epoch_dame(model, X_train, y_train, pair_map,
                                           opt)
                sched.step()
            model.eval()
            dame_acc, _ = V5.evaluate(model, X_test, y_test, is_dame=True)
            print(f"  [{s + 1}/{Ns}] seed{seed} trained "
                  f"acc={dame_acc:.4f} ({time.time() - t0:.0f}s)", flush=True)

            Ftr = extract_stages(model, X_train)
            Fte = extract_stages(model, X_test)
            del model
            torch.cuda.empty_cache()

            emo = probe_emo(Ftr, y_train, Fte, y_test)
            conf = probe_subj_conf(Ftr, subj_train, sess_train, Fte)
            cs = probe_cs(Ftr, y_train, subj_train, sess_train)
            sess_p = probe_sess(Ftr, subj_train, sess_train, trial_train)
            entry = {"dame_acc": dame_acc, "emo": emo, "conf": conf,
                     "cs": cs, "sess": sess_p}
            save_fn(key, entry)
            for stage in STAGES:
                print(f"    [{stage:<6}] emo_xs={emo[stage] * 100:5.2f}% "
                      f"conf={conf[stage]:.3f} "
                      f"emo_cs={cs[stage]['emo_cs'] * 100:5.2f}% "
                      f"subj_cs={cs[stage]['subj_cs'] * 100:5.2f}%",
                      flush=True)
            del Ftr, Fte


CHANCE = {"emo": 0.25, "subj": 1 / 14, "sess": 1 / 3}


def summarize(done, mnames, n_subjects):
    print(f"\n{'=' * 80}\nV12 PROBE LADDER SUMMARY ({n_subjects}subj)\n"
          f"{'=' * 80}")
    for mname in mnames:
        entries = [v for k_, v in done.items()
                   if k_.startswith(f"probe_{mname}_")]
        if not entries:
            continue
        print(f"\n--- {mname} (n={len(entries)} folds) ---")
        agg = {}
        for stage in STAGES:
            agg[stage] = {
                "emo_xs": float(np.nanmean([e["emo"][stage]
                                            for e in entries])) * 100,
                "conf": float(np.nanmean([e["conf"][stage]
                                          for e in entries])),
                "d_emo": float(np.nanmean([e["cs"][stage]["emo_cs"]
                                           for e in entries])) * 100
                         - CHANCE["emo"] * 100,
                "d_subj": float(np.nanmean([e["cs"][stage]["subj_cs"]
                                            for e in entries])) * 100
                          - CHANCE["subj"] * 100,
                "d_sess": float(np.nanmean([e["sess"][stage]
                                            for e in entries])) * 100
                          - CHANCE["sess"] * 100,
            }
        print(f"{'stage':<7} {'emo_xs':>8} {'conf':>7} {'d_emo':>7} "
              f"{'d_subj':>7} {'d_sess':>7}")
        for stage in STAGES:
            a = agg[stage]
            print(f"{stage:<7} {a['emo_xs']:7.2f} {a['conf']:6.3f} "
                  f"{a['d_emo']:7.2f} {a['d_subj']:7.2f} {a['d_sess']:7.2f}")
        print("\n--- 2D 坐标 (x=d_subj 被试特异性, y=d_emo 情绪可迁移) ---")
        for stage in STAGES:
            print(f"  {stage:<6} ({agg[stage]['d_subj']:+6.2f}, "
                  f"{agg[stage]['d_emo']:+6.2f})")
        print("\n--- 预注册裁决 ---")
        d_subj_raw, d_subj_plv, d_subj_water = (
            agg["raw"]["d_subj"], agg["plv"]["d_subj"],
            agg["water"]["d_subj"])
        p1 = d_subj_water < d_subj_raw - 1.0
        print(f"  P1 水循环去个体化 (d_subj(water) < d_subj(raw) - 1.0): "
              f"{'CONFIRMED' if p1 else 'REJECTED/NEUTRAL'} "
              f"(raw {d_subj_raw:+.1f} / plv {d_subj_plv:+.1f} / "
              f"water {d_subj_water:+.1f})")
        if d_subj_plv > d_subj_raw + 1.0:
            print(f"    → 附加发现: PLV 层被试信息升高 "
                  f"({d_subj_plv:+.1f} vs {d_subj_raw:+.1f}) — "
                  f"PLV 是稳定个体连接指纹")
        p2 = min(agg["water"]["d_emo"], agg["soc"]["d_emo"]) >= \
            agg["raw"]["d_emo"] - 1.0
        print(f"  P2 情绪信息保持 (d_emo(water/soc) >= d_emo(raw) - 1.0): "
              f"{'CONFIRMED' if p2 else 'REJECTED/NEUTRAL'}")
        print(f"  P3 water 落 C 型象限 (P1 且 P2): "
              f"{'CONFIRMED' if (p1 and p2) else 'REJECTED/NEUTRAL'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--fast", type=int, default=0)
    ap.add_argument("--subjects", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=V5.EPOCHS)
    ap.add_argument("--models", type=str, default="DAME-C5")
    ap.add_argument("--klw", type=float, default=1.0,
                    help="KL_W 剂量乘数 (v12b: ×1/×3/×10)")
    ap.add_argument("--tag", type=str, default="v12_probe")
    args = ap.parse_args()
    if args.quick:
        args.subjects, args.seeds, args.epochs = 2, 1, 3
        args.tag += "_quick"
        print("[QUICK MODE] 2 subjects, 1 seed, 3 epochs")
    if args.fast:
        args.subjects = args.fast
    seeds = V5.ALL_SEEDS[args.seed_start: args.seed_start + args.seeds]
    if not seeds:
        raise SystemExit("--seed-start 越界")
    mnames = args.models.split(",")
    for m in mnames:
        assert m in V5.MODEL_SPECS and V5.MODEL_SPECS[m]["kind"] == "dame", m
    # v12b: 运行时覆盖 KL_W 剂量 (compute_loss 调用时读取全局常量)
    V5.KL_W = KLW_BASE * args.klw
    print(f"[v12b] KL_W = {V5.KL_W:.6f} (×{args.klw})")

    X, y, subj, pair_idx, wid = V5.load_raw_with_pairs(
        n_subjects=args.subjects)
    out_path = os.path.join(V5.RESULTS_DIR, f"eeg_{args.tag}_results.json")
    done = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def save_fn(key, entry):
        done[key] = entry
        json.dump(done, open(out_path, "w"), indent=2)

    for mname in mnames:
        print(f"\n{'=' * 60}\nPROBE: {mname}\n{'=' * 60}", flush=True)
        run_probe_loso(X, y, subj, pair_idx, wid, seeds, args.epochs,
                       mname, done, save_fn, args.tag)
    summarize(done, mnames, args.subjects)


if __name__ == "__main__":
    main()
