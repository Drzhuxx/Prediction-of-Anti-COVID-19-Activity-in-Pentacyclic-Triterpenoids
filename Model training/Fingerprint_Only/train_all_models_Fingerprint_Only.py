#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Fingerprint-only variant that mirrors the outputs/plots/tables of
paper_pipeline_all_plus_stacking_scaffold_nb_desc_multiseed_FIXED_CLEAN.py,
while making the **feature extraction identical to stacking_train_all_predict_test_07.py**:
only concatenated fingerprints (ECFP-2048, MACCS-167, RDKitFP-2048, Pharm2D).

Key points (unchanged vs. your FIXED_CLEAN baseline):
- Scaffold holdout; option to **fix one Test set** and run multiple seeds to assess stability
- Base models: SVM / RF / AdaBoost / LogReg / KNN / (XGB if installed)
- Stacking: meta = LogisticRegression(class_weight="balanced") trained on OOF base probabilities
- Threshold: chosen on **training OOF** by F1 sweep (0.01–0.99), **not** tuned on Test
- Outputs: identical artifacts — metrics per model (OOF/Test), ROC with 95% CI per model,
  aggregated ROC with 95% CI across seeds, box/bar/Delta(Test-OOF) plots, saved OOF/Test
  probabilities, saved preprocessor/models/meta, config JSON, Test predictions CSV/XLSX
- ROC/PR axes fixed to [0,1]; avoid tight_layout typos

Differences vs. FIXED_CLEAN:
- **No descriptors** (RDKit 2D / Mordred removed). Fingerprints only.
- Preprocessing is StandardScaler -> PCA (no variance gating / NaN fill for bits).
- Stacking construction strictly aligns with stacking_train_all_predict_test_07.py.
"""

import os, argparse, warnings, json, random, gc
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D, Generate
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    roc_auc_score, average_precision_score, accuracy_score, precision_score,
    recall_score, f1_score, balanced_accuracy_score, roc_curve, precision_recall_curve
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

# Optional XGBoost
HAS_XGB = True
try:
    from xgboost import XGBClassifier
except Exception:
    HAS_XGB = False

import joblib

# --------------------- utils ---------------------

def set_seed(seed=202):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
    except Exception:
        pass

def ensure_dir(p): os.makedirs(p, exist_ok=True)

def read_table(path):
    return pd.read_excel(path) if path.lower().endswith((".xlsx",".xls")) else pd.read_csv(path)

def normalize_labels(sr):
    raw = sr.astype(str).str.strip().str.lower()
    out = []
    for v in raw:
        if v in {"active","1","y","yes","true","t"}: out.append(1)
        elif v in {"inactive","0","n","no","false","f"}: out.append(0)
        else:
            try: out.append(1 if float(v)>0 else 0)
            except: out.append(0)
    return np.array(out, dtype=int)

# ----------------- scaffold split -----------------

def scaffold_smiles_from_smi(smi: str):
    m = Chem.MolFromSmiles(str(smi)) if smi is not None else None
    if m is None: return "NONE"
    scaf = MurckoScaffold.GetScaffoldForMol(m)
    return Chem.MolToSmiles(scaf) if scaf is not None else "NONE"


def scaffold_holdout(df, smiles_col, frac=0.2, seed=202):
    scafs = np.array([scaffold_smiles_from_smi(s) for s in df[smiles_col].astype(str)], dtype=object)
    uniq = np.unique(scafs)
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    mask = np.zeros(len(df), dtype=bool)
    n_target = int(round(len(df)*frac))
    for s in uniq:
        idx = np.where(scafs==s)[0]
        if len(idx)==0: continue
        if mask.sum() + len(idx) <= n_target or mask.sum()==0:
            mask[idx] = True
        if mask.sum() >= n_target: break
    te = df.loc[mask].copy().reset_index(drop=True)
    tr = df.loc[~mask].copy().reset_index(drop=True)
    return tr, te

# --------------- fingerprints only ---------------

def bv_to_np(bv, n_bits=None, dtype=np.int8):
    if n_bits is None: n_bits = bv.GetNumBits()
    arr = np.zeros((n_bits,), dtype=dtype)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return arr

def fp_ecfp(m, bits=2048, radius=2):
    if m is None: return np.zeros((bits,), dtype=np.int8)
    try:
        bv = AllChem.GetMorganFingerprintAsBitVect(m, radius=radius, nBits=bits)
    except TypeError:
        bv = AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=bits)
    return bv_to_np(bv, bits)

def fp_maccs(m):
    n_bits = 167
    if m is None: return np.zeros((n_bits,), dtype=np.int8)
    return bv_to_np(MACCSkeys.GenMACCSKeys(m), n_bits)

def fp_rdkitfp(m, bits=2048):
    if m is None: return np.zeros((bits,), dtype=np.int8)
    gen = rdFingerprintGenerator.GetRDKitFPGenerator(maxPath=7, fpSize=bits)
    return bv_to_np(gen.GetFingerprint(m), bits)

def fp_pharm2d(m):
    n_bits = Gobbi_Pharm2D.factory.GetSigSize()
    if m is None: return np.zeros((n_bits,), dtype=np.int8)
    fp = Generate.Gen2DFingerprint(m, Gobbi_Pharm2D.factory)
    arr = np.zeros((n_bits,), dtype=np.int8)
    on = [i for i in list(fp.GetOnBits()) if 0 <= i < n_bits]
    if on:
        arr[np.array(on, dtype=int)] = 1
    return arr


def smiles_to_fps(smi):
    m = Chem.MolFromSmiles(str(smi)) if smi is not None else None
    # 按 stacking_train_all_predict_test_07.py 的顺序拼接
    return np.concatenate([
        fp_ecfp(m),
        fp_maccs(m),
        fp_rdkitfp(m),
        fp_pharm2d(m),
    ]).astype(np.float32)

# --------------------- models ---------------------

def build_base_models(seed):
    base = {
        "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced",
                   C=2.0, gamma="scale", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=800, min_samples_leaf=2,
                   class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
        "AdaBoost": AdaBoostClassifier(n_estimators=600, learning_rate=0.3,
                   algorithm="SAMME", random_state=seed),
        "LogReg": LogisticRegression(max_iter=2000, class_weight="balanced", solver="liblinear", random_state=seed),
        "KNN": KNeighborsClassifier(n_neighbors=7, weights="distance"),
    }
    if HAS_XGB:
        base["XGB"] = XGBClassifier(
            objective="binary:logistic", eval_metric="aucpr",
            max_depth=3, min_child_weight=5, subsample=0.8, colsample_bytree=0.7,
            learning_rate=0.05, n_estimators=600, reg_lambda=2.0, nthread=-1, random_state=seed
        )
    return base

# ------------------- metrics & ROC helpers -------------------

def metrics_at_thr(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    has2 = len(np.unique(y))>1
    return dict(
        ACC=accuracy_score(y, pred),
        PREC=precision_score(y, pred, zero_division=0),
        RECALL=recall_score(y, pred, zero_division=0),
        F1=f1_score(y, pred, zero_division=0),
        BACC=balanced_accuracy_score(y, pred),
        AUC=roc_auc_score(y, p) if has2 else np.nan,
        PR_AUC=average_precision_score(y, p) if has2 else np.nan,
    )

def best_thr_f1(y, p):
    grid = np.linspace(0.01,0.99,99)
    best_t, best_f = 0.5, -1
    for t in grid:
        f = f1_score(y, (p>=t).astype(int), zero_division=0)
        if f > best_f: best_t, best_f = t, f
    return float(best_t), float(best_f)

# ROC with bootstrap CI (single seed)

def roc_ci_bootstrap(y, p, n_boot=200, fpr_grid=None, rng=None):
    y = np.asarray(y).astype(int)
    p = np.asarray(p).astype(float)
    if fpr_grid is None:
        fpr_grid = np.linspace(0,1,101)
    if rng is None:
        rng = np.random.RandomState(42)
    if len(np.unique(y))<2:
        return fpr_grid, np.full_like(fpr_grid, np.nan), np.full_like(fpr_grid, np.nan), np.full_like(fpr_grid, np.nan)
    tpr_boot = []
    n = len(y)
    for _ in range(int(n_boot)):
        idx = rng.randint(0, n, n)
        ys = y[idx]; ps = p[idx]
        if len(np.unique(ys))<2: continue
        fpr, tpr, _ = roc_curve(ys, ps)
        tpr_i = np.interp(fpr_grid, fpr, tpr); tpr_i[0]=0.0; tpr_i[-1]=1.0
        tpr_boot.append(tpr_i)
    if not tpr_boot:
        fpr, tpr, _ = roc_curve(y, p)
        base = np.interp(fpr_grid, fpr, tpr)
        return fpr_grid, base, base, base
    arr = np.vstack(tpr_boot)
    mean = np.nanmean(arr, axis=0)
    lo   = np.nanpercentile(arr, 2.5, axis=0)
    hi   = np.nanpercentile(arr, 97.5, axis=0)
    return fpr_grid, mean, lo, hi

# 聚合多 seed：按固定 fpr 栅格汇总

def roc_ci_across_seeds(list_of_pairs, fpr_grid=None):
    if fpr_grid is None: fpr_grid = np.linspace(0,1,101)
    tprs = []
    for (y, p) in list_of_pairs:
        y = np.asarray(y).astype(int); p = np.asarray(p).astype(float)
        if len(np.unique(y))<2: continue
        fpr, tpr, _ = roc_curve(y, p)
        tpr_i = np.interp(fpr_grid, fpr, tpr); tpr_i[0]=0.0; tpr_i[-1]=1.0
        tprs.append(tpr_i)
    if not tprs:
        return fpr_grid, np.full_like(fpr_grid, np.nan), np.full_like(fpr_grid, np.nan), np.full_like(fpr_grid, np.nan)
    arr = np.vstack(tprs)
    mean = np.nanmean(arr, axis=0)
    lo   = np.nanpercentile(arr, 2.5, axis=0)
    hi   = np.nanpercentile(arr, 97.5, axis=0)
    return fpr_grid, mean, lo, hi

# ------------------- preprocessing -------------------

def fit_transform_train(X_train, pca_dim=64, pca_seed=42):
    scaler = StandardScaler().fit(X_train)
    Xs = scaler.transform(X_train)
    k = max(2, min(int(pca_dim), min(Xs.shape[0], Xs.shape[1])))
    pca = PCA(n_components=k, random_state=int(pca_seed)).fit(Xs)
    Xp = pca.transform(Xs)
    return Xp, scaler, pca

def transform_apply(X, scaler, pca):
    Xs = scaler.transform(X)
    return pca.transform(Xs)

# ------------------- training core -------------------

def train_and_eval_once(df, smiles_col, label_col, out_dir, holdout_frac=0.2, n_splits=5,
                        seed=202, pca_dim=64, roc_bootstrap=200, fixed_test_smiles=None):
    set_seed(seed); ensure_dir(out_dir)

    # 0) 划分：若提供 fixed_test_smiles，则测试集固定；否则按当前 seed 生成
    if fixed_test_smiles is not None:
        mask_te = df[smiles_col].astype(str).isin(set(map(str, fixed_test_smiles)))
        te_df = df.loc[mask_te].copy().reset_index(drop=True)
        tr_df = df.loc[~mask_te].copy().reset_index(drop=True)
    else:
        tr_df, te_df = scaffold_holdout(df, smiles_col=smiles_col, frac=holdout_frac, seed=seed)

    ytr = normalize_labels(tr_df[label_col])
    yte = normalize_labels(te_df[label_col]) if label_col in te_df.columns else None

    # 1) 特征（指纹-only）
    Xtr_raw = np.vstack([smiles_to_fps(s) for s in tr_df[smiles_col].astype(str)]).astype(np.float32)
    Xte_raw = np.vstack([smiles_to_fps(s) for s in te_df[smiles_col].astype(str)]).astype(np.float32)

    # 2) OOF：GroupKFold by scaffold
    groups_tr = np.array([scaffold_smiles_from_smi(s) for s in tr_df[smiles_col].astype(str)], dtype=object)
    gkf = GroupKFold(n_splits=int(n_splits))

    base_model_names = None; oof_prob = {}

    for fold,(idx_tr, idx_va) in enumerate(gkf.split(Xtr_raw, ytr, groups_tr)):
        X_tr, X_va = Xtr_raw[idx_tr], Xtr_raw[idx_va]
        y_tr, y_va = ytr[idx_tr], ytr[idx_va]
        X_tr_pca, scaler, pca = fit_transform_train(X_tr, pca_dim=pca_dim, pca_seed=seed)
        X_va_pca = transform_apply(X_va, scaler, pca)

        base_models = build_base_models(seed + 100 + fold)
        if base_model_names is None:
            base_model_names = list(base_models.keys())
            for nm in base_model_names: oof_prob[nm] = np.zeros(len(ytr), dtype=float)

        for nm, mdl in base_models.items():
            if hasattr(mdl, "random_state"): mdl.random_state = seed + 100 + fold
            mdl.fit(X_tr_pca, y_tr)
            if hasattr(mdl, "predict_proba"):
                prob = mdl.predict_proba(X_va_pca)[:,1]
            elif hasattr(mdl, "decision_function"):
                s = mdl.decision_function(X_va_pca); prob = (s - s.min())/(s.max()-s.min()+1e-12)
            else:
                prob = mdl.predict(X_va_pca).astype(float)
            oof_prob[nm][idx_va] = prob

    # 3) Meta 训练（用 OOF 作为特征）
    X_meta_tr = np.vstack([oof_prob[nm] for nm in base_model_names]).T
    meta = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    meta.fit(X_meta_tr, ytr)
    oof_meta = meta.predict_proba(X_meta_tr)[:,1]

    # 4) 阈值（基于 OOF 的 meta）
    thr_star, f1_star = best_thr_f1(ytr, oof_meta)
    with open(os.path.join(out_dir, "best_threshold.txt"), "w") as f:
        f.write(f"{thr_star:.6f}\n")

    # 5) 保存 OOF 概率
    for nm in base_model_names:
        pd.DataFrame({"y_train": ytr, f"oof_prob_{nm}": oof_prob[nm]}).to_csv(os.path.join(out_dir, f"{nm}_oof_probs.csv"), index=False)
    pd.DataFrame({"y_train": ytr, "oof_prob_meta": oof_meta}).to_csv(os.path.join(out_dir, "stacking_oof_probs.csv"), index=False)

    # 6) 全量训练 → Test 预测
    Xtr_pca, scaler_full, pca_full = fit_transform_train(Xtr_raw, pca_dim=pca_dim, pca_seed=seed)
    Xte_pca = transform_apply(Xte_raw, scaler_full, pca_full)

    # 保存预处理器
    joblib.dump({"scaler":scaler_full, "pca":pca_full}, os.path.join(out_dir, "preproc.joblib"))

    base_full = build_base_models(seed + 4242)
    test_prob = {}
    for nm, mdl in base_full.items():
        if hasattr(mdl, "random_state"): mdl.random_state = seed + 4242
        mdl.fit(Xtr_pca, ytr)
        if hasattr(mdl, "predict_proba"):
            test_prob[nm] = mdl.predict_proba(Xte_pca)[:,1]
        elif hasattr(mdl, "decision_function"):
            s = mdl.decision_function(Xte_pca); test_prob[nm] = (s - s.min())/(s.max()-s.min()+1e-12)
        else:
            test_prob[nm] = mdl.predict(Xte_pca).astype(float)

    X_meta_te = np.vstack([test_prob[nm] for nm in base_model_names]).T
    prob_te_meta = meta.predict_proba(X_meta_te)[:,1]

    # 7) 指标汇总（统一使用 thr_star）+ 保存 Test 概率用于聚合 ROC
    rows = []
    def add_row(name, y_true, p, set_name):
        m = metrics_at_thr(y_true, p, thr_star)
        rows.append({"Model": name, "Set": set_name, **m})

    for nm in base_model_names:
        add_row(nm, ytr, oof_prob[nm], "OOF")
    add_row("Stacking", ytr, oof_meta, "OOF")

    if yte is not None and len(yte)>0:
        for nm in base_model_names:
            add_row(nm, yte, test_prob[nm], "Test")
            pd.DataFrame({"y_test": yte, f"test_prob_{nm}": test_prob[nm]}).to_csv(os.path.join(out_dir, f"{nm}_test_probs.csv"), index=False)
        add_row("Stacking", yte, prob_te_meta, "Test")
        pd.DataFrame({"y_test": yte, "test_prob_meta": prob_te_meta}).to_csv(os.path.join(out_dir, "stacking_test_probs.csv"), index=False)

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)

    # 8) 单次运行：各模型 ROC + 95%CI（OOF & Test）
    fpr_grid = np.linspace(0,1,101)
    models_for_plot = list(base_model_names) + ["Stacking"]
    oof_all = {m: (ytr, oof_prob[m] if m in oof_prob else oof_meta) for m in models_for_plot}
    test_all = {}
    if yte is not None and len(yte)>0:
        for m in base_model_names: test_all[m] = (yte, test_prob[m])
        test_all["Stacking"] = (yte, prob_te_meta)

    for m in models_for_plot:
        y_oof, p_oof = oof_all[m]
        fpr, mean, lo, hi = roc_ci_bootstrap(y_oof, p_oof, n_boot=roc_bootstrap, fpr_grid=fpr_grid, rng=np.random.RandomState(seed+7))
        auc_oof = roc_auc_score(y_oof, p_oof) if len(np.unique(y_oof))>1 else np.nan
        plt.figure(figsize=(6,5), dpi=300)
        plt.plot(fpr, mean, label=f"OOF (AUC={auc_oof:.3f})", lw=2)
        plt.fill_between(fpr, lo, hi, alpha=0.2)
        if m in test_all:
            y_te, p_te = test_all[m]
            fpr2, mean2, lo2, hi2 = roc_ci_bootstrap(y_te, p_te, n_boot=roc_bootstrap, fpr_grid=fpr_grid, rng=np.random.RandomState(seed+13))
            auc_te = roc_auc_score(y_te, p_te) if len(np.unique(y_te))>1 else np.nan
            plt.plot(fpr2, mean2, label=f"Test (AUC={auc_te:.3f})", lw=2)
            plt.fill_between(fpr2, lo2, hi2, alpha=0.2)
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.xlim(0,1); plt.ylim(0,1)
        plt.title(f"ROC + 95%CI - {m}"); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir, f"roc_ci_{m}.png")); plt.close()

    # 9) Stacking 的基础 ROC/PR（无 CI 的对比图）
    if yte is not None and len(yte)>0:
        fpr_tr,tpr_tr,_ = roc_curve(ytr, oof_meta)
        fpr_te,tpr_te,_ = roc_curve(yte, prob_te_meta)
        auc_tr = roc_auc_score(ytr, oof_meta) if len(np.unique(ytr))>1 else np.nan
        auc_te = roc_auc_score(yte, prob_te_meta) if len(np.unique(yte))>1 else np.nan
        plt.figure(figsize=(6,5), dpi=300)
        plt.plot(fpr_tr,tpr_tr,"--",lw=2,label=f"OOF (AUC={auc_tr:.2f})")
        plt.plot(fpr_te,tpr_te,"-", lw=2,label=f"Test (AUC={auc_te:.2f})")
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.xlim(0,1); plt.ylim(0,1)
        plt.title("ROC - Stacking"); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(os.path.join(out_dir,"stacking_train_test_roc.png")); plt.close()

        prec_tr,rec_tr,_ = precision_recall_curve(ytr, oof_meta)
        prec_te,rec_te,_ = precision_recall_curve(yte, prob_te_meta)
        ap_tr = average_precision_score(ytr, oof_meta) if len(np.unique(ytr))>1 else np.nan
        ap_te = average_precision_score(yte, prob_te_meta) if len(np.unique(yte))>1 else np.nan
        plt.figure(figsize=(6,5), dpi=300)
        plt.plot(rec_tr,prec_tr,"--",lw=2,label=f"OOF (AP={ap_tr:.2f})")
        plt.plot(rec_te,prec_te,"-", lw=2,label=f"Test (AP={ap_te:.2f})")
        plt.xlabel("Recall"); plt.ylabel("Precision"); plt.xlim(0,1); plt.ylim(0,1)
        plt.title("PR - Stacking")
        plt.legend(loc="lower left"); plt.tight_layout()
        plt.savefig(os.path.join(out_dir,"stacking_train_test_pr.png")); plt.close()

    # 10) 保存模型（用于重现）
    for nm, mdl in base_full.items(): joblib.dump(mdl, os.path.join(out_dir, f"base_{nm}.joblib"))
    joblib.dump(meta, os.path.join(out_dir, "meta_model.joblib"))

    # 11) 记录配置
    with open(os.path.join(out_dir, "train_config.json"), "w") as f:
        json.dump({
            "seed": seed, "holdout_frac": holdout_frac, "n_splits": n_splits,
            "pca_dim": pca_dim, "best_threshold": float(thr_star),
            "has_xgb": bool(HAS_XGB),
            "features": "fingerprints_only (ECFP2048 + MACCS167 + RDKitFP2048 + Pharm2D)",
        }, f, indent=2)

    # 12) 导出测试集预测（若有标签则另存概率）
    out = te_df.copy()
    for nm in base_model_names:
        out[f"prob_{nm}"] = test_prob.get(nm, np.nan)
    out["prob_stacking"] = prob_te_meta
    out["pred_stacking"] = (prob_te_meta >= thr_star).astype(int)
    out.to_csv(os.path.join(out_dir, "test_preds_stacking.csv"), index=False)
    try: out.to_excel(os.path.join(out_dir, "test_preds_stacking.xlsx"), index=False)
    except Exception: pass

    return os.path.join(out_dir, "metrics_summary.csv")

# ------------------- aggregation (multi-seed) -------------------

def _order(names):
    names = list(names)
    return [n for n in names if n!="Stacking"] + (["Stacking"] if "Stacking" in names else [])


def aggregate_and_plot(out_dirs, out_root):
    rows = []
    for d in out_dirs:
        p = os.path.join(d, "metrics_summary.csv")
        if os.path.exists(p):
            df = pd.read_csv(p); df["seed_dir"] = os.path.basename(d)
            rows.append(df)
    if not rows:
        print("[WARN] 没有找到 metrics_summary.csv"); return

    all_df = pd.concat(rows, ignore_index=True)
    all_df.to_csv(f"{out_root}_metrics_all_seeds_long.csv", index=False)

    metrics = ["ACC","PREC","RECALL","F1","BACC","AUC","PR_AUC"]
    g = all_df.groupby(["Model", "Set"])[metrics].agg(['mean','std','count']).reset_index()

    # flatten multi-index columns safely
    new_cols = []
    for c in g.columns:
        if isinstance(c, tuple):
            if (c[0] in ("Model","Set")) and (c[1] == "" or c[1] is None):
                new_cols.append(c[0])
            elif c[0] in metrics:
                new_cols.append(f"{c[0]}_{c[1]}")
            else:
                new_cols.append("_".join([x for x in c if x]))
        else:
            new_cols.append(c)
    stat = g.copy(); stat.columns = new_cols

    for m in metrics:
        mu = stat[f"{m}_mean"].values; sd = stat[f"{m}_std"].values; n = stat[f"{m}_count"].values.astype(float)
        se = sd/np.sqrt(np.maximum(n,1))
        stat[f"{m}_ci_low"]  = mu - 1.96*se
        stat[f"{m}_ci_high"] = mu + 1.96*se
    stat.to_csv(f"{out_root}_metrics_mean_sd_ci.csv", index=False)

    # 条形 + 箱线 + Δ
    for metric in ["AUC","PR_AUC","F1"]:
        for s in ["OOF","Test"]:
            sub = stat[stat["Set"]==s].copy(); order = _order(sub["Model"].unique())
            sub = sub.set_index("Model").loc[order].reset_index()
            x = np.arange(len(sub)); y = sub[f"{metric}_mean"].values
            ylo = sub[f"{metric}_ci_low"].values; yhi = sub[f"{metric}_ci_high"].values
            err = np.vstack([y - ylo, yhi - y])
            plt.figure(figsize=(10,5), dpi=300)
            plt.bar(x, y)
            plt.errorbar(x, y, yerr=err, fmt="none", elinewidth=1.5, capsize=4)
            plt.xticks(x, sub["Model"]); plt.ylabel(metric); plt.title(f"{metric} mean±95%CI ({s})")
            plt.tight_layout(); plt.savefig(f"{out_root}_agg_{metric}_{s}_bar_ci.png"); plt.close()
        for s in ["OOF","Test"]:
            sub = all_df[all_df["Set"]==s].copy(); order = _order(sub["Model"].unique())
            data = [sub[sub["Model"]==m][metric].values for m in order]
            plt.figure(figsize=(10,5), dpi=300)
            plt.boxplot(data, labels=order, showfliers=False)
            plt.ylabel(metric); plt.title(f"{metric} distribution over seeds ({s})")
            plt.tight_layout(); plt.savefig(f"{out_root}_agg_{metric}_{s}_box.png"); plt.close()
        models = _order(sorted(all_df["Model"].unique()))
        plt.figure(figsize=(10,5), dpi=300)
        for i, m in enumerate(models, start=1):
            oof = all_df[(all_df["Model"]==m) & (all_df["Set"]=="OOF")]
            te  = all_df[(all_df["Model"]==m) & (all_df["Set"]=="Test")]
            n = min(len(oof), len(te))
            if n==0: continue
            delta = te.iloc[:n][metric].values - oof.iloc[:n][metric].values
            x = np.random.normal(i, 0.04, size=len(delta))
            plt.scatter(x, delta, alpha=0.6, s=15)
            mu, sd, n_ = np.mean(delta), np.std(delta, ddof=1), len(delta)
            se = sd/np.sqrt(max(n_,1)); ci = 1.96*se
            plt.errorbar(i, mu, yerr=ci, fmt='o', color='red', capsize=4)
        plt.xticks(range(1,len(models)+1), models); plt.axhline(0, color="k", ls="--", lw=1)
        plt.ylabel(f"{metric} (Test - OOF)"); plt.title(f"Delta({metric}) across seeds")
        plt.tight_layout(); plt.savefig(f"{out_root}_delta_{metric}_scatter_ci.png"); plt.close()

    # 聚合 ROC（每个模型 & 汇总）
    fpr_grid = np.linspace(0,1,101)
    models = _order(sorted(all_df["Model"].unique()))
    for m in models:
        pairs_oof, pairs_test = [], []
        for d in out_dirs:
            if m == "Stacking":
                p_oof = os.path.join(d, "stacking_oof_probs.csv"); p_test= os.path.join(d, "stacking_test_probs.csv")
                if os.path.exists(p_oof):
                    df_o = pd.read_csv(p_oof)
                    if "oof_prob_meta" in df_o.columns: pairs_oof.append((df_o["y_train"].values, df_o["oof_prob_meta"].values))
                if os.path.exists(p_test):
                    df_t = pd.read_csv(p_test)
                    if "test_prob_meta" in df_t.columns: pairs_test.append((df_t["y_test"].values, df_t["test_prob_meta"].values))
            else:
                p_oof = os.path.join(d, f"{m}_oof_probs.csv"); p_test= os.path.join(d, f"{m}_test_probs.csv")
                if os.path.exists(p_oof):
                    df_o = pd.read_csv(p_oof); col = [c for c in df_o.columns if c.startswith("oof_prob_")]
                    if col: pairs_oof.append((df_o["y_train"].values, df_o[col[0]].values))
                if os.path.exists(p_test):
                    df_t = pd.read_csv(p_test); col = [c for c in df_t.columns if c.startswith("test_prob_")]
                    if col: pairs_test.append((df_t["y_test"].values, df_t[col[0]].values))
        fpr, mean, lo, hi = roc_ci_across_seeds(pairs_oof, fpr_grid=fpr_grid)
        plt.figure(figsize=(6,5), dpi=300)
        if not np.all(np.isnan(mean)):
            plt.plot(fpr, mean, lw=2, label="OOF mean"); plt.fill_between(fpr, lo, hi, alpha=0.2)
        fpr2, mean2, lo2, hi2 = roc_ci_across_seeds(pairs_test, fpr_grid=fpr_grid)
        if not np.all(np.isnan(mean2)):
            plt.plot(fpr2, mean2, lw=2, label="Test mean"); plt.fill_between(fpr2, lo2, hi2, alpha=0.2)
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.xlim(0,1); plt.ylim(0,1)
        plt.title(f"Aggregated ROC + 95%CI over seeds - {m}"); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(f"{out_root}_agg_ROC_{m}_mean_CI.png"); plt.close()

    for s in ["OOF","Test"]:
        plt.figure(figsize=(7,6), dpi=300)
        for m in models:
            pairs = []
            for d in out_dirs:
                if m == "Stacking":
                    pth = os.path.join(d, "stacking_oof_probs.csv" if s=="OOF" else "stacking_test_probs.csv")
                    if os.path.exists(pth):
                        dfp = pd.read_csv(pth)
                        col = "oof_prob_meta" if s=="OOF" else "test_prob_meta"
                        ycol = "y_train" if s=="OOF" else "y_test"
                        if col in dfp.columns: pairs.append((dfp[ycol].values, dfp[col].values))
                else:
                    pth = os.path.join(d, f"{m}_oof_probs.csv" if s=="OOF" else f"{m}_test_probs.csv")
                    if os.path.exists(pth):
                        dfp = pd.read_csv(pth)
                        col = [c for c in dfp.columns if c.startswith("oof_prob_") or c.startswith("test_prob_")]
                        if col:
                            ycol = "y_train" if s=="OOF" else "y_test"
                            pairs.append((dfp[ycol].values, dfp[col[0]].values))
            fpr, mean, lo, hi = roc_ci_across_seeds(pairs, fpr_grid=fpr_grid)
            if np.all(np.isnan(mean)): continue
            plt.plot(fpr, mean, lw=2, label=m); plt.fill_between(fpr, lo, hi, alpha=0.08)
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.xlim(0,1); plt.ylim(0,1)
        plt.title(f"Aggregated ROC over seeds (with 95%CI) - {s}")
        plt.legend(loc="lower right", ncol=2)
        plt.tight_layout(); plt.savefig(f"{out_root}_agg_ROC_all_models_{s}_mean_CI.png"); plt.close()

# ------------------- CLI -------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--smiles_col", default="SMILES")
    ap.add_argument("--label_col",  default="Outcome_80")
    ap.add_argument("--out_dir",    required=True)
    ap.add_argument("--holdout_frac", type=float, default=0.2)
    ap.add_argument("--n_splits", type=int, default=5)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--pca_dim", type=int, default=64)
    ap.add_argument("--roc_bootstrap", type=int, default=200, help="单次运行绘制 ROC 置信带的 bootstrap 次数")
    ap.add_argument("--seeds", type=str, default="", help="多种子列表，如 '1,2,3,...'")
    # 固定一次测试集
    ap.add_argument("--holdout_seed", type=int, default=None, help="固定测试集的随机种子（仅多种子时生效）")
    ap.add_argument("--fixed_split_cache", type=str, default=None, help="保存/读取固定测试 SMILES 的CSV路径")
    args = ap.parse_args()

    df = read_table(args.input)
    if args.smiles_col not in df.columns or args.label_col not in df.columns:
        raise ValueError("输入表缺少 SMILES 或 标签列")

    # 单种子
    if not args.seeds.strip():
        ensure_dir(args.out_dir)
        train_and_eval_once(
            df, args.smiles_col, args.label_col, args.out_dir,
            holdout_frac=args.holdout_frac, n_splits=args.n_splits,
            seed=args.seed, pca_dim=args.pca_dim, roc_bootstrap=args.roc_bootstrap,
            fixed_test_smiles=None,
        )
        return

    # 多种子：固定一次测试集
    seeds = [int(s) for s in args.seeds.split(',') if s.strip()]
    ensure_dir(args.out_dir)

    fixed_test_smiles = None
    cache_path = args.fixed_split_cache
    if cache_path and os.path.exists(cache_path):
        fixed_test_smiles = pd.read_csv(cache_path)["SMILES"].astype(str).tolist()
        print(f"[Fixed] 读取固定测试集 SMILES: {len(fixed_test_smiles)} from {cache_path}")
    else:
        hs = args.holdout_seed if args.holdout_seed is not None else (args.seed if args.seed is not None else 202)
        tr_tmp, te_tmp = scaffold_holdout(df, smiles_col=args.smiles_col, frac=args.holdout_frac, seed=hs)
        fixed_test_smiles = te_tmp[args.smiles_col].astype(str).tolist()
        if cache_path:
            cache_dir = os.path.dirname(cache_path)
            if cache_dir and not os.path.exists(cache_dir):
                os.makedirs(cache_dir, exist_ok=True)
            pd.DataFrame({"SMILES":fixed_test_smiles}).to_csv(cache_path, index=False)
            print(f"[Fixed] 固定测试集 SMILES 已写入: {cache_path}  (N={len(fixed_test_smiles)})")

    out_dirs = []
    for s in seeds:
        od = f"{args.out_dir}_seed{s}"
        ensure_dir(od)
        print(f"\n===== RUN seed {s} -> {od} =====")
        train_and_eval_once(
            df, args.smiles_col, args.label_col, od,
            holdout_frac=args.holdout_frac, n_splits=args.n_splits,
            seed=s, pca_dim=args.pca_dim, roc_bootstrap=args.roc_bootstrap,
            fixed_test_smiles=fixed_test_smiles,
        )
        out_dirs.append(od); gc.collect()

    aggregate_and_plot(out_dirs, args.out_dir)

if __name__ == "__main__":
    main()

