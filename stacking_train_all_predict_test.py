#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os, argparse, warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D, Generate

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

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

HAS_XGB = True
try:
    from xgboost import XGBClassifier
except Exception:
    HAS_XGB = False

PALETTE_STACK = "#F2C3CB"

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

def mol_from_smiles(s):
    try: return Chem.MolFromSmiles(str(s))
    except Exception: return None

def scaffold_of(smi):
    m = mol_from_smiles(smi)
    if m is None: return "NONE"
    scaf = MurckoScaffold.GetScaffoldForMol(m)
    return Chem.MolToSmiles(scaf) if scaf is not None else "NONE"

# ========= 指纹（与 rf 版保持一致）=========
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
    if on: arr[np.array(on, dtype=int)] = 1
    return arr

def smiles_to_feat(smi):
    m = mol_from_smiles(smi)
    if m is None:
        return np.zeros(2048+167+2048+Gobbi_Pharm2D.factory.GetSigSize(), dtype=np.int8)
    return np.concatenate([fp_ecfp(m), fp_maccs(m), fp_rdkitfp(m), fp_pharm2d(m)])

def featurize(smiles):
    return np.vstack([smiles_to_feat(s) for s in smiles]).astype(np.float32)

# ========= 评估与绘图（与 rf 版保持一致）=========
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

def style_axes_01():
    ax = plt.gca()
    for side in ["top","right","bottom","left"]:
        ax.spines[side].set_linewidth(1.5)
    plt.xlim(0,1); plt.ylim(0,1); plt.tick_params(axis='both', labelsize=11)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="train_dataset (xlsx/csv) — 241分子")
    ap.add_argument("--test",  required=True, help="test_dataset  (xlsx/csv)")
    ap.add_argument("--smiles_col", default="SMILES")
    ap.add_argument("--label_col",  default="Outcome_80")
    ap.add_argument("--out_dir",    required=True)
    ap.add_argument("--n_splits", type=int, default=5, help="GroupKFold 折数（训练端 OOF）")
    ap.add_argument("--seed",     type=int, default=202)
    ap.add_argument("--pca_dim",  type=int, default=64, help="Scaler+PCA 维度")
    # —— 删除了 --threshold 参数，阈值固定为 0.7 ——
    args = ap.parse_args()

    ensure_dir(args.out_dir)

    # 1) 读数据
    dtr = read_table(args.train)
    dte = read_table(args.test)
    if args.smiles_col not in dtr.columns or args.label_col not in dtr.columns:
        raise ValueError("训练集缺少 SMILES 或 标签列")
    if args.smiles_col not in dte.columns:
        raise ValueError("测试集缺少 SMILES 列")

    ytr = normalize_labels(dtr[args.label_col])

    # 2) 特征
    print("[Featurize] Train/Test ...")
    Xtr = featurize(dtr[args.smiles_col].astype(str).values)
    Xte = featurize(dte[args.smiles_col].astype(str).values)
    print(f"Train: X={Xtr.shape}  Test: X={Xte.shape}")

    groups_tr = np.array([scaffold_of(s) for s in dtr[args.smiles_col].astype(str)], dtype=object)

    # ========= 构建基学习器（Stacking 的基座；保持与此前一致的参数）=========
    def build_base_models(seed):
        base = {
            "SVM": SVC(kernel="rbf", probability=True, class_weight="balanced",
                       C=2.0, gamma="scale", random_state=seed),
            "RF": RandomForestClassifier(n_estimators=1000, min_samples_leaf=2,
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
                learning_rate=0.05, n_estimators=800, reg_lambda=2.0, nthread=-1, random_state=seed
            )
        return base

    # 3) 使用 GroupKFold 产生基学习器 OOF 概率 → 组成 meta 训练特征
    print("[OOF] GroupKFold for base learners ...")
    gkf = GroupKFold(n_splits=args.n_splits)
    base_model_names = None
    oof_dict = None  # name -> np.array(len_train)

    for fold,(idx_tr,idx_va) in enumerate(gkf.split(Xtr, ytr, groups_tr)):
        X_tr, X_va = Xtr[idx_tr], Xtr[idx_va]
        y_tr, y_va = ytr[idx_tr], ytr[idx_va]

        scaler = StandardScaler().fit(X_tr)
        X_tr_s, X_va_s = scaler.transform(X_tr), scaler.transform(X_va)

        k = max(2, min(args.pca_dim, min(X_tr_s.shape[0], X_tr_s.shape[1])))
        pca = PCA(n_components=k, random_state=args.seed).fit(X_tr_s)
        X_tr_p, X_va_p = pca.transform(X_tr_s), pca.transform(X_va_s)

        base_models = build_base_models(args.seed + 100 + fold)
        if base_model_names is None:
            base_model_names = list(base_models.keys())
            oof_dict = {nm: np.zeros(len(ytr), dtype=float) for nm in base_model_names}

        for nm, mdl in base_models.items():
            if hasattr(mdl, "random_state"): mdl.random_state = args.seed + 100 + fold
            mdl.fit(X_tr_p, y_tr)
            if hasattr(mdl, "predict_proba"):
                prob = mdl.predict_proba(X_va_p)[:,1]
            elif hasattr(mdl, "decision_function"):
                s = mdl.decision_function(X_va_p); prob = (s-s.min())/(s.max()-s.min()+1e-12)
            else:
                prob = mdl.predict(X_va_p).astype(float)
            oof_dict[nm][idx_va] = prob

    # 4) 训练 meta（LogisticRegression）并得到 OOF 概率（用作画图/记录）
    X_meta_tr = np.vstack([oof_dict[nm] for nm in base_model_names]).T
    meta = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)
    meta.fit(X_meta_tr, ytr)
    oof_meta = meta.predict_proba(X_meta_tr)[:,1]

    # 5) 阈值：固定为 0.5725不再使用 OOF 搜索）
    auto_thr, auto_f1 = best_thr_f1(ytr, oof_meta)  # 仅用于日志展示
    final_thr = 0.5725
    print(f"[THR] chosen_thr={final_thr:.3f}  (auto_bestF1_thr={auto_thr:.3f}, OOF_F1={auto_f1:.3f}, NOTE: fixed 0.5725)")
    with open(os.path.join(args.out_dir, "best_threshold.txt"), "w") as f:
        f.write(f"{final_thr:.6f}\n")

    # 保存各基学习器 OOF 与 meta OOF
    for nm in base_model_names:
        pd.DataFrame({"y_train": ytr, f"oof_prob_{nm}": oof_dict[nm]}).to_csv(
            os.path.join(args.out_dir, f"{nm}_oof_probs.csv"), index=False
        )
    pd.DataFrame({"y_train": ytr, "oof_prob_meta": oof_meta}).to_csv(
        os.path.join(args.out_dir, "stacking_oof_probs.csv"), index=False
    )

    # 6) 全量训练各基学习器 → 生成 Test 概率 → Meta 预测
    scaler_f = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler_f.transform(Xtr), scaler_f.transform(Xte)
    k = max(2, min(args.pca_dim, min(Xtr_s.shape[0], Xtr_s.shape[1])))
    pca_f = PCA(n_components=k, random_state=args.seed).fit(Xtr_s)
    Xtr_p, Xte_p = pca_f.transform(Xtr_s), pca_f.transform(Xte_s)

    base_full = build_base_models(args.seed + 4242)
    test_prob_dict = {}
    for nm, mdl in base_full.items():
        if hasattr(mdl, "random_state"): mdl.random_state = args.seed + 4242
        mdl.fit(Xtr_p, ytr)
        if hasattr(mdl, "predict_proba"):
            test_prob_dict[nm] = mdl.predict_proba(Xte_p)[:,1]
        elif hasattr(mdl, "decision_function"):
            s = mdl.decision_function(Xte_p); test_prob_dict[nm] = (s-s.min())/(s.max()-s.min()+1e-12)
        else:
            test_prob_dict[nm] = mdl.predict(Xte_p).astype(float)

    X_meta_te = np.vstack([test_prob_dict[nm] for nm in base_model_names]).T
    prob_te_meta = meta.predict_proba(X_meta_te)[:,1]
    pred_te_meta = (prob_te_meta >= final_thr).astype(int)

    # 7) 如 test 带标签，评估并画图
    has_test_label = args.label_col in dte.columns
    if has_test_label:
        yte = normalize_labels(dte[args.label_col])

        # ROC
        fpr_tr,tpr_tr,_ = roc_curve(ytr, oof_meta)
        fpr_te,tpr_te,_ = roc_curve(yte, prob_te_meta)
        auc_tr = roc_auc_score(ytr, oof_meta) if len(np.unique(ytr))>1 else np.nan
        auc_te = roc_auc_score(yte, prob_te_meta) if len(np.unique(yte))>1 else np.nan
        plt.figure(figsize=(6,5), dpi=300)
        plt.plot(fpr_tr,tpr_tr,"--",lw=2,color=PALETTE_STACK,label=f"Train-OOF (AUC={auc_tr:.2f})")
        plt.plot(fpr_te,tpr_te,"-", lw=2,color=PALETTE_STACK,label=f"Test (AUC={auc_te:.2f})")
        plt.plot([0,1],[0,1],"k--",lw=1)
        plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
        plt.title("ROC - Stacking"); style_axes_01(); plt.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(os.path.join(args.out_dir,"stacking_train_test_roc.png")); plt.close()

        # PR
        prec_tr,rec_tr,_ = precision_recall_curve(ytr, oof_meta)
        prec_te,rec_te,_ = precision_recall_curve(yte, prob_te_meta)
        ap_tr = average_precision_score(ytr, oof_meta) if len(np.unique(ytr))>1 else np.nan
        ap_te = average_precision_score(yte, prob_te_meta) if len(np.unique(yte))>1 else np.nan
        plt.figure(figsize=(6,5), dpi=300)
        plt.plot(rec_tr,prec_tr,"--",lw=2,color=PALETTE_STACK,label=f"Train-OOF (AP={ap_tr:.2f})")
        plt.plot(rec_te,prec_te,"-", lw=2,color=PALETTE_STACK,label=f"Test (AP={ap_te:.2f})")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title("PR - Stacking"); style_axes_01(); plt.legend(loc="lower left")
        plt.tight_layout(); plt.savefig(os.path.join(args.out_dir,"stacking_train_test_pr.png")); plt.close()

        # 指标汇总
        oof_m = metrics_at_thr(ytr, oof_meta, final_thr)
        te_m  = metrics_at_thr(yte, prob_te_meta, final_thr)
        summary = [
            {"Set":"OOF",  **oof_m, "thr":final_thr},
            {"Set":"Test", **te_m,  "thr":final_thr},
        ]
        pd.DataFrame(summary).to_csv(os.path.join(args.out_dir,"stacking_metrics_summary.csv"), index=False)

    # 8) 导出测试集预测 —— 同时 CSV 和 XLSX
    out = dte.copy()
    out["prob_stacking"] = prob_te_meta
    out["pred_stacking"] = pred_te_meta
    out_csv  = os.path.join(args.out_dir,"test_preds_stacking.csv")
    out_xlsx = os.path.join(args.out_dir,"test_preds_stacking.xlsx")
    out.to_csv(out_csv, index=False)
    try:
        out.to_excel(out_xlsx, index=False)
    except Exception as e:
        print(f"[WARN] 写入 XLSX 失败：{e}")
    print(f"[SAVED] {os.path.basename(out_csv)}  rows={len(out)}")
    if os.path.exists(out_xlsx):
        print(f"[SAVED] {os.path.basename(out_xlsx)}  rows={len(out)}")

    # 9) 保存预处理与模型
    try:
        import joblib
        joblib.dump(scaler_f, os.path.join(args.out_dir, "scaler.joblib"))
        joblib.dump(pca_f,    os.path.join(args.out_dir, "pca.joblib"))
        joblib.dump(meta,     os.path.join(args.out_dir, "meta_model.joblib"))
        for nm, mdl in base_full.items():
            joblib.dump(mdl, os.path.join(args.out_dir, f"base_{nm}.joblib"))
        with open(os.path.join(args.out_dir,"train_config.json"),"w") as f:
            json.dump({
                "seed": args.seed,
                "pca_dim": int(k),
                "n_splits": args.n_splits,
                "chosen_threshold": final_thr,
                "auto_bestF1_threshold": auto_thr,
                "base_models": base_model_names
            }, f, indent=2)
        print(f"[SAVED] scaler/pca/base_models/meta/config to {args.out_dir}")
    except Exception as e:
        print(f"[WARN] joblib 保存失败: {e}")

    print("[DONE]")

if __name__ == "__main__":
    main()

