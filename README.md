## Stacking Pipeline for Molecular Fingerprints

This project provides a **Stacking model** training and prediction script for bioactivity classification based on molecular fingerprints.  

The repository contains the following core files:

- `stacking_train_all_predict_test.py`: Main training & prediction script  
- `train_dataset.xlsx`: Training dataset (with SMILES and label column)  
- `test_dataset.xlsx`: Test dataset (with SMILES, label column optional)  
- `run.sh`: Example run script  
- `requirements.txt`: Dependency specifications  
- `Model training/`: Folder containing multi-model training scripts and results (see details below)  

---

## 🔧 Environment Setup

It is recommended to use Python 3.9/3.10. Install dependencies with:

```bash
conda create -n stacking python=3.9 -y
conda activate stacking
pip install -r requirements.txt
````

> Note: If `rdkit-pypi` fails to install, use:
>
> ```bash
> conda install -c conda-forge rdkit
> ```

---

## 🚀 Usage

### 1. Run from command line

```bash
python stacking_train_all_predict_test.py \
  --train train_dataset.xlsx \
  --test test_dataset.xlsx \
  --smiles_col SMILES \
  --label_col Outcome_50 \
  --out_dir results_run \
  --n_splits 5 \
  --seed 202 \
  --pca_dim 64
```

### 2. Run with `run.sh`

If using SLURM or a local bash environment:

```bash
bash run.sh
```

---

## 📊 Outputs

After execution, the following will be generated in `--out_dir`:

* **test_preds_stacking.csv / .xlsx**: Test set predictions (probabilities + labels)
* **stacking_train_test_roc.png / stacking_train_test_pr.png**: ROC and PR curves (OOF & Test)
* **stacking_metrics_summary.csv**: Training/Test performance metrics (ACC, PREC, RECALL, F1, AUC, PR_AUC, etc.)
* **scaler.joblib / pca.joblib / base_*.joblib / meta_model.joblib**: Saved model artifacts
* **train_config.json**: Run configuration

---

## 🔬 Extended Experiments: Multi-Model Training

Additional experiments are organized in the `Model training/` folder.
These subfolders contain **multi-model training scripts and corresponding results** for different feature settings:

### 1. `Model training/Fingerprint_Descriptor/`

Experiments using **molecular fingerprints + molecular descriptors**.

* `train_all_models.py`: Script to train and evaluate multiple classifiers (SVM, RF, XGB, KNN, LogReg, AdaBoost, Naive Bayes, Stacking).
* `results/`: Folder containing performance metrics, prediction outputs, and plots.

### 2. `Model training/Fingerprint_Only/`

Experiments using **only molecular fingerprints**.

* `train_all_models.py`: Script to train and evaluate multiple classifiers.
* `results/`: Folder containing performance metrics, prediction outputs, and plots.

These two sets of experiments allow systematic comparison between descriptor-augmented and fingerprint-only feature representations.

---

## 📌 Notes

* **GroupKFold by scaffold** is used to ensure structural disjointness between folds.
* Fingerprints used: **ECFP-2048, MACCS-167, RDKitFP-2048, Pharm2D** (concatenated).
* Descriptor-augmented experiments additionally include RDKit 2D descriptors and Mordred descriptors.

---

## 📂 Repository Structure

```
Prediction-of-Anti-COVID-19-Activity-in-Pentacyclic-Triterpenoids/
│
├── stacking_train_all_predict_test.py
├── train_dataset.xlsx
├── test_dataset.xlsx
├── run.sh
├── requirements.txt
├── README.md
│
└── Model training/
    ├── Fingerprint_Descriptor/
    │   ├── train_all_models.py
    │   └── results/
    │
    └── Fingerprint_Only/
        ├── train_all_models.py
        └── results/
```

