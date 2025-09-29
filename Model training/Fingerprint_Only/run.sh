#!/bin/bash
#SBATCH -o slurm.%j.%N.out    
#SBATCH --partition=C064M0256G    # 使用默认分区
#SBATCH -J dealpy
#SBATCH -N 1
#SBATCH --ntasks-per-node=32
#SBATCH --get-user-env 

source activate tf

python train_all_models_Fingerprint_Only.py \
  --input ../train_dataset.xlsx \
  --smiles_col SMILES \
  --label_col Outcome_50 \
  --out_dir results_fp_only_fixTest \
  --holdout_frac 0.2 \
  --n_splits 5 \
  --seeds 1,2,3,4,5,6,7,8,9,10 \
  --holdout_seed 202 \
  --fixed_split_cache results_fp_only_fixTest/fixed_test_smiles.csv \
  --pca_dim 64 \
  --roc_bootstrap 400






