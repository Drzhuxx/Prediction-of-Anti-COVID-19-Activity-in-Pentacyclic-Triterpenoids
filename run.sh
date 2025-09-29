#!/bin/bash
#SBATCH -o slurm.%j.%N.out    
#SBATCH --partition=C064M0256G    # 使用默认分区
#SBATCH -J dealpy
#SBATCH -N 1
#SBATCH --ntasks-per-node=32
#SBATCH --get-user-env 

source activate tf

python stacking_train_all_predict_test_07.py \
  --train ./train_dataset.xlsx \
  --test  ./test_dataset.xlsx \
  --smiles_col SMILES \
  --label_col Outcome_50 \
  --out_dir results_stacking_paper_50_05725 \
  --n_splits 5 \
  --seed 202 \
  --pca_dim 64






