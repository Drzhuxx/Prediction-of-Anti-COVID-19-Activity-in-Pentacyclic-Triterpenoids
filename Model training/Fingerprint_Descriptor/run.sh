#!/bin/bash
#SBATCH -o slurm.%j.%N.out    
#SBATCH --partition=C064M0256G    # 使用默认分区
#SBATCH -J dealpy
#SBATCH -N 1
#SBATCH --ntasks-per-node=32
#SBATCH --get-user-env 

source activate tf

python train_all_models_Fingerprint_Descriptor.py \
  --input /lustre/home/2011110131/model/train_dataset.xlsx \
  --smiles_col SMILES \
  --label_col Outcome_50 \
  --out_dir /lustre/home/2011110131/model/des/results_fixTest_multiSeed \
  --holdout_frac 0.2 --n_splits 5 --pca_dim 64 \
  --use_rdkit_desc 1 --use_mordred 1 --mordred_ignore_3d 1 \
  --var_high_T 10 --roc_bootstrap 400 \
  --seeds 1,2,3,4,5,6,7,8,9,10 \
  --holdout_seed 202 \
  --fixed_split_cache results_fixTest_multiSeed/fixed_test_smiles.csv







