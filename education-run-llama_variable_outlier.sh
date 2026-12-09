#!/bin/bash

#SBATCH --job-name=education-llama-variable
#SBATCH --time=04:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --mail-type=end
#SBATCH --mail-user=hnguye30@villanova.edu

set -euo pipefail

echo "---------- Start job ${SLURM_JOB_ID}"

source /home/hnguye30/miniconda3/etc/profile.d/conda.sh
conda activate topic_new

echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-set by scheduler}"

pip install -e ./BERTopic

output_dir=./education/outlier_variable
mkdir -p "${output_dir}"
python ./education_llama_variable_outlier.py "${output_dir}"
python ./education_statmetrics.py ./education

echo "----------- Job ${SLURM_JOB_ID} complete"
