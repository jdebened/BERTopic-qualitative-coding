#!/bin/bash

#SBATCH --job-name=education-llama-fixed
#SBATCH --time=12:00:00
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

fixed_topics=(5 10 15 20 25 30)
for nr_topics in "${fixed_topics[@]}"; do
    output_dir="./education/outlier_${nr_topics}"
    mkdir -p "${output_dir}"
    python ./education_llama_fixed_outlier.py \
        "${output_dir}" \
        --nr-topics "${nr_topics}"
done

python ./education_statmetrics.py ./education

echo "----------- Job ${SLURM_JOB_ID} complete"
