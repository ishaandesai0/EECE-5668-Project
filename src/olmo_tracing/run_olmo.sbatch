#!/bin/bash
#SBATCH --job-name=olmo2-gen
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/olmo_%j.out
# Set --time after the throughput benchmark (ETA is printed per batch). The gpu partition allows up to
# 8:00:00; gpu-short / gpu-interactive stop at 2:00:00. The script is resumable, so if the job hits
# its time limit just resubmit and it continues where it stopped.
# Before submitting:  mkdir -p logs   (sbatch fails if the output folder is missing)

module load python/3.13.5 cuda/12.8.0
cd ~/EECE5668/EECE-5668-Project
source venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())"
python src/olmo_tracing/generate.py --stages base sft dpo instruct --k 5 --batch-size 48
