#!/bin/bash
#SBATCH --job-name=overthinking
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --qos=regular
#SBATCH --output=logs/slurm-%j.out
#SBATCH -A m5017
#SBATCH -C gpu&hbm80g
#SBATCH --mem 128G

# Arguments
model=$1

# Load necessary modules and activate virtual environment
module load cudatoolkit/12.9
source /pscratch/sd/v/veds12/venv/overthinking/bin/activate

# python benchmark.py run \
#    --model ${model} \
#    --out runs/${model}.jsonl \
#    --dataset gneubig/aime-1983-2024 \
#    --split train --years 2020 2021 2022 2023 2024 \
#    --n 32 \
#    --temperature 0.6 \
#    --max_tokens 65536 \
#    --tensor_parallel_size 4 

# python benchmark.py metrics \
#    --inputs runs/${model}.jsonl \
#    --tau 0.8 \
#    --eps 0.00001 \
#    --out_summary runs/${model}_summary.json

# python benchmark.py run \
#    --model ${model} \
#    --out runs/gpqa/${model}.jsonl  \
#    --dataset Idavidrein/gpqa \
#    --split train \
#    --n 64 \
#    --max_tokens 32768 \
#    --temperature 0.6 \
#    --tensor_parallel_size 4

python benchmark.py metrics \
   --inputs runs/${model}.jsonl \
   --tau 0.8 \
   --eps 0.00001 \
   --out_summary runs/${model}_summary.json


