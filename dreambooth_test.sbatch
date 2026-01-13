#!/bin/bash
#SBATCH --job-name=dreambooth_test
#SBATCH --mail-type=ALL
#SBATCH --mail-user=[LOCAL_USERNAME]@unibo.it
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=31G
#SBATCH --partition=l40
#SBATCH --output=dreambooth_test.out
#SBATCH --chdir=/scratch.hpc/[LOCAL_USERNAME]
#SBATCH --gres=gpu:1

# Set HF cache to scratch to avoid home quota issues
export HF_HOME=/scratch.hpc/[LOCAL_USERNAME]/huggingface
export TRANSFORMERS_CACHE=$HF_HOME
export DIFFUSERS_CACHE=$HF_HOME

# Execute training file
    /scratch.hpc/[LOCAL_USERNAME]/dreambooth-env/bin/python3 /scratch.hpc/[LOCAL_USERNAME]/test_dreambooth.py