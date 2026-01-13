# This script generates a SLURM batch script to train a DreamBooth model using the Hugging Face Diffusers library.
# Made to customize hyperparameters easily.

USERNAME = "[USERNAME]"  # Made by [LOCAL_USERNAME]o Greco, University of Bologna, y.2024/2025

### HYPERPARAMETERS

# SLURM job settings
JOB_NAME = "dreambooth_kiki_model"
EMAIL = f"{USERNAME}@unibo.it"
TIME = "4:00:00"        # hh:mm:ss
PARTITION = "l40"       # "l40" or "rtx2080"
NODES = 1
TASKS_PER_NODE = 1
CPUS_PER_TASK = 8
MEMORY = "31G"
OUTPUT_FILE = "dreambooth_kiki_model.out"
GPU = 1                 # Fixed. DO NOT CHANGE.
SCRATCH_DIR = f"/scratch.hpc/{USERNAME}"

# Paths and prompt
MODEL_NAME = "stable-diffusion-v1-5/stable-diffusion-v1-5"
INSTANCE_DIR = f"{SCRATCH_DIR}/kikiPictures"        # Path to the folder with training subject images
OUTPUT_DIR = f"{SCRATCH_DIR}/dreambooth-kiki-model"
TRAIN_SCRIPT = f"{SCRATCH_DIR}/train_dreambooth.py" # Path to the training script train_dreambooth.py
VENV_PYTHON = f"{SCRATCH_DIR}/dreambooth-env/bin/python3"   #Virtual environment

INSTANCE_PROMPT = "a sks cat"

# 2e-6 1100 noTextEncoder good?
# 2e-6 400 trainTextEncoder decent

# Training settings
RESOLUTION = 512
TRAIN_BATCH_SIZE = 1            # Default: 4. Fixed to 1 out of necessity
GRADIENT_ACCUMULATION_STEPS = 1 # Default: 1
LEARNING_RATE = 2e-6            # Default: 5e-6
LR_SCHEDULER = "constant"       # Default: "constant"
LR_WARMUP_STEPS = 0             # Default: 500
MAX_TRAIN_STEPS = 1200           # Default: None (uses num_train_epochs instead, equal by default to 1)
#MIXED_PRECISION = "bf16"       # Default: "None" (choices: "no", "fp16", "bf16"). fp16 is lighter, bf16 is better
SNR_GAMMA = 5.0                # Default: None. Recommended: 5.0. Seems to be worse
CHECKPOINTING_STEPS = 99999999  # Default: 500

#PPL (Prior Preservation Loss) settings
usePPL = True       # flag      # We enable PPL by passing the '--with_prior_preservation' flag to the training script.
PRIOR_LOSS_WEIGHT = 1.0     # Default: 1.0
CLASS_DATA_DIR = f"{SCRATCH_DIR}/catClassPictures"  # Path to the folder with class images
CLASS_PROMPT = "a cat"      # Prompt used for generating class images
NUM_CLASS_IMAGES = 200      # Default: 100. Number of class images needed in CLASS_DATA_DIR

trainTextEncoder = False     # flag  # Enabled with '--train_text_encoder'. Overfits easily.


# Validation
useValidation = False       # flag
VALIDATION_PROMPT = "a sks cat in the sea"
NUM_VALIDATION_IMAGES = 5   # Default: 4
VALIDATION_STEPS = 100      # Default: 100

### COMPOSE SLURM SCRIPT

slurm_lines = [
    "#!/bin/bash",
    f"#SBATCH --job-name={JOB_NAME}",
    f"#SBATCH --mail-type=ALL",
    f"#SBATCH --mail-user={EMAIL}",
    f"#SBATCH --time={TIME}",
    f"#SBATCH --nodes={NODES}",
    f"#SBATCH --ntasks-per-node={TASKS_PER_NODE}",
    f"#SBATCH --cpus-per-task={CPUS_PER_TASK}",
    f"#SBATCH --mem={MEMORY}",
    f"#SBATCH --partition={PARTITION}",
    f"#SBATCH --output={OUTPUT_FILE}",
    f"#SBATCH --chdir={SCRATCH_DIR}",
    f"#SBATCH --gres=gpu:{GPU}",
    "",
    "# Set HF cache to scratch to avoid home quota issues",
    f"export HF_HOME={SCRATCH_DIR}/huggingface",
    f"export TRANSFORMERS_CACHE=$HF_HOME",
    f"export DIFFUSERS_CACHE=$HF_HOME",
    "",
    "# Execute training file with specified parameters"
]

# Build command arguments
cmd_args = [
    f"{VENV_PYTHON} {TRAIN_SCRIPT}",
    f"--pretrained_model_name_or_path={MODEL_NAME}",
    f"--instance_data_dir={INSTANCE_DIR}",
    f"--output_dir={OUTPUT_DIR}",
    f'--instance_prompt="{INSTANCE_PROMPT}"',
    f"--resolution={RESOLUTION}",
    f"--train_batch_size={TRAIN_BATCH_SIZE}",
    f"--gradient_accumulation_steps={GRADIENT_ACCUMULATION_STEPS}",
    f"--learning_rate={LEARNING_RATE}",
    f"--lr_scheduler={LR_SCHEDULER}",
    f"--lr_warmup_steps={LR_WARMUP_STEPS}",
    f"--max_train_steps={MAX_TRAIN_STEPS}",
    #f"--mixed_precision={MIXED_PRECISION}",
    f"--snr_gamma={SNR_GAMMA}",
    f"--checkpointing_steps={CHECKPOINTING_STEPS}"
]
if usePPL:
    cmd_args += [
        f"--with_prior_preservation",   # Enables PPL
        f"--prior_loss_weight={PRIOR_LOSS_WEIGHT}",
        f"--class_data_dir={CLASS_DATA_DIR}",
        f'--class_prompt="{CLASS_PROMPT}"',
        f"--num_class_images={NUM_CLASS_IMAGES}"
    ]
if trainTextEncoder:
    cmd_args += ["--train_text_encoder"]    # Trains the text encoder. Heavy but good for details.
if useValidation:
    cmd_args += [
        f'--validation_prompt="{VALIDATION_PROMPT}"',
        f"--num_validation_images={NUM_VALIDATION_IMAGES}",
        f"--validation_steps={VALIDATION_STEPS}"
    ]

# Add backslashes for line continuation, except for the last argument
for i, arg in enumerate(cmd_args):
    if i < len(cmd_args) - 1:
        slurm_lines.append(f"    {arg} \\")
    else:
        slurm_lines.append(f"    {arg}")

# Write to file
slurm_file = f"{JOB_NAME}.sbatch"
with open(slurm_file, "w") as f:
    f.write("\n".join(slurm_lines))

print(f"SLURM batch script '{slurm_file}' generated successfully.")


# Prepping stuff:
# python3 -m venv dreambooth-env
# pip3 install --upgrade pip --no-cache-dir
# pip3 install torch torchvision --no-cache-dir --index-url https://download.pytorch.org/whl/cu118
# pip3 install --no-cache-dir transformers
# pip3 install --no-cache-dir git+https://github.com/huggingface/diffusers.git
# pip3 install --no-cache-dir accelerate
# pip3 install --no-cache-dir datasets
# pip3 install --no-cache-dir huggingface_hub   

# ssh [USERNAME]@giano.cs.unibo.it
# cd /scratch.hpc/[USERNAME]
# source dreambooth-env/bin/activate        # deactivate

# scp C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg\train_dreambooth.py [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]
# scp C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg\train_dreambooth_customize.py [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]
# scp -r C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg\kikiPictures [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]

# rm -r dreambooth-kiki-model/
# python train_dreambooth_customize.py
# sbatch dreambooth_kiki_model.sbatch
# tail -f /scratch.hpc/[USERNAME]/dreambooth_kiki_model.out

# scp -r [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]/dreambooth-kiki-model C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg
