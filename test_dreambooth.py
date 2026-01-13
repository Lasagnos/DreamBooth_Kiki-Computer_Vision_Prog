# This script tests the fine-tuned DreamBooth model, generating images with a specific prompt.
# Needs to be run after training is complete, with the support script dreambooth_test.sbatch.

from diffusers import StableDiffusionPipeline, DDIMScheduler
import torch
import os

USERNAME = "[USERNAME]"  # Made by [LOCAL_USERNAME]o Greco, University of Bologna, y.2024/2025

# Paths and prompt
SCRATCH_DIR = f"/scratch.hpc/{USERNAME}"
MODEL_PATH = f"{SCRATCH_DIR}/dreambooth-kiki-model"
OUTPUT_DIR = f"{SCRATCH_DIR}/dreambooth-kiki-generated"

PROMPT = "a photo of a sks cat"

os.makedirs(OUTPUT_DIR, exist_ok=True)  # Create output folder if it doesn't exist

# Load the fine-tuned pipeline
pipe = StableDiffusionPipeline.from_pretrained(MODEL_PATH, torch_dtype=torch.float16)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)   # DDIM Scheduler seems to be better for inference
pipe = pipe.to("cuda")

print(f"Generating images in {OUTPUT_DIR} with prompt: '{PROMPT}'...")
# Generate num_img images
num_img = 20
for i in range(num_img):
    image = pipe(
        PROMPT,
        num_inference_steps=100 # Controls denoising. Higher is better but slower
    ).images[0]

    image_path = os.path.join(OUTPUT_DIR, f"generated_{i+1}.png")
    image.save(image_path)
    print(f"Saved {image_path}")

print("All images generated successfully!")

# scp C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg\test_dreambooth.py [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]
# scp C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg\dreambooth_test.sbatch [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]
# sed -i 's/\r$//' dreambooth_test.sbatch

# sbatch dreambooth_test.sbatch
# tail -f /scratch.hpc/[USERNAME]/dreambooth_test.out

# scp -r [USERNAME]@giano.cs.unibo.it:/scratch.hpc/[USERNAME]/dreambooth-kiki-generated C:\Users\[LOCAL_USERNAME]\Desktop\CompVis\CompVisProg