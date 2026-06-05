# src/load_detr.py
import os
import sys
import subprocess
from pathlib import Path

# Define your local working directory
WORKING_DIR = Path.cwd() / "detr_repo"
WORKING_DIR.mkdir(exist_ok=True)

# 1. Clone the repository if it doesn't already exist
if not (WORKING_DIR / ".git").exists():
    print(f"Cloning DETR repository into {WORKING_DIR}...")
    subprocess.run(["git", "clone", "https://github.com/facebookresearch/detr.git", str(WORKING_DIR)], check=True)
    print("Clone complete.")
else:
    print(f"DETR repository already exists at {WORKING_DIR}")

# 2. Add the cloned repo to Python's path
if str(WORKING_DIR) not in sys.path:
    sys.path.append(str(WORKING_DIR))
    print(f"Added '{WORKING_DIR}' to sys.path")

# 3. Install DETR requirements with fixes for common issues
print("Installing DETR requirements...")

# First, ensure numpy and cython are installed (prerequisites for pycocotools)
print("Installing prerequisites...")
subprocess.run([sys.executable, "-m", "pip", "install", "numpy", "cython"], check=False)

# Install pycocotools separately (often the problematic package)
print("Installing pycocotools...")
subprocess.run([sys.executable, "-m", "pip", "install", "pycocotools", "--no-cache-dir"], check=False)

# Install the rest of the requirements
print("Installing remaining requirements...")
req_file = WORKING_DIR / "requirements.txt"
if req_file.exists():
    # Read requirements and filter out already installed ones
    with open(req_file, 'r') as f:
        requirements = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    # Install each requirement individually for better error handling
    for req in requirements:
        if req not in ['numpy', 'pycocotools', 'cython']:  # Skip already installed
            print(f"  Installing {req}...")
            subprocess.run([sys.executable, "-m", "pip", "install", req], check=False)
else:
    print(f"Warning: requirements.txt not found at {req_file}")

print("Requirement installation attempted.")

print("\nTesting imports...")
try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    from models.matcher import HungarianMatcher
    print("✓ HungarianMatcher imported")
    from models.detr import SetCriterion
    print("✓ SetCriterion imported")
    print("\n✅ DETR setup complete!")
except ImportError as e:
    print(f"❌ Import error: {e}")
    print("\nTroubleshooting steps:")
    print("1. Ensure your conda environment is activated: conda activate coco_detection")
    print("2. Try installing missing packages manually:")
    print("   pip install torch torchvision")
    print("3. Check that the DETR repo was cloned correctly:")
    print(f"   ls {WORKING_DIR}/models/")