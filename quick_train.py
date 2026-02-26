#!/usr/bin/env python3
"""Quick training launcher script."""

import os
import sys
import subprocess
from pathlib import Path

def main():
    """Launch training with default parameters."""
    project_root = Path(__file__).parent
    
    # Training script path
    train_script = project_root / "scripts" / "train.py"
    
    if not train_script.exists():
        print(f"Training script not found: {train_script}")
        sys.exit(1)
    
    print("Starting training with default parameters...")
    print("Model: Conv-TasNet")
    print("Epochs: 20")
    print("Batch size: 8")
    print("Dataset: Synthetic")
    
    # Run training
    subprocess.run([
        sys.executable, str(train_script),
        "--model", "convtasnet",
        "--epochs", "20",
        "--batch-size", "8",
        "--data", "synthetic"
    ])

if __name__ == "__main__":
    main()
