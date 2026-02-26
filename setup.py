#!/usr/bin/env python3
"""Setup script for audio source separation toolkit."""

import os
import sys
from pathlib import Path

# Add src to Python path
project_root = Path(__file__).parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

# Install required packages
import subprocess

def install_requirements():
    """Install required packages."""
    requirements = [
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "librosa>=0.10.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "soundfile>=0.12.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
        "omegaconf>=2.3.0",
        "matplotlib>=3.7.0",
        "scipy>=1.10.0",
        "streamlit>=1.25.0",
    ]
    
    print("Installing required packages...")
    for package in requirements:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ Installed {package}")
        except subprocess.CalledProcessError:
            print(f"✗ Failed to install {package}")
    
    # Try to install optional packages
    optional_packages = [
        "pesq>=0.0.4",
        "pystoi>=0.3.3",
        "asteroid>=0.6.0",
    ]
    
    print("\nInstalling optional packages...")
    for package in optional_packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✓ Installed {package}")
        except subprocess.CalledProcessError:
            print(f"⚠ Could not install {package} (optional)")

def test_imports():
    """Test if all modules can be imported."""
    print("\nTesting imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not available")
        return False
    
    try:
        import torchaudio
        print(f"✓ TorchAudio {torchaudio.__version__}")
    except ImportError:
        print("✗ TorchAudio not available")
        return False
    
    try:
        import librosa
        print(f"✓ Librosa {librosa.__version__}")
    except ImportError:
        print("✗ Librosa not available")
        return False
    
    try:
        import numpy as np
        print(f"✓ NumPy {np.__version__}")
    except ImportError:
        print("✗ NumPy not available")
        return False
    
    try:
        import pandas as pd
        print(f"✓ Pandas {pd.__version__}")
    except ImportError:
        print("✗ Pandas not available")
        return False
    
    # Test our modules
    try:
        from src.models.separation import ConvTasNet
        print("✓ ConvTasNet model")
    except ImportError as e:
        print(f"✗ ConvTasNet model: {e}")
        return False
    
    try:
        from src.data.dataset import SyntheticDataset
        print("✓ SyntheticDataset")
    except ImportError as e:
        print(f"✗ SyntheticDataset: {e}")
        return False
    
    try:
        from src.metrics.separation import compute_all_metrics
        print("✓ Metrics module")
    except ImportError as e:
        print(f"✗ Metrics module: {e}")
        return False
    
    return True

def main():
    """Main setup function."""
    print("Audio Source Separation Toolkit Setup")
    print("=" * 40)
    
    # Install requirements
    install_requirements()
    
    # Test imports
    if test_imports():
        print("\n✓ Setup completed successfully!")
        print("\nYou can now:")
        print("1. Run training: python scripts/train.py --model convtasnet --epochs 10")
        print("2. Run evaluation: python scripts/evaluate.py --checkpoint checkpoints/best_model.pth")
        print("3. Launch demo: streamlit run demo/streamlit_demo.py")
        print("4. Run tests: python scripts/test_toolkit.py")
    else:
        print("\n✗ Setup failed. Please check the error messages above.")
        sys.exit(1)

if __name__ == "__main__":
    main()
