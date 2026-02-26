"""Test script to verify the audio source separation toolkit."""

import os
import sys
import tempfile
import numpy as np
import torch

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.data.dataset import SyntheticDataset
from src.metrics.separation import compute_all_metrics
from src.utils.core import set_seed, get_device
from src.utils.audio import mix_audio, normalize_audio


def test_models():
    """Test model creation and forward pass."""
    print("Testing model creation and forward pass...")
    
    set_seed(42)
    device = get_device()
    
    # Test Conv-TasNet
    print("  Testing Conv-TasNet...")
    convtasnet = ConvTasNet(n_sources=2, n_channels=1).to(device)
    x = torch.randn(2, 1, 16000).to(device)
    y = convtasnet(x)
    assert y.shape == (2, 2, 1, 16000), f"Conv-TasNet output shape: {y.shape}"
    print("    Conv-TasNet: OK")
    
    # Test DPRNN
    print("  Testing DPRNN...")
    dprnn = DPRNN(n_sources=2, n_channels=1).to(device)
    y = dprnn(x)
    assert y.shape == (2, 2, 1, 16000), f"DPRNN output shape: {y.shape}"
    print("    DPRNN: OK")
    
    # Test U-Net
    print("  Testing U-Net...")
    unet = UNet1D(n_sources=2, n_channels=1).to(device)
    y = unet(x)
    assert y.shape == (2, 2, 1, 16000), f"U-Net output shape: {y.shape}"
    print("    U-Net: OK")
    
    print("All models: OK")


def test_dataset():
    """Test dataset creation and loading."""
    print("Testing dataset creation and loading...")
    
    # Create synthetic dataset
    dataset = SyntheticDataset(n_samples=10, duration=1.0)
    assert len(dataset) == 10, f"Dataset length: {len(dataset)}"
    
    # Test data loading
    sample = dataset[0]
    assert "mixture" in sample, "Missing mixture key"
    assert "sources" in sample, "Missing sources key"
    assert len(sample["sources"]) == 2, f"Number of sources: {len(sample['sources'])}"
    
    print("Dataset: OK")


def test_metrics():
    """Test metrics computation."""
    print("Testing metrics computation...")
    
    # Create test signals
    t = np.linspace(0, 1, 16000)
    target = np.sin(2 * np.pi * 440 * t)
    estimated = target + 0.1 * np.random.randn(len(t))
    
    # Compute metrics
    metrics = compute_all_metrics(estimated, target, sample_rate=16000)
    
    assert "si_sdr" in metrics, "Missing SI-SDR metric"
    assert "sdr" in metrics, "Missing SDR metric"
    assert "snr" in metrics, "Missing SNR metric"
    
    print("Metrics: OK")


def test_audio_utils():
    """Test audio utility functions."""
    print("Testing audio utilities...")
    
    # Test mixing
    sources = [
        np.sin(2 * np.pi * 440 * np.linspace(0, 1, 16000)),
        np.sin(2 * np.pi * 880 * np.linspace(0, 1, 16000))
    ]
    
    mixture = mix_audio(sources)
    assert len(mixture) == 16000, f"Mixture length: {len(mixture)}"
    
    # Test normalization
    normalized = normalize_audio(mixture)
    assert np.max(np.abs(normalized)) <= 1.0, "Normalization failed"
    
    print("Audio utilities: OK")


def main():
    """Run all tests."""
    print("Running audio source separation toolkit tests...")
    print("=" * 50)
    
    try:
        test_models()
        test_dataset()
        test_metrics()
        test_audio_utils()
        
        print("=" * 50)
        print("All tests passed! The toolkit is working correctly.")
        
    except Exception as e:
        print(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
