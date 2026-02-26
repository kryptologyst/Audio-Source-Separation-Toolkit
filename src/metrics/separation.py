"""Evaluation metrics for audio source separation."""

import math
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import pesq
    PESQ_AVAILABLE = True
except ImportError:
    PESQ_AVAILABLE = False

try:
    from pystoi import stoi
    STOI_AVAILABLE = True
except ImportError:
    STOI_AVAILABLE = False


def si_sdr(
    estimated: Tensor,
    target: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute Scale-Invariant Signal-to-Distortion Ratio (SI-SDR).
    
    Args:
        estimated: Estimated signal [batch, ...].
        target: Target signal [batch, ...].
        eps: Small value to avoid division by zero.
        
    Returns:
        SI-SDR values [batch].
    """
    # Flatten to 2D
    estimated = estimated.view(estimated.size(0), -1)
    target = target.view(target.size(0), -1)
    
    # Zero-mean
    estimated = estimated - estimated.mean(dim=1, keepdim=True)
    target = target - target.mean(dim=1, keepdim=True)
    
    # Compute optimal scaling
    dot_product = (estimated * target).sum(dim=1, keepdim=True)
    target_power = (target * target).sum(dim=1, keepdim=True)
    scaling = dot_product / (target_power + eps)
    
    # Scale target
    scaled_target = scaling * target
    
    # Compute SI-SDR
    signal_power = (scaled_target * scaled_target).sum(dim=1)
    noise_power = ((estimated - scaled_target) * (estimated - scaled_target)).sum(dim=1)
    
    si_sdr = 10 * torch.log10(signal_power / (noise_power + eps) + eps)
    
    return si_sdr


def sdr(
    estimated: Tensor,
    target: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute Signal-to-Distortion Ratio (SDR).
    
    Args:
        estimated: Estimated signal [batch, ...].
        target: Target signal [batch, ...].
        eps: Small value to avoid division by zero.
        
    Returns:
        SDR values [batch].
    """
    # Flatten to 2D
    estimated = estimated.view(estimated.size(0), -1)
    target = target.view(target.size(0), -1)
    
    # Compute SDR
    signal_power = (target * target).sum(dim=1)
    noise_power = ((estimated - target) * (estimated - target)).sum(dim=1)
    
    sdr = 10 * torch.log10(signal_power / (noise_power + eps) + eps)
    
    return sdr


def snr(
    estimated: Tensor,
    target: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    """Compute Signal-to-Noise Ratio (SNR).
    
    Args:
        estimated: Estimated signal [batch, ...].
        target: Target signal [batch, ...].
        eps: Small value to avoid division by zero.
        
    Returns:
        SNR values [batch].
    """
    # Flatten to 2D
    estimated = estimated.view(estimated.size(0), -1)
    target = target.view(target.size(0), -1)
    
    # Compute noise
    noise = estimated - target
    
    # Compute SNR
    signal_power = (target * target).sum(dim=1)
    noise_power = (noise * noise).sum(dim=1)
    
    snr = 10 * torch.log10(signal_power / (noise_power + eps) + eps)
    
    return snr


def pesq_score(
    estimated: np.ndarray,
    target: np.ndarray,
    sample_rate: int = 16000,
) -> float:
    """Compute PESQ score.
    
    Args:
        estimated: Estimated signal.
        target: Target signal.
        sample_rate: Sample rate.
        
    Returns:
        PESQ score.
    """
    if not PESQ_AVAILABLE:
        raise ImportError("PESQ not available. Install with: pip install pesq")
    
    # Ensure same length
    min_length = min(len(estimated), len(target))
    estimated = estimated[:min_length]
    target = target[:min_length]
    
    # Compute PESQ
    score = pesq.pesq(sample_rate, target, estimated, "wb")
    
    return score


def stoi_score(
    estimated: np.ndarray,
    target: np.ndarray,
    sample_rate: int = 16000,
) -> float:
    """Compute STOI score.
    
    Args:
        estimated: Estimated signal.
        target: Target signal.
        sample_rate: Sample rate.
        
    Returns:
        STOI score.
    """
    if not STOI_AVAILABLE:
        raise ImportError("STOI not available. Install with: pip install pystoi")
    
    # Ensure same length
    min_length = min(len(estimated), len(target))
    estimated = estimated[:min_length]
    target = target[:min_length]
    
    # Compute STOI
    score = stoi(target, estimated, sample_rate, extended=False)
    
    return score


def spectral_distance(
    estimated: Tensor,
    target: Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Tensor:
    """Compute spectral distance.
    
    Args:
        estimated: Estimated signal [batch, samples].
        target: Target signal [batch, samples].
        n_fft: FFT window size.
        hop_length: Hop length.
        
    Returns:
        Spectral distance values [batch].
    """
    # Compute STFT
    estimated_stft = torch.stft(
        estimated,
        n_fft=n_fft,
        hop_length=hop_length,
        return_complex=True,
    )
    target_stft = torch.stft(
        target,
        n_fft=n_fft,
        hop_length=hop_length,
        return_complex=True,
    )
    
    # Compute magnitude
    estimated_mag = torch.abs(estimated_stft)
    target_mag = torch.abs(target_stft)
    
    # Compute spectral distance
    spectral_dist = torch.mean(
        torch.sum((estimated_mag - target_mag) ** 2, dim=(1, 2))
    )
    
    return spectral_dist


def lsd(
    estimated: Tensor,
    target: Tensor,
    n_fft: int = 1024,
    hop_length: int = 256,
    eps: float = 1e-8,
) -> Tensor:
    """Compute Log Spectral Distance (LSD).
    
    Args:
        estimated: Estimated signal [batch, samples].
        target: Target signal [batch, samples].
        n_fft: FFT window size.
        hop_length: Hop length.
        eps: Small value to avoid division by zero.
        
    Returns:
        LSD values [batch].
    """
    # Compute STFT
    estimated_stft = torch.stft(
        estimated,
        n_fft=n_fft,
        hop_length=hop_length,
        return_complex=True,
    )
    target_stft = torch.stft(
        target,
        n_fft=n_fft,
        hop_length=hop_length,
        return_complex=True,
    )
    
    # Compute magnitude
    estimated_mag = torch.abs(estimated_stft)
    target_mag = torch.abs(target_stft)
    
    # Compute log magnitude
    estimated_log_mag = torch.log(estimated_mag + eps)
    target_log_mag = torch.log(target_mag + eps)
    
    # Compute LSD
    lsd = torch.mean(
        torch.sqrt(
            torch.mean((estimated_log_mag - target_log_mag) ** 2, dim=1)
        ),
        dim=1,
    )
    
    return lsd


def compute_all_metrics(
    estimated: Union[Tensor, np.ndarray],
    target: Union[Tensor, np.ndarray],
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Dict[str, float]:
    """Compute all available metrics.
    
    Args:
        estimated: Estimated signal.
        target: Target signal.
        sample_rate: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop length.
        
    Returns:
        Dictionary of metrics.
    """
    metrics = {}
    
    # Convert to tensors if needed
    if isinstance(estimated, np.ndarray):
        estimated_tensor = torch.from_numpy(estimated).float()
    else:
        estimated_tensor = estimated
    
    if isinstance(target, np.ndarray):
        target_tensor = torch.from_numpy(target).float()
    else:
        target_tensor = target
    
    # Ensure same shape
    if estimated_tensor.dim() == 1:
        estimated_tensor = estimated_tensor.unsqueeze(0)
    if target_tensor.dim() == 1:
        target_tensor = target_tensor.unsqueeze(0)
    
    # Compute tensor-based metrics
    metrics["si_sdr"] = si_sdr(estimated_tensor, target_tensor).mean().item()
    metrics["sdr"] = sdr(estimated_tensor, target_tensor).mean().item()
    metrics["snr"] = snr(estimated_tensor, target_tensor).mean().item()
    metrics["spectral_distance"] = spectral_distance(
        estimated_tensor, target_tensor, n_fft, hop_length
    ).mean().item()
    metrics["lsd"] = lsd(
        estimated_tensor, target_tensor, n_fft, hop_length
    ).mean().item()
    
    # Compute numpy-based metrics if available
    if isinstance(estimated, np.ndarray) and isinstance(target, np.ndarray):
        if PESQ_AVAILABLE:
            try:
                metrics["pesq"] = pesq_score(estimated, target, sample_rate)
            except Exception:
                metrics["pesq"] = 0.0
        
        if STOI_AVAILABLE:
            try:
                metrics["stoi"] = stoi_score(estimated, target, sample_rate)
            except Exception:
                metrics["stoi"] = 0.0
    
    return metrics


class MetricsCalculator:
    """Metrics calculator for source separation evaluation."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
    ):
        """Initialize metrics calculator.
        
        Args:
            sample_rate: Sample rate.
            n_fft: FFT window size.
            hop_length: Hop length.
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
    
    def compute_metrics(
        self,
        estimated: Union[Tensor, np.ndarray],
        target: Union[Tensor, np.ndarray],
    ) -> Dict[str, float]:
        """Compute all metrics.
        
        Args:
            estimated: Estimated signal.
            target: Target signal.
            
        Returns:
            Dictionary of metrics.
        """
        return compute_all_metrics(
            estimated=estimated,
            target=target,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
        )
    
    def compute_batch_metrics(
        self,
        estimated: Tensor,
        target: Tensor,
    ) -> Dict[str, float]:
        """Compute metrics for a batch of signals.
        
        Args:
            estimated: Estimated signals [batch, samples].
            target: Target signals [batch, samples].
            
        Returns:
            Dictionary of average metrics.
        """
        batch_size = estimated.size(0)
        all_metrics = []
        
        for i in range(batch_size):
            metrics = self.compute_metrics(estimated[i], target[i])
            all_metrics.append(metrics)
        
        # Average metrics across batch
        avg_metrics = {}
        for key in all_metrics[0].keys():
            avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        return avg_metrics
