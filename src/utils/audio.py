"""Audio processing utilities for source separation."""

import os
from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy import signal


def load_audio(
    file_path: str,
    sample_rate: int = 16000,
    mono: bool = True,
    normalize: bool = True,
) -> Tuple[np.ndarray, int]:
    """Load audio file and return waveform and sample rate.
    
    Args:
        file_path: Path to audio file.
        sample_rate: Target sample rate.
        mono: Whether to convert to mono.
        normalize: Whether to normalize audio.
        
    Returns:
        Tuple of (waveform, sample_rate).
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    # Load audio
    waveform, sr = librosa.load(
        file_path,
        sr=sample_rate,
        mono=mono,
        dtype=np.float32,
    )
    
    if normalize:
        waveform = normalize_audio(waveform)
    
    return waveform, sr


def save_audio(
    waveform: np.ndarray,
    file_path: str,
    sample_rate: int = 16000,
    format: str = "WAV",
) -> None:
    """Save audio waveform to file.
    
    Args:
        waveform: Audio waveform.
        file_path: Output file path.
        sample_rate: Sample rate.
        format: Audio format.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    sf.write(file_path, waveform, sample_rate, format=format)


def normalize_audio(waveform: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Normalize audio waveform.
    
    Args:
        waveform: Input waveform.
        eps: Small value to avoid division by zero.
        
    Returns:
        Normalized waveform.
    """
    max_val = np.max(np.abs(waveform))
    if max_val > eps:
        return waveform / max_val
    return waveform


def resample_audio(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
) -> np.ndarray:
    """Resample audio waveform.
    
    Args:
        waveform: Input waveform.
        orig_sr: Original sample rate.
        target_sr: Target sample rate.
        
    Returns:
        Resampled waveform.
    """
    if orig_sr == target_sr:
        return waveform
    
    return librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr)


def preemphasis(waveform: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply preemphasis filter to waveform.
    
    Args:
        waveform: Input waveform.
        coeff: Preemphasis coefficient.
        
    Returns:
        Preemphasized waveform.
    """
    return np.append(waveform[0], waveform[1:] - coeff * waveform[:-1])


def compute_stft(
    waveform: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: Optional[int] = None,
    window: str = "hann",
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Short-Time Fourier Transform.
    
    Args:
        waveform: Input waveform.
        n_fft: FFT window size.
        hop_length: Number of samples between successive frames.
        win_length: Window length.
        window: Window function.
        
    Returns:
        Tuple of (magnitude, phase) spectrograms.
    """
    stft = librosa.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
    )
    
    magnitude = np.abs(stft)
    phase = np.angle(stft)
    
    return magnitude, phase


def compute_istft(
    magnitude: np.ndarray,
    phase: np.ndarray,
    hop_length: int = 256,
    win_length: Optional[int] = None,
    window: str = "hann",
) -> np.ndarray:
    """Compute Inverse Short-Time Fourier Transform.
    
    Args:
        magnitude: Magnitude spectrogram.
        phase: Phase spectrogram.
        hop_length: Number of samples between successive frames.
        win_length: Window length.
        window: Window function.
        
    Returns:
        Reconstructed waveform.
    """
    stft = magnitude * np.exp(1j * phase)
    waveform = librosa.istft(
        stft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
    )
    
    return waveform


def compute_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: Optional[float] = None,
) -> np.ndarray:
    """Compute mel spectrogram.
    
    Args:
        waveform: Input waveform.
        sample_rate: Sample rate.
        n_fft: FFT window size.
        hop_length: Number of samples between successive frames.
        n_mels: Number of mel filterbanks.
        f_min: Minimum frequency.
        f_max: Maximum frequency.
        
    Returns:
        Mel spectrogram.
    """
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
    )
    
    return librosa.power_to_db(mel_spec, ref=np.max)


def pad_audio(
    waveform: np.ndarray,
    target_length: int,
    pad_mode: str = "constant",
) -> np.ndarray:
    """Pad audio to target length.
    
    Args:
        waveform: Input waveform.
        target_length: Target length in samples.
        pad_mode: Padding mode.
        
    Returns:
        Padded waveform.
    """
    if len(waveform) >= target_length:
        return waveform[:target_length]
    
    pad_length = target_length - len(waveform)
    if pad_mode == "constant":
        return np.pad(waveform, (0, pad_length), mode="constant")
    elif pad_mode == "reflect":
        return np.pad(waveform, (0, pad_length), mode="reflect")
    else:
        raise ValueError(f"Unsupported pad_mode: {pad_mode}")


def trim_silence(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    top_db: float = 20.0,
    frame_length: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    """Trim silence from audio.
    
    Args:
        waveform: Input waveform.
        sample_rate: Sample rate.
        top_db: Silence threshold in dB.
        frame_length: Frame length for analysis.
        hop_length: Hop length for analysis.
        
    Returns:
        Trimmed waveform.
    """
    return librosa.effects.trim(
        waveform,
        top_db=top_db,
        frame_length=frame_length,
        hop_length=hop_length,
    )[0]


def mix_audio(
    waveforms: List[np.ndarray],
    weights: Optional[List[float]] = None,
) -> np.ndarray:
    """Mix multiple audio waveforms.
    
    Args:
        waveforms: List of waveforms to mix.
        weights: Mixing weights (optional).
        
    Returns:
        Mixed waveform.
    """
    if not waveforms:
        raise ValueError("No waveforms provided")
    
    if weights is None:
        weights = [1.0] * len(waveforms)
    
    if len(weights) != len(waveforms):
        raise ValueError("Number of weights must match number of waveforms")
    
    # Ensure all waveforms have the same length
    max_length = max(len(w) for w in waveforms)
    padded_waveforms = [pad_audio(w, max_length) for w in waveforms]
    
    # Mix waveforms
    mixed = np.zeros(max_length)
    for waveform, weight in zip(padded_waveforms, weights):
        mixed += waveform * weight
    
    return normalize_audio(mixed)


def apply_reverb(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    room_size: float = 0.5,
    damping: float = 0.5,
    wet_level: float = 0.3,
) -> np.ndarray:
    """Apply artificial reverb to audio.
    
    Args:
        waveform: Input waveform.
        sample_rate: Sample rate.
        room_size: Room size parameter.
        damping: Damping parameter.
        wet_level: Wet signal level.
        
    Returns:
        Reverberated waveform.
    """
    # Simple reverb using convolution with impulse response
    impulse_length = int(0.5 * sample_rate)  # 0.5 second impulse
    impulse = np.random.randn(impulse_length) * 0.1
    
    # Apply exponential decay
    decay = np.exp(-np.arange(impulse_length) / (impulse_length * damping))
    impulse *= decay
    
    # Convolve with impulse response
    reverberated = signal.convolve(waveform, impulse, mode="same")
    
    # Mix dry and wet signals
    dry_level = 1.0 - wet_level
    return dry_level * waveform + wet_level * reverberated
