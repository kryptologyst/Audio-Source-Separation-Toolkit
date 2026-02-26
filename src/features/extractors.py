"""Feature extraction utilities for audio source separation."""

from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio
from torch import nn


class MelSpectrogram(nn.Module):
    """Mel spectrogram feature extractor."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
        power: float = 2.0,
        normalized: bool = False,
    ):
        """Initialize mel spectrogram extractor.
        
        Args:
            sample_rate: Sample rate.
            n_fft: FFT window size.
            hop_length: Hop length.
            win_length: Window length.
            n_mels: Number of mel filterbanks.
            f_min: Minimum frequency.
            f_max: Maximum frequency.
            power: Power of the magnitude.
            normalized: Whether to normalize.
        """
        super().__init__()
        
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = f_max or sample_rate // 2
        self.power = power
        self.normalized = normalized
        
        # Create mel scale
        self.mel_scale = torchaudio.transforms.MelScale(
            n_mels=n_mels,
            sample_rate=sample_rate,
            f_min=f_min,
            f_max=self.f_max,
            n_stft=n_fft // 2 + 1,
        )
        
        # Create window
        self.register_buffer(
            "window",
            torch.hann_window(self.win_length),
        )
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract mel spectrogram features.
        
        Args:
            waveform: Input waveform [batch, samples].
            
        Returns:
            Mel spectrogram [batch, n_mels, time].
        """
        # Compute STFT
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=True,
        )
        
        # Compute magnitude
        magnitude = torch.abs(stft) ** self.power
        
        # Convert to mel scale
        mel_spec = self.mel_scale(magnitude)
        
        # Convert to log scale
        mel_spec = torch.log(mel_spec + 1e-8)
        
        if self.normalized:
            mel_spec = (mel_spec - mel_spec.mean()) / (mel_spec.std() + 1e-8)
        
        return mel_spec


class STFTFeatures(nn.Module):
    """STFT feature extractor."""
    
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        return_complex: bool = False,
    ):
        """Initialize STFT extractor.
        
        Args:
            n_fft: FFT window size.
            hop_length: Hop length.
            win_length: Window length.
            return_complex: Whether to return complex values.
        """
        super().__init__()
        
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.return_complex = return_complex
        
        # Create window
        self.register_buffer(
            "window",
            torch.hann_window(self.win_length),
        )
    
    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract STFT features.
        
        Args:
            waveform: Input waveform [batch, samples].
            
        Returns:
            STFT features [batch, freq, time] or [batch, freq, time, 2] if complex.
        """
        stft = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            return_complex=self.return_complex,
        )
        
        if self.return_complex:
            # Stack real and imaginary parts
            stft = torch.stack([stft.real, stft.imag], dim=-1)
        
        return stft


class ISTFTReconstructor(nn.Module):
    """ISTFT reconstructor for waveform generation."""
    
    def __init__(
        self,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
    ):
        """Initialize ISTFT reconstructor.
        
        Args:
            n_fft: FFT window size.
            hop_length: Hop length.
            win_length: Window length.
        """
        super().__init__()
        
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        
        # Create window
        self.register_buffer(
            "window",
            torch.hann_window(self.win_length),
        )
    
    def forward(self, stft: torch.Tensor) -> torch.Tensor:
        """Reconstruct waveform from STFT.
        
        Args:
            stft: STFT features [batch, freq, time] or [batch, freq, time, 2].
            
        Returns:
            Reconstructed waveform [batch, samples].
        """
        if stft.dim() == 4:
            # Complex STFT
            stft = torch.complex(stft[..., 0], stft[..., 1])
        
        waveform = torch.istft(
            stft,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
        )
        
        return waveform


class FeatureExtractor:
    """Feature extraction pipeline."""
    
    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: Optional[int] = None,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: Optional[float] = None,
    ):
        """Initialize feature extractor.
        
        Args:
            sample_rate: Sample rate.
            n_fft: FFT window size.
            hop_length: Hop length.
            win_length: Window length.
            n_mels: Number of mel filterbanks.
            f_min: Minimum frequency.
            f_max: Maximum frequency.
        """
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length or n_fft
        self.n_mels = n_mels
        self.f_max = f_max or sample_rate // 2
        
        # Initialize feature extractors
        self.mel_extractor = MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=self.win_length,
            n_mels=n_mels,
            f_min=f_min,
            f_max=self.f_max,
        )
        
        self.stft_extractor = STFTFeatures(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=self.win_length,
            return_complex=True,
        )
        
        self.istft_reconstructor = ISTFTReconstructor(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=self.win_length,
        )
    
    def extract_mel_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract mel spectrogram features.
        
        Args:
            waveform: Input waveform.
            
        Returns:
            Mel spectrogram features.
        """
        return self.mel_extractor(waveform)
    
    def extract_stft_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """Extract STFT features.
        
        Args:
            waveform: Input waveform.
            
        Returns:
            STFT features.
        """
        return self.stft_extractor(waveform)
    
    def reconstruct_waveform(self, stft: torch.Tensor) -> torch.Tensor:
        """Reconstruct waveform from STFT.
        
        Args:
            stft: STFT features.
            
        Returns:
            Reconstructed waveform.
        """
        return self.istft_reconstructor(stft)
    
    def extract_all_features(self, waveform: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Extract all available features.
        
        Args:
            waveform: Input waveform.
            
        Returns:
            Dictionary of extracted features.
        """
        features = {}
        features["mel"] = self.extract_mel_features(waveform)
        features["stft"] = self.extract_stft_features(waveform)
        return features


def compute_spectral_features(
    waveform: np.ndarray,
    sample_rate: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Dict[str, np.ndarray]:
    """Compute various spectral features.
    
    Args:
        waveform: Input waveform.
        sample_rate: Sample rate.
        n_fft: FFT window size.
        hop_length: Hop length.
        
    Returns:
        Dictionary of spectral features.
    """
    import librosa
    
    features = {}
    
    # STFT
    stft = librosa.stft(waveform, n_fft=n_fft, hop_length=hop_length)
    features["magnitude"] = np.abs(stft)
    features["phase"] = np.angle(stft)
    
    # Mel spectrogram
    mel_spec = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    features["mel"] = librosa.power_to_db(mel_spec, ref=np.max)
    
    # MFCC
    mfcc = librosa.feature.mfcc(
        y=waveform,
        sr=sample_rate,
        n_mfcc=13,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    features["mfcc"] = mfcc
    
    # Spectral centroid
    spectral_centroid = librosa.feature.spectral_centroid(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    features["spectral_centroid"] = spectral_centroid
    
    # Spectral rolloff
    spectral_rolloff = librosa.feature.spectral_rolloff(
        y=waveform,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
    )
    features["spectral_rolloff"] = spectral_rolloff
    
    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(
        waveform,
        frame_length=n_fft,
        hop_length=hop_length,
    )
    features["zcr"] = zcr
    
    return features
