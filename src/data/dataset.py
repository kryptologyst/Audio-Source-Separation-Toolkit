"""Data processing utilities for audio source separation."""

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch import Tensor

from src.utils.audio import load_audio, save_audio, mix_audio, normalize_audio


class SourceSeparationDataset(Dataset):
    """Dataset for audio source separation."""
    
    def __init__(
        self,
        metadata_file: str,
        audio_dir: str,
        sample_rate: int = 16000,
        duration: Optional[float] = None,
        sources: List[str] = None,
        augment: bool = False,
        mix_ratio: float = 0.5,
    ):
        """Initialize dataset.
        
        Args:
            metadata_file: Path to metadata CSV file.
            audio_dir: Directory containing audio files.
            sample_rate: Target sample rate.
            duration: Maximum duration in seconds.
            sources: List of source names to separate.
            augment: Whether to apply data augmentation.
            mix_ratio: Mixing ratio for sources.
        """
        self.audio_dir = audio_dir
        self.sample_rate = sample_rate
        self.duration = duration
        self.sources = sources or ["vocals", "accompaniment"]
        self.augment = augment
        self.mix_ratio = mix_ratio
        
        # Load metadata
        self.metadata = pd.read_csv(metadata_file)
        
        # Filter by sources if specified
        if self.sources:
            self.metadata = self.metadata[
                self.metadata["source"].isin(self.sources)
            ]
        
        # Group by track ID
        self.tracks = self.metadata.groupby("track_id")
        self.track_ids = list(self.tracks.groups.keys())
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.track_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item by index.
        
        Args:
            idx: Item index.
            
        Returns:
            Dictionary containing mixture and sources.
        """
        track_id = self.track_ids[idx]
        track_data = self.tracks.get_group(track_id)
        
        # Load sources
        sources = {}
        for _, row in track_data.iterrows():
            source_name = row["source"]
            file_path = os.path.join(self.audio_dir, row["file_path"])
            
            waveform, sr = load_audio(
                file_path,
                sample_rate=self.sample_rate,
                mono=True,
                normalize=True,
            )
            
            # Truncate if duration specified
            if self.duration:
                max_samples = int(self.duration * self.sample_rate)
                if len(waveform) > max_samples:
                    waveform = waveform[:max_samples]
            
            sources[source_name] = waveform
        
        # Create mixture
        source_waveforms = list(sources.values())
        mixture = mix_audio(source_waveforms)
        
        # Apply augmentation if enabled
        if self.augment:
            mixture, sources = self._augment(mixture, sources)
        
        # Convert to tensors
        mixture_tensor = torch.from_numpy(mixture).float()
        sources_tensor = {}
        for name, waveform in sources.items():
            sources_tensor[name] = torch.from_numpy(waveform).float()
        
        return {
            "mixture": mixture_tensor,
            "sources": sources_tensor,
            "track_id": track_id,
        }
    
    def _augment(
        self,
        mixture: np.ndarray,
        sources: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Apply data augmentation.
        
        Args:
            mixture: Input mixture.
            sources: Input sources.
            
        Returns:
            Augmented mixture and sources.
        """
        # Simple augmentation: add small amount of noise
        noise_level = 0.01
        noise = np.random.randn(*mixture.shape) * noise_level
        
        augmented_mixture = mixture + noise
        augmented_sources = {}
        for name, waveform in sources.items():
            augmented_sources[name] = waveform + noise
        
        return augmented_mixture, augmented_sources


class SyntheticDataset(Dataset):
    """Synthetic dataset for testing and demonstration."""
    
    def __init__(
        self,
        n_samples: int = 1000,
        sample_rate: int = 16000,
        duration: float = 3.0,
        n_sources: int = 2,
        sources: List[str] = None,
    ):
        """Initialize synthetic dataset.
        
        Args:
            n_samples: Number of samples to generate.
            sample_rate: Sample rate.
            duration: Duration in seconds.
            n_sources: Number of sources.
            sources: Source names.
        """
        self.n_samples = n_samples
        self.sample_rate = sample_rate
        self.duration = duration
        self.n_sources = n_sources
        self.sources = sources or [f"source_{i}" for i in range(n_sources)]
        
        self.samples_per_audio = int(duration * sample_rate)
    
    def __len__(self) -> int:
        """Return dataset length."""
        return self.n_samples
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get item by index.
        
        Args:
            idx: Item index.
            
        Returns:
            Dictionary containing mixture and sources.
        """
        # Generate synthetic sources
        sources = {}
        for i, source_name in enumerate(self.sources):
            # Generate different types of synthetic audio
            if i == 0:
                # Sine wave (vocals-like)
                freq = 440 + i * 100  # Different frequencies
                t = np.linspace(0, self.duration, self.samples_per_audio)
                waveform = np.sin(2 * np.pi * freq * t)
            else:
                # Random noise (accompaniment-like)
                waveform = np.random.randn(self.samples_per_audio)
            
            # Normalize
            waveform = normalize_audio(waveform)
            sources[source_name] = waveform
        
        # Create mixture
        source_waveforms = list(sources.values())
        mixture = mix_audio(source_waveforms)
        
        # Convert to tensors
        mixture_tensor = torch.from_numpy(mixture).float()
        sources_tensor = {}
        for name, waveform in sources.items():
            sources_tensor[name] = torch.from_numpy(waveform).float()
        
        return {
            "mixture": mixture_tensor,
            "sources": sources_tensor,
            "track_id": f"synthetic_{idx}",
        }


def create_metadata_template(
    output_file: str,
    audio_dir: str,
    sources: List[str] = None,
) -> None:
    """Create metadata template file.
    
    Args:
        output_file: Output CSV file path.
        audio_dir: Directory containing audio files.
        sources: List of source names.
    """
    sources = sources or ["vocals", "accompaniment"]
    
    metadata = []
    track_id = 0
    
    # Scan audio directory
    for root, dirs, files in os.walk(audio_dir):
        for file in files:
            if file.endswith((".wav", ".mp3", ".flac")):
                # Determine source from filename or directory
                file_path = os.path.relpath(os.path.join(root, file), audio_dir)
                
                # Simple heuristic: if filename contains source name
                source = "accompaniment"  # default
                for src in sources:
                    if src.lower() in file.lower():
                        source = src
                        break
                
                metadata.append({
                    "track_id": track_id,
                    "source": source,
                    "file_path": file_path,
                    "duration": 0.0,  # Will be filled later
                })
                
                track_id += 1
    
    # Create DataFrame and save
    df = pd.DataFrame(metadata)
    df.to_csv(output_file, index=False)
    
    print(f"Created metadata template with {len(metadata)} files")
    print(f"Sources found: {df['source'].unique()}")


def create_synthetic_dataset(
    output_dir: str,
    n_tracks: int = 100,
    sample_rate: int = 16000,
    duration: float = 3.0,
    sources: List[str] = None,
) -> None:
    """Create synthetic dataset for testing.
    
    Args:
        output_dir: Output directory.
        n_tracks: Number of tracks to generate.
        sample_rate: Sample rate.
        duration: Duration in seconds.
        sources: Source names.
    """
    sources = sources or ["vocals", "accompaniment"]
    
    # Create directories
    os.makedirs(output_dir, exist_ok=True)
    for source in sources:
        os.makedirs(os.path.join(output_dir, source), exist_ok=True)
    
    metadata = []
    
    for track_id in range(n_tracks):
        track_sources = {}
        
        # Generate sources
        for i, source in enumerate(sources):
            if i == 0:
                # Sine wave (vocals-like)
                freq = 440 + track_id * 10  # Vary frequency
                t = np.linspace(0, duration, int(duration * sample_rate))
                waveform = np.sin(2 * np.pi * freq * t)
            else:
                # Random noise (accompaniment-like)
                waveform = np.random.randn(int(duration * sample_rate))
            
            # Normalize
            waveform = normalize_audio(waveform)
            track_sources[source] = waveform
            
            # Save source file
            source_file = os.path.join(output_dir, source, f"track_{track_id:04d}.wav")
            save_audio(waveform, source_file, sample_rate)
            
            # Add to metadata
            metadata.append({
                "track_id": track_id,
                "source": source,
                "file_path": os.path.join(source, f"track_{track_id:04d}.wav"),
                "duration": duration,
            })
    
    # Save metadata
    df = pd.DataFrame(metadata)
    df.to_csv(os.path.join(output_dir, "metadata.csv"), index=False)
    
    print(f"Created synthetic dataset with {n_tracks} tracks")
    print(f"Sources: {sources}")
    print(f"Output directory: {output_dir}")


def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate function for DataLoader.
    
    Args:
        batch: List of batch items.
        
    Returns:
        Batched data.
    """
    mixtures = []
    sources_list = []
    track_ids = []
    
    for item in batch:
        mixtures.append(item["mixture"])
        sources_list.append(item["sources"])
        track_ids.append(item["track_id"])
    
    # Pad mixtures to same length
    max_length = max(m.size(0) for m in mixtures)
    padded_mixtures = []
    for mixture in mixtures:
        if mixture.size(0) < max_length:
            padding = torch.zeros(max_length - mixture.size(0))
            mixture = torch.cat([mixture, padding])
        padded_mixtures.append(mixture)
    
    # Stack mixtures
    batched_mixtures = torch.stack(padded_mixtures)
    
    # Stack sources
    batched_sources = {}
    source_names = sources_list[0].keys()
    for source_name in source_names:
        source_tensors = []
        for sources in sources_list:
            source_tensor = sources[source_name]
            if source_tensor.size(0) < max_length:
                padding = torch.zeros(max_length - source_tensor.size(0))
                source_tensor = torch.cat([source_tensor, padding])
            source_tensors.append(source_tensor)
        batched_sources[source_name] = torch.stack(source_tensors)
    
    return {
        "mixture": batched_mixtures,
        "sources": batched_sources,
        "track_ids": track_ids,
    }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> DataLoader:
    """Create DataLoader with appropriate collate function.
    
    Args:
        dataset: Dataset to load.
        batch_size: Batch size.
        shuffle: Whether to shuffle.
        num_workers: Number of worker processes.
        pin_memory: Whether to pin memory.
        
    Returns:
        DataLoader.
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )
