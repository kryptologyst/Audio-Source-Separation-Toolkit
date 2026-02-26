#!/usr/bin/env python3
"""Training script for audio source separation."""

import argparse
import os
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import SyntheticDataset, create_dataloader
from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.train.trainer import SourceSeparationTrainer
from src.utils.core import set_seed, get_device, suppress_warnings


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train audio source separation model")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    
    parser.add_argument(
        "--model",
        type=str,
        choices=["convtasnet", "dprnn", "unet"],
        default="convtasnet",
        help="Model type to train",
    )
    
    parser.add_argument(
        "--data",
        type=str,
        choices=["synthetic"],
        default="synthetic",
        help="Dataset type",
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size",
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of epochs",
    )
    
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    
    parser.add_argument(
        "--save-dir",
        type=str,
        default="checkpoints",
        help="Directory to save checkpoints",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, mps)",
    )
    
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    
    return parser.parse_args()


def create_model(model_type: str, config: DictConfig) -> torch.nn.Module:
    """Create model based on type and configuration.
    
    Args:
        model_type: Type of model to create.
        config: Model configuration.
        
    Returns:
        Model instance.
    """
    if model_type == "convtasnet":
        return ConvTasNet(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            kernel_size=config.model.kernel_size,
            stride=config.model.stride,
            hidden_channels=config.model.hidden_channels,
            n_layers=config.model.n_layers,
            n_repeats=config.model.n_repeats,
            dropout=config.model.dropout,
        )
    elif model_type == "dprnn":
        return DPRNN(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            kernel_size=config.model.kernel_size,
            stride=config.model.stride,
            hidden_channels=config.model.hidden_channels,
            n_layers=config.model.n_layers,
            dropout=config.model.dropout,
            chunk_size=getattr(config.model, "chunk_size", 100),
        )
    elif model_type == "unet":
        return UNet1D(
            n_sources=config.data.n_sources,
            n_channels=config.data.n_channels,
            base_channels=config.model.base_channels,
            depth=config.model.depth,
            kernel_size=config.model.kernel_size,
            dropout=config.model.dropout,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def create_dataset(data_type: str, config: DictConfig) -> torch.utils.data.Dataset:
    """Create dataset based on type and configuration.
    
    Args:
        data_type: Type of dataset to create.
        config: Data configuration.
        
    Returns:
        Dataset instance.
    """
    if data_type == "synthetic":
        return SyntheticDataset(
            n_samples=config.data.n_samples,
            sample_rate=config.data.sample_rate,
            duration=config.data.duration,
            n_sources=config.data.n_sources,
            sources=config.data.sources,
        )
    else:
        raise ValueError(f"Unknown data type: {data_type}")


def main():
    """Main training function."""
    args = parse_args()
    
    # Load configuration
    config = OmegaConf.load(args.config)
    
    # Override with command line arguments
    if args.batch_size != 8:
        config.training.batch_size = args.batch_size
    if args.epochs != 100:
        config.training.num_epochs = args.epochs
    if args.lr != 1e-3:
        config.training.learning_rate = args.lr
    
    # Set device
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    
    # Set seed
    set_seed(args.seed)
    
    # Suppress warnings
    suppress_warnings()
    
    print(f"Using device: {device}")
    print(f"Configuration: {config}")
    
    # Create dataset
    print("Creating dataset...")
    dataset = create_dataset(args.data, config)
    
    # Create data loader
    dataloader = create_dataloader(
        dataset=dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of batches: {len(dataloader)}")
    
    # Create model
    print(f"Creating {args.model} model...")
    model = create_model(args.model, config)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create trainer
    trainer = SourceSeparationTrainer(
        model=model,
        train_loader=dataloader,
        val_loader=None,  # No validation for synthetic data
        device=device,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        scheduler_step=config.training.scheduler_step,
        scheduler_gamma=config.training.scheduler_gamma,
        save_dir=args.save_dir,
        log_interval=config.training.log_interval,
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        trainer.load_checkpoint(args.resume)
    
    # Train model
    print("Starting training...")
    trainer.train(
        num_epochs=config.training.num_epochs,
        save_interval=config.training.save_interval,
        early_stopping_patience=config.training.early_stopping_patience,
    )
    
    print("Training completed!")


if __name__ == "__main__":
    main()
