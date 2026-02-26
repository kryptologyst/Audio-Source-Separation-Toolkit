#!/usr/bin/env python3
"""Evaluation script for audio source separation."""

import argparse
import os
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from src.data.dataset import SyntheticDataset, create_dataloader
from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.eval.evaluator import SourceSeparationEvaluator, compare_models, generate_evaluation_report
from src.utils.core import set_seed, get_device, suppress_warnings


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate audio source separation model")
    
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to configuration file",
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    
    parser.add_argument(
        "--model",
        type=str,
        choices=["convtasnet", "dprnn", "unet"],
        default="convtasnet",
        help="Model type",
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
        "--output-dir",
        type=str,
        default="evaluation_results",
        help="Directory to save evaluation results",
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
        "--save-predictions",
        action="store_true",
        help="Save model predictions",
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
            n_samples=100,  # Smaller dataset for evaluation
            sample_rate=config.data.sample_rate,
            duration=config.data.duration,
            n_sources=config.data.n_sources,
            sources=config.data.sources,
        )
    else:
        raise ValueError(f"Unknown data type: {data_type}")


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Load configuration
    config = OmegaConf.load(args.config)
    
    # Override with command line arguments
    if args.batch_size != 8:
        config.training.batch_size = args.batch_size
    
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
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    
    print(f"Dataset size: {len(dataset)}")
    print(f"Number of batches: {len(dataloader)}")
    
    # Create model
    print(f"Creating {args.model} model...")
    model = create_model(args.model, config)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create evaluator
    evaluator = SourceSeparationEvaluator(
        model=model,
        device=device,
        sample_rate=config.data.sample_rate,
    )
    
    # Evaluate model
    print("Evaluating model...")
    metrics = evaluator.evaluate_dataset(
        dataloader=dataloader,
        save_predictions=args.save_predictions,
        output_dir=args.output_dir,
    )
    
    # Print results
    print("\nEvaluation Results:")
    print("=" * 50)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Generate report
    report_path = os.path.join(args.output_dir, "evaluation_report.md")
    generate_evaluation_report(
        results={args.model: metrics},
        output_file=report_path,
    )
    
    print(f"\nEvaluation completed! Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
