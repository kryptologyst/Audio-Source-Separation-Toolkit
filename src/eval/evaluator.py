"""Evaluation utilities for audio source separation."""

import os
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.metrics.separation import MetricsCalculator, compute_all_metrics
from src.utils.core import get_device


class SourceSeparationEvaluator:
    """Evaluator for source separation models."""
    
    def __init__(
        self,
        model: torch.nn.Module,
        device: Optional[torch.device] = None,
        sample_rate: int = 16000,
    ):
        """Initialize evaluator.
        
        Args:
            model: Model to evaluate.
            device: Device to use.
            sample_rate: Sample rate.
        """
        self.model = model
        self.device = device or get_device()
        self.sample_rate = sample_rate
        
        # Move model to device
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize metrics calculator
        self.metrics_calculator = MetricsCalculator(sample_rate=sample_rate)
    
    def evaluate_batch(
        self,
        mixture: Tensor,
        target_sources: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Evaluate model on a batch.
        
        Args:
            mixture: Input mixture [batch, channels, samples].
            target_sources: Target sources dictionary.
            
        Returns:
            Dictionary of metrics.
        """
        with torch.no_grad():
            # Move to device
            mixture = mixture.to(self.device)
            target_sources = {k: v.to(self.device) for k, v in target_sources.items()}
            
            # Forward pass
            predicted_sources = self.model(mixture)
            
            # Convert predictions to dictionary
            source_names = list(target_sources.keys())
            predicted_dict = {}
            for i, source_name in enumerate(source_names):
                predicted_dict[source_name] = predicted_sources[:, i]
            
            # Compute metrics for each source
            all_metrics = {}
            for source_name in source_names:
                source_metrics = self.metrics_calculator.compute_batch_metrics(
                    predicted_dict[source_name],
                    target_sources[source_name],
                )
                
                # Add source prefix to metric names
                for metric_name, value in source_metrics.items():
                    all_metrics[f"{source_name}_{metric_name}"] = value
            
            # Compute average metrics across sources
            avg_metrics = {}
            for metric_name in source_metrics.keys():
                values = [all_metrics[f"{name}_{metric_name}"] for name in source_names]
                avg_metrics[f"avg_{metric_name}"] = np.mean(values)
            
            all_metrics.update(avg_metrics)
            
            return all_metrics
    
    def evaluate_dataset(
        self,
        dataloader: DataLoader,
        save_predictions: bool = False,
        output_dir: str = "evaluation_results",
    ) -> Dict[str, float]:
        """Evaluate model on entire dataset.
        
        Args:
            dataloader: Data loader for evaluation.
            save_predictions: Whether to save predictions.
            output_dir: Directory to save results.
            
        Returns:
            Dictionary of average metrics.
        """
        if save_predictions:
            os.makedirs(output_dir, exist_ok=True)
        
        all_metrics = []
        predictions = []
        
        print("Evaluating model...")
        for batch_idx, batch in enumerate(tqdm(dataloader)):
            mixture = batch["mixture"]
            sources = batch["sources"]
            track_ids = batch["track_ids"]
            
            # Evaluate batch
            batch_metrics = self.evaluate_batch(mixture, sources)
            all_metrics.append(batch_metrics)
            
            # Save predictions if requested
            if save_predictions:
                with torch.no_grad():
                    mixture = mixture.to(self.device)
                    predicted_sources = self.model(mixture)
                    
                    # Save each sample in batch
                    for i in range(mixture.size(0)):
                        sample_data = {
                            "track_id": track_ids[i],
                            "mixture": mixture[i].cpu().numpy(),
                            "predicted_sources": predicted_sources[i].cpu().numpy(),
                            "target_sources": {k: v[i].cpu().numpy() for k, v in sources.items()},
                        }
                        predictions.append(sample_data)
        
        # Compute average metrics
        avg_metrics = {}
        for key in all_metrics[0].keys():
            values = [metrics[key] for metrics in all_metrics]
            avg_metrics[key] = np.mean(values)
            avg_metrics[f"{key}_std"] = np.std(values)
        
        # Save results
        if save_predictions:
            # Save metrics
            metrics_df = pd.DataFrame([avg_metrics])
            metrics_df.to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
            
            # Save predictions
            np.save(os.path.join(output_dir, "predictions.npy"), predictions)
            
            print(f"Results saved to {output_dir}")
        
        return avg_metrics
    
    def evaluate_single(
        self,
        mixture: Tensor,
        target_sources: Dict[str, Tensor],
    ) -> Dict[str, float]:
        """Evaluate model on a single sample.
        
        Args:
            mixture: Input mixture [channels, samples].
            target_sources: Target sources dictionary.
            
        Returns:
            Dictionary of metrics.
        """
        # Add batch dimension
        mixture = mixture.unsqueeze(0)
        target_sources = {k: v.unsqueeze(0) for k, v in target_sources.items()}
        
        return self.evaluate_batch(mixture, target_sources)


def create_leaderboard(
    results: Dict[str, Dict[str, float]],
    output_file: str = "leaderboard.csv",
) -> pd.DataFrame:
    """Create a leaderboard from evaluation results.
    
    Args:
        results: Dictionary of model results.
        output_file: Output CSV file.
        
    Returns:
        Leaderboard DataFrame.
    """
    # Convert to DataFrame
    df = pd.DataFrame(results).T
    
    # Sort by average SI-SDR
    if "avg_si_sdr" in df.columns:
        df = df.sort_values("avg_si_sdr", ascending=False)
    
    # Save
    df.to_csv(output_file)
    
    return df


def compare_models(
    models: Dict[str, torch.nn.Module],
    dataloader: DataLoader,
    device: Optional[torch.device] = None,
    sample_rate: int = 16000,
) -> Dict[str, Dict[str, float]]:
    """Compare multiple models on the same dataset.
    
    Args:
        models: Dictionary of model names and models.
        dataloader: Data loader for evaluation.
        device: Device to use.
        sample_rate: Sample rate.
        
    Returns:
        Dictionary of results for each model.
    """
    results = {}
    
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        
        evaluator = SourceSeparationEvaluator(
            model=model,
            device=device,
            sample_rate=sample_rate,
        )
        
        metrics = evaluator.evaluate_dataset(dataloader)
        results[model_name] = metrics
    
    return results


def evaluate_separation_quality(
    predicted: np.ndarray,
    target: np.ndarray,
    sample_rate: int = 16000,
) -> Dict[str, float]:
    """Evaluate separation quality for a single source.
    
    Args:
        predicted: Predicted source.
        target: Target source.
        sample_rate: Sample rate.
        
    Returns:
        Dictionary of quality metrics.
    """
    return compute_all_metrics(
        estimated=predicted,
        target=target,
        sample_rate=sample_rate,
    )


def analyze_separation_artifacts(
    predicted: np.ndarray,
    target: np.ndarray,
    mixture: np.ndarray,
) -> Dict[str, float]:
    """Analyze separation artifacts.
    
    Args:
        predicted: Predicted source.
        target: Target source.
        mixture: Original mixture.
        
    Returns:
        Dictionary of artifact metrics.
    """
    # Compute residual (what was removed)
    predicted_residual = mixture - predicted
    target_residual = mixture - target
    
    # Compute artifacts
    artifacts = {}
    
    # Spectral artifacts
    artifacts["spectral_leakage"] = np.mean(np.abs(predicted_residual - target_residual))
    
    # Phase artifacts
    artifacts["phase_distortion"] = np.mean(np.abs(np.angle(predicted) - np.angle(target)))
    
    # Amplitude artifacts
    artifacts["amplitude_distortion"] = np.mean(np.abs(np.abs(predicted) - np.abs(target)))
    
    return artifacts


def generate_evaluation_report(
    results: Dict[str, Dict[str, float]],
    output_file: str = "evaluation_report.md",
) -> None:
    """Generate a comprehensive evaluation report.
    
    Args:
        results: Dictionary of model results.
        output_file: Output markdown file.
    """
    report = ["# Audio Source Separation Evaluation Report\n"]
    
    # Summary table
    report.append("## Model Performance Summary\n")
    report.append("| Model | Avg SI-SDR | Avg SDR | Avg PESQ | Avg STOI |")
    report.append("|-------|------------|---------|----------|----------|")
    
    for model_name, metrics in results.items():
        si_sdr = metrics.get("avg_si_sdr", 0.0)
        sdr = metrics.get("avg_sdr", 0.0)
        pesq = metrics.get("avg_pesq", 0.0)
        stoi = metrics.get("avg_stoi", 0.0)
        
        report.append(f"| {model_name} | {si_sdr:.2f} | {sdr:.2f} | {pesq:.2f} | {stoi:.3f} |")
    
    # Detailed metrics
    report.append("\n## Detailed Metrics\n")
    
    for model_name, metrics in results.items():
        report.append(f"### {model_name}\n")
        
        # Group metrics by type
        si_sdr_metrics = {k: v for k, v in metrics.items() if "si_sdr" in k}
        sdr_metrics = {k: v for k, v in metrics.items() if "sdr" in k and "si_sdr" not in k}
        pesq_metrics = {k: v for k, v in metrics.items() if "pesq" in k}
        stoi_metrics = {k: v for k, v in metrics.items() if "stoi" in k}
        
        if si_sdr_metrics:
            report.append("#### SI-SDR Metrics")
            for metric, value in si_sdr_metrics.items():
                report.append(f"- {metric}: {value:.3f}")
        
        if sdr_metrics:
            report.append("#### SDR Metrics")
            for metric, value in sdr_metrics.items():
                report.append(f"- {metric}: {value:.3f}")
        
        if pesq_metrics:
            report.append("#### PESQ Metrics")
            for metric, value in pesq_metrics.items():
                report.append(f"- {metric}: {value:.3f}")
        
        if stoi_metrics:
            report.append("#### STOI Metrics")
            for metric, value in stoi_metrics.items():
                report.append(f"- {metric}: {value:.3f}")
        
        report.append("")
    
    # Save report
    with open(output_file, "w") as f:
        f.write("\n".join(report))
    
    print(f"Evaluation report saved to {output_file}")
