"""Training utilities for audio source separation."""

import os
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.optim as optim
from torch import Tensor
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models.separation import ConvTasNet, DPRNN, UNet1D
from src.metrics.separation import MetricsCalculator
from src.utils.core import get_device, format_time


class SourceSeparationTrainer:
    """Trainer for source separation models."""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        device: Optional[torch.device] = None,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        scheduler_step: int = 10,
        scheduler_gamma: float = 0.5,
        save_dir: str = "checkpoints",
        log_interval: int = 100,
    ):
        """Initialize trainer.
        
        Args:
            model: Model to train.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            device: Device to use.
            learning_rate: Learning rate.
            weight_decay: Weight decay.
            scheduler_step: Scheduler step size.
            scheduler_gamma: Scheduler gamma.
            save_dir: Directory to save checkpoints.
            log_interval: Logging interval.
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device or get_device()
        self.save_dir = save_dir
        self.log_interval = log_interval
        
        # Move model to device
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )
        
        # Initialize scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=scheduler_step,
            gamma=scheduler_gamma,
        )
        
        # Initialize metrics calculator
        self.metrics_calculator = MetricsCalculator()
        
        # Training state
        self.epoch = 0
        self.step = 0
        self.best_val_loss = float("inf")
        self.train_losses = []
        self.val_losses = []
        
        # Create save directory
        os.makedirs(save_dir, exist_ok=True)
    
    def train_epoch(self) -> float:
        """Train for one epoch.
        
        Returns:
            Average training loss.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            mixture = batch["mixture"].to(self.device)
            sources = {k: v.to(self.device) for k, v in batch["sources"].items()}
            
            # Forward pass
            self.optimizer.zero_grad()
            predicted_sources = self.model(mixture)
            
            # Compute loss
            loss = self._compute_loss(predicted_sources, sources)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            self.step += 1
            
            # Update progress bar
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})
            
            # Log
            if batch_idx % self.log_interval == 0:
                print(f"Epoch {self.epoch}, Step {self.step}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self) -> float:
        """Validate the model.
        
        Returns:
            Average validation loss.
        """
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                mixture = batch["mixture"].to(self.device)
                sources = {k: v.to(self.device) for k, v in batch["sources"].items()}
                
                # Forward pass
                predicted_sources = self.model(mixture)
                
                # Compute loss
                loss = self._compute_loss(predicted_sources, sources)
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        self.val_losses.append(avg_loss)
        
        return avg_loss
    
    def _compute_loss(
        self,
        predicted_sources: Tensor,
        target_sources: Dict[str, Tensor],
    ) -> Tensor:
        """Compute loss between predicted and target sources.
        
        Args:
            predicted_sources: Predicted sources [batch, n_sources, channels, samples].
            target_sources: Target sources dictionary.
            
        Returns:
            Loss value.
        """
        # Convert target sources to tensor
        target_list = []
        for source_name in target_sources.keys():
            target_list.append(target_sources[source_name])
        target_tensor = torch.stack(target_list, dim=1)  # [batch, n_sources, channels, samples]
        
        # Compute MSE loss
        loss = nn.MSELoss()(predicted_sources, target_tensor)
        
        return loss
    
    def save_checkpoint(
        self,
        filename: str = None,
        is_best: bool = False,
    ) -> str:
        """Save model checkpoint.
        
        Args:
            filename: Checkpoint filename.
            is_best: Whether this is the best checkpoint.
            
        Returns:
            Path to saved checkpoint.
        """
        if filename is None:
            filename = f"checkpoint_epoch_{self.epoch}.pth"
        
        checkpoint_path = os.path.join(self.save_dir, filename)
        
        checkpoint = {
            "epoch": self.epoch,
            "step": self.step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
        }
        
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.save_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
        
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint.
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        self.epoch = checkpoint["epoch"]
        self.step = checkpoint["step"]
        self.best_val_loss = checkpoint["best_val_loss"]
        self.train_losses = checkpoint["train_losses"]
        self.val_losses = checkpoint["val_losses"]
    
    def train(
        self,
        num_epochs: int,
        save_interval: int = 5,
        early_stopping_patience: int = 10,
    ) -> None:
        """Train the model.
        
        Args:
            num_epochs: Number of epochs to train.
            save_interval: Interval for saving checkpoints.
            early_stopping_patience: Early stopping patience.
        """
        start_time = time.time()
        best_epoch = 0
        
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            
            # Log epoch results
            print(f"Epoch {epoch}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            
            # Save checkpoint
            if epoch % save_interval == 0:
                self.save_checkpoint()
            
            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_epoch = epoch
                self.save_checkpoint(is_best=True)
                print(f"New best model saved (val_loss: {val_loss:.4f})")
            
            # Early stopping
            if epoch - best_epoch > early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break
        
        # Save final checkpoint
        self.save_checkpoint(filename="final_model.pth")
        
        # Print training summary
        total_time = time.time() - start_time
        print(f"Training completed in {format_time(total_time)}")
        print(f"Best validation loss: {self.best_val_loss:.4f} at epoch {best_epoch}")


def create_model(
    model_type: str,
    n_sources: int = 2,
    **kwargs,
) -> nn.Module:
    """Create a source separation model.
    
    Args:
        model_type: Type of model to create.
        n_sources: Number of sources to separate.
        **kwargs: Additional model parameters.
        
    Returns:
        Model instance.
    """
    if model_type.lower() == "convtasnet":
        return ConvTasNet(n_sources=n_sources, **kwargs)
    elif model_type.lower() == "dprnn":
        return DPRNN(n_sources=n_sources, **kwargs)
    elif model_type.lower() == "unet":
        return UNet1D(n_sources=n_sources, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    num_epochs: int = 100,
    learning_rate: float = 1e-3,
    save_dir: str = "checkpoints",
    **trainer_kwargs,
) -> SourceSeparationTrainer:
    """Train a source separation model.
    
    Args:
        model: Model to train.
        train_loader: Training data loader.
        val_loader: Validation data loader.
        num_epochs: Number of epochs to train.
        learning_rate: Learning rate.
        save_dir: Directory to save checkpoints.
        **trainer_kwargs: Additional trainer parameters.
        
    Returns:
        Trained trainer instance.
    """
    trainer = SourceSeparationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=learning_rate,
        save_dir=save_dir,
        **trainer_kwargs,
    )
    
    trainer.train(num_epochs=num_epochs)
    
    return trainer
