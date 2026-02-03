"""
Checkpointing utilities for saving and loading model states.
"""

import os
from typing import Dict, Any, Optional
from pathlib import Path
import json

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler


class CheckpointManager:
    """
    Manages model checkpoints including saving, loading, and maintaining history.
    """
    
    def __init__(
        self,
        checkpoint_dir: str,
        max_checkpoints: int = 5,
        save_best_only: bool = False
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            max_checkpoints: Maximum number of checkpoints to keep
            save_best_only: Whether to only save when validation improves
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_checkpoints = max_checkpoints
        self.save_best_only = save_best_only
        
        self.best_metric = float("inf")
        self.checkpoint_history = []
        
        # Load existing checkpoint history
        self._load_history()
    
    def _load_history(self):
        """Load checkpoint history from disk."""
        history_path = self.checkpoint_dir / "checkpoint_history.json"
        if history_path.exists():
            with open(history_path, "r") as f:
                data = json.load(f)
                self.checkpoint_history = data.get("checkpoints", [])
                self.best_metric = data.get("best_metric", float("inf"))
    
    def _save_history(self):
        """Save checkpoint history to disk."""
        history_path = self.checkpoint_dir / "checkpoint_history.json"
        with open(history_path, "w") as f:
            json.dump({
                "checkpoints": self.checkpoint_history,
                "best_metric": self.best_metric
            }, f, indent=2)
    
    def save(
        self,
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None,
        step: int = 0,
        epoch: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        config: Optional[Any] = None,
        is_best: bool = False
    ) -> str:
        """
        Save a checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state (optional)
            scheduler: Learning rate scheduler state (optional)
            step: Current training step
            epoch: Current epoch
            metrics: Dictionary of metrics
            config: Model configuration
            is_best: Whether this is the best checkpoint so far
            
        Returns:
            Path to saved checkpoint
        """
        # Check if we should save
        metric_val = metrics.get("val_loss", metrics.get("loss", 0)) if metrics else 0
        
        if self.save_best_only and not is_best:
            if metric_val >= self.best_metric:
                return None
            is_best = True
        
        if is_best and metric_val < self.best_metric:
            self.best_metric = metric_val
        
        # Create checkpoint
        checkpoint = {
            "step": step,
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "metrics": metrics or {},
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        
        if scheduler is not None:
            checkpoint["scheduler_state_dict"] = scheduler.state_dict()
        
        if config is not None:
            if hasattr(config, "to_dict"):
                checkpoint["config"] = config.to_dict()
            else:
                checkpoint["config"] = config
        
        # Save checkpoint
        filename = f"checkpoint_step_{step}.pt"
        filepath = self.checkpoint_dir / filename
        torch.save(checkpoint, filepath)
        
        # Update history
        self.checkpoint_history.append({
            "filename": filename,
            "step": step,
            "epoch": epoch,
            "metrics": metrics or {},
            "is_best": is_best
        })
        
        # Save best checkpoint separately
        if is_best:
            best_path = self.checkpoint_dir / "best_checkpoint.pt"
            torch.save(checkpoint, best_path)
        
        # Remove old checkpoints
        self._cleanup_old_checkpoints()
        
        # Save history
        self._save_history()
        
        return str(filepath)
    
    def _cleanup_old_checkpoints(self):
        """Remove old checkpoints beyond max_checkpoints."""
        # Keep best checkpoint and latest checkpoints
        regular_checkpoints = [
            c for c in self.checkpoint_history if not c.get("is_best", False)
        ]
        
        while len(regular_checkpoints) > self.max_checkpoints:
            oldest = regular_checkpoints.pop(0)
            filepath = self.checkpoint_dir / oldest["filename"]
            if filepath.exists():
                os.remove(filepath)
            self.checkpoint_history = [
                c for c in self.checkpoint_history 
                if c["filename"] != oldest["filename"]
            ]
    
    def load(
        self,
        path: Optional[str] = None,
        load_best: bool = False,
        model: Optional[nn.Module] = None,
        optimizer: Optional[Optimizer] = None,
        scheduler: Optional[_LRScheduler] = None
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.
        
        Args:
            path: Path to checkpoint file (optional)
            load_best: Whether to load the best checkpoint
            model: Model to load weights into (optional)
            optimizer: Optimizer to load state into (optional)
            scheduler: Scheduler to load state into (optional)
            
        Returns:
            Checkpoint dictionary
        """
        if path is None:
            if load_best:
                path = self.checkpoint_dir / "best_checkpoint.pt"
            elif self.checkpoint_history:
                # Load latest
                latest = self.checkpoint_history[-1]
                path = self.checkpoint_dir / latest["filename"]
            else:
                raise ValueError("No checkpoints found")
        
        checkpoint = torch.load(path, map_location="cpu")
        
        if model is not None:
            model.load_state_dict(checkpoint["model_state_dict"])
        
        if optimizer is not None and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        return checkpoint
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """Get path to latest checkpoint."""
        if self.checkpoint_history:
            return str(self.checkpoint_dir / self.checkpoint_history[-1]["filename"])
        return None
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get path to best checkpoint."""
        best_path = self.checkpoint_dir / "best_checkpoint.pt"
        if best_path.exists():
            return str(best_path)
        return None


def save_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    step: int,
    path: str,
    **kwargs
) -> None:
    """
    Simple function to save a checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer to save
        step: Current step
        path: Path to save checkpoint
        **kwargs: Additional items to save
    """
    checkpoint = {
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        **kwargs
    }
    torch.save(checkpoint, path)


def load_checkpoint(
    path: str,
    model: Optional[nn.Module] = None,
    optimizer: Optional[Optimizer] = None,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Simple function to load a checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load weights into (optional)
        optimizer: Optimizer to load state into (optional)
        device: Device to load checkpoint to
        
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(path, map_location=device)
    
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    return checkpoint
