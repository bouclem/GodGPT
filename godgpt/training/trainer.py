"""
Training loop and trainer class for GodGPT.

Provides a complete training infrastructure with:
- Gradient accumulation
- Mixed precision training
- Learning rate scheduling
- Checkpointing
- Logging and metrics
"""

import math
import time
from typing import Optional, Dict, Any, Callable

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler

from godgpt.model.godgpt import GodGPT
from godgpt.utils.config import GodGPTConfig, TrainingConfig
from godgpt.utils.logger import GodGPTLogger, MetricsTracker
from godgpt.training.checkpointing import CheckpointManager
from godgpt.training.dataloader import create_dataloader


class Trainer:
    """
    Trainer class for GodGPT models.
    
    Handles the complete training workflow including:
    - Data loading
    - Optimization
    - Gradient accumulation
    - Mixed precision
    - Checkpointing
    - Evaluation
    """
    
    def __init__(
        self,
        model: GodGPT,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        val_dataloader: Optional[DataLoader] = None,
        tokenizer: Any = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: GodGPT model to train
            config: Training configuration
            train_dataloader: DataLoader for training data
            val_dataloader: Optional DataLoader for validation data
            tokenizer: Tokenizer (for generation during evaluation)
        """
        self.model = model
        self.config = config
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.tokenizer = tokenizer
        
        # Setup device
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")
        self.model = self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        self.scheduler = self._create_scheduler()
        
        # Setup mixed precision
        self.scaler = GradScaler() if config.mixed_precision and self.device.type == "cuda" else None
        
        # Setup logging
        self.logger = GodGPTLogger(
            name="godgpt",
            log_dir=config.checkpoint_dir
        )
        
        # Setup checkpointing
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=config.checkpoint_dir,
            max_checkpoints=5
        )
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_val_loss = float("inf")
        
        # Metrics tracker
        self.metrics = MetricsTracker()
        
        # Compile model if requested (PyTorch 2.0+)
        if config.compile_model and hasattr(torch, "compile"):
            self.logger.info("Compiling model with torch.compile")
            self.model = torch.compile(self.model)
        
        # Log model info
        num_params = sum(p.numel() for p in model.parameters())
        self.logger.log_model_info(model.config, num_params)
    
    def _create_optimizer(self) -> AdamW:
        """Create optimizer with weight decay."""
        # Separate parameters for weight decay
        decay_params = []
        no_decay_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            # Don't apply weight decay to biases and layer norms
            if "bias" in name or "layer_norm" in name or "LayerNorm" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        
        optimizer_groups = [
            {"params": decay_params, "weight_decay": self.config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0}
        ]
        
        return AdamW(
            optimizer_groups,
            lr=self.config.learning_rate,
            betas=(self.config.beta1, self.config.beta2)
        )
    
    def _create_scheduler(self) -> LambdaLR:
        """Create learning rate scheduler."""
        warmup_steps = self.config.warmup_steps
        max_steps = self.config.max_steps
        min_lr = self.config.min_lr
        max_lr = self.config.learning_rate
        
        def lr_lambda(step: int) -> float:
            # Warmup phase
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            
            # Decay phase
            progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            
            if self.config.lr_scheduler == "cosine":
                # Cosine decay
                return min_lr / max_lr + 0.5 * (1 - min_lr / max_lr) * (
                    1 + math.cos(math.pi * progress)
                )
            elif self.config.lr_scheduler == "linear":
                # Linear decay
                return max(min_lr / max_lr, 1 - progress)
            else:
                # Constant
                return 1.0
        
        return LambdaLR(self.optimizer, lr_lambda)
    
    def train(self) -> Dict[str, Any]:
        """
        Run the training loop.
        
        Returns:
            Dictionary with training results
        """
        self.logger.info("Starting training")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Batch size: {self.config.batch_size}")
        self.logger.info(f"Gradient accumulation steps: {self.config.gradient_accumulation_steps}")
        self.logger.info(f"Effective batch size: {self.config.batch_size * self.config.gradient_accumulation_steps}")
        
        # Resume from checkpoint if specified
        if self.config.resume_from:
            self._resume_from_checkpoint(self.config.resume_from)
        
        # Training loop
        self.model.train()
        train_iter = iter(self.train_dataloader)
        
        start_time = time.time()
        
        while self.global_step < self.config.max_steps:
            # Get next batch
            try:
                batch = next(train_iter)
            except StopIteration:
                self.epoch += 1
                train_iter = iter(self.train_dataloader)
                batch = next(train_iter)
            
            # Training step
            metrics = self._training_step(batch)
            
            # Logging
            if self.global_step % self.config.log_interval == 0:
                elapsed = time.time() - start_time
                tokens_per_sec = (
                    self.config.batch_size * 
                    self.config.gradient_accumulation_steps * 
                    batch["input_ids"].shape[1] * 
                    self.config.log_interval
                ) / elapsed
                
                metrics["tokens_per_sec"] = tokens_per_sec
                metrics["lr"] = self.optimizer.param_groups[0]["lr"]
                
                self.logger.log_metrics(self.global_step, metrics)
                self.metrics.reset()
                start_time = time.time()
            
            # Evaluation
            if self.val_dataloader and self.global_step % self.config.eval_interval == 0:
                val_metrics = self.evaluate()
                self.logger.log_metrics(self.global_step, {"val_" + k: v for k, v in val_metrics.items()})
                
                # Check for best model
                if val_metrics["loss"] < self.best_val_loss:
                    self.best_val_loss = val_metrics["loss"]
                    self._save_checkpoint(is_best=True)
                
                self.model.train()
            
            # Checkpointing
            if self.global_step % self.config.save_interval == 0:
                self._save_checkpoint()
        
        # Final checkpoint
        self._save_checkpoint()
        
        self.logger.info("Training complete!")
        
        return {
            "final_step": self.global_step,
            "best_val_loss": self.best_val_loss,
            "final_train_loss": self.metrics.get_average("loss")
        }
    
    def _training_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Execute a single training step with gradient accumulation.
        
        Args:
            batch: Dictionary with input_ids and labels
            
        Returns:
            Dictionary with loss metrics
        """
        # Move batch to device
        input_ids = batch["input_ids"].to(self.device)
        labels = batch["labels"].to(self.device)
        
        # Gradient accumulation
        accumulation_step = self.global_step % self.config.gradient_accumulation_steps
        
        # Forward pass with optional mixed precision
        with autocast(enabled=self.scaler is not None):
            outputs = self.model(input_ids, labels=labels)
            loss = outputs["loss"] / self.config.gradient_accumulation_steps
        
        # Backward pass
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Track metrics
        self.metrics.update("loss", outputs["loss"].item())
        self.metrics.update("aux_loss", outputs["aux_loss"].item())
        
        # Optimizer step after accumulation
        if (accumulation_step + 1) == self.config.gradient_accumulation_steps:
            # Gradient clipping
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
            
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.grad_clip
            )
            self.metrics.update("grad_norm", grad_norm.item())
            
            # Optimizer step
            if self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.scheduler.step()
            self.optimizer.zero_grad()
            
            self.global_step += 1
        
        return self.metrics.get_all_averages()
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """
        Run evaluation on validation set.
        
        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        
        total_loss = 0.0
        total_aux_loss = 0.0
        num_batches = 0
        
        for batch in self.val_dataloader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            with autocast(enabled=self.scaler is not None):
                outputs = self.model(input_ids, labels=labels)
            
            total_loss += outputs["loss"].item()
            total_aux_loss += outputs["aux_loss"].item()
            num_batches += 1
        
        avg_loss = total_loss / max(1, num_batches)
        avg_aux_loss = total_aux_loss / max(1, num_batches)
        
        # Calculate perplexity
        perplexity = math.exp(min(avg_loss, 100))  # Cap to avoid overflow
        
        return {
            "loss": avg_loss,
            "aux_loss": avg_aux_loss,
            "perplexity": perplexity
        }
    
    def _save_checkpoint(self, is_best: bool = False):
        """Save training checkpoint."""
        self.checkpoint_manager.save(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            step=self.global_step,
            epoch=self.epoch,
            metrics={"val_loss": self.best_val_loss},
            config=self.model.config,
            is_best=is_best
        )
        self.logger.info(f"Saved checkpoint at step {self.global_step}")
    
    def _resume_from_checkpoint(self, path: str):
        """Resume training from checkpoint."""
        self.logger.info(f"Resuming from checkpoint: {path}")
        
        checkpoint = self.checkpoint_manager.load(
            path=path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler
        )
        
        self.global_step = checkpoint.get("step", 0)
        self.epoch = checkpoint.get("epoch", 0)
        self.best_val_loss = checkpoint.get("metrics", {}).get("val_loss", float("inf"))
        
        self.logger.info(f"Resumed from step {self.global_step}, epoch {self.epoch}")


def train_model(
    model_config: GodGPTConfig,
    training_config: TrainingConfig,
    tokenizer: Any
) -> GodGPT:
    """
    High-level function to train a GodGPT model.
    
    Args:
        model_config: Model configuration
        training_config: Training configuration
        tokenizer: Tokenizer instance
        
    Returns:
        Trained model
    """
    # Create model
    model = GodGPT(model_config)
    
    # Create dataloaders
    train_dataloader = create_dataloader(
        training_config.train_data_path,
        tokenizer,
        batch_size=training_config.batch_size,
        max_length=model_config.max_seq_length,
        shuffle=True
    )
    
    val_dataloader = None
    if training_config.val_data_path:
        val_dataloader = create_dataloader(
            training_config.val_data_path,
            tokenizer,
            batch_size=training_config.batch_size,
            max_length=model_config.max_seq_length,
            shuffle=False
        )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        config=training_config,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        tokenizer=tokenizer
    )
    
    # Train
    trainer.train()
    
    return model
