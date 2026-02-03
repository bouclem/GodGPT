"""
Logging utilities for GodGPT training.
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
import json


class GodGPTLogger:
    """Logger with support for console output and file logging."""
    
    def __init__(
        self,
        name: str = "godgpt",
        log_dir: Optional[str] = None,
        level: int = logging.INFO
    ):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers = []  # Clear existing handlers
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_format = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        console_handler.setFormatter(console_format)
        self.logger.addHandler(console_handler)
        
        # File handler (if log_dir specified)
        self.log_file = None
        if log_dir:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.log_file = log_path / f"training_{timestamp}.log"
            
            file_handler = logging.FileHandler(self.log_file)
            file_handler.setLevel(level)
            file_format = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] [%(filename)s:%(lineno)d] %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S"
            )
            file_handler.setFormatter(file_format)
            self.logger.addHandler(file_handler)
        
        # Metrics storage
        self.metrics_history: Dict[str, list] = {}
    
    def info(self, msg: str) -> None:
        """Log info message."""
        self.logger.info(msg)
    
    def warning(self, msg: str) -> None:
        """Log warning message."""
        self.logger.warning(msg)
    
    def error(self, msg: str) -> None:
        """Log error message."""
        self.logger.error(msg)
    
    def debug(self, msg: str) -> None:
        """Log debug message."""
        self.logger.debug(msg)
    
    def log_metrics(self, step: int, metrics: Dict[str, float]) -> None:
        """Log training metrics."""
        # Store metrics
        for key, value in metrics.items():
            if key not in self.metrics_history:
                self.metrics_history[key] = []
            self.metrics_history[key].append({"step": step, "value": value})
        
        # Format and log
        metrics_str = " | ".join([f"{k}: {v:.4f}" for k, v in metrics.items()])
        self.info(f"Step {step} | {metrics_str}")
    
    def log_model_info(self, config: Any, num_params: int) -> None:
        """Log model configuration info."""
        self.info("=" * 60)
        self.info("GodGPT Model Configuration")
        self.info("=" * 60)
        self.info(f"Vocab Size: {config.vocab_size:,}")
        self.info(f"Hidden Size: {config.hidden_size}")
        self.info(f"Num Layers: {config.num_layers}")
        self.info(f"Max Sequence Length: {config.max_seq_length:,}")
        self.info(f"Use MoE: {config.use_moe}")
        if config.use_moe:
            self.info(f"  Num Experts: {config.moe.num_experts}")
            self.info(f"  Top-K Experts: {config.moe.num_experts_per_tok}")
        self.info(f"Mamba State Dim: {config.mamba.d_state}")
        self.info(f"Mamba Conv Width: {config.mamba.d_conv}")
        self.info("-" * 60)
        self.info(f"Total Parameters: {num_params:,}")
        self.info("=" * 60)
    
    def save_metrics(self, path: str) -> None:
        """Save metrics history to JSON file."""
        with open(path, "w") as f:
            json.dump(self.metrics_history, f, indent=2)
    
    def get_metric_history(self, metric_name: str) -> list:
        """Get history for a specific metric."""
        return self.metrics_history.get(metric_name, [])


class MetricsTracker:
    """Tracks and computes running averages of metrics."""
    
    def __init__(self):
        self.metrics: Dict[str, list] = {}
    
    def update(self, name: str, value: float) -> None:
        """Add a new value for a metric."""
        if name not in self.metrics:
            self.metrics[name] = []
        self.metrics[name].append(value)
    
    def get_average(self, name: str) -> float:
        """Get the average of a metric."""
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return 0.0
        return sum(self.metrics[name]) / len(self.metrics[name])
    
    def get_last(self, name: str) -> float:
        """Get the last value of a metric."""
        if name not in self.metrics or len(self.metrics[name]) == 0:
            return 0.0
        return self.metrics[name][-1]
    
    def get_all_averages(self) -> Dict[str, float]:
        """Get averages for all metrics."""
        return {name: self.get_average(name) for name in self.metrics}
    
    def reset(self) -> None:
        """Reset all metrics."""
        self.metrics = {}
    
    def reset_metric(self, name: str) -> None:
        """Reset a specific metric."""
        if name in self.metrics:
            self.metrics[name] = []
