#!/usr/bin/env python3
"""
Training script for GodGPT.

Usage:
    python scripts/train.py --config configs/default.yaml --data data/train.txt

Example:
    python scripts/train.py \
        --config configs/small.yaml \
        --train-data data/train.txt \
        --val-data data/val.txt \
        --batch-size 8 \
        --max-steps 10000
"""

import argparse
import os
import sys
import random

import numpy as np
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from godgpt import GodGPT, GodGPTConfig, BPETokenizer
from godgpt.utils.config import TrainingConfig
from godgpt.training import Trainer, create_dataloader


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description="Train GodGPT model")
    
    # Model configuration
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                       help="Path to model configuration file")
    
    # Data
    parser.add_argument("--train-data", type=str, required=True,
                       help="Path to training data file")
    parser.add_argument("--val-data", type=str, default=None,
                       help="Path to validation data file")
    parser.add_argument("--tokenizer", type=str, default=None,
                       help="Path to pre-trained tokenizer (JSON)")
    parser.add_argument("--vocab-size", type=int, default=8000,
                       help="Vocabulary size for tokenizer training")
    
    # Training parameters
    parser.add_argument("--batch-size", type=int, default=32,
                       help="Batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1,
                       help="Gradient accumulation steps")
    parser.add_argument("--learning-rate", type=float, default=3e-4,
                       help="Learning rate")
    parser.add_argument("--max-steps", type=int, default=100000,
                       help="Maximum training steps")
    parser.add_argument("--warmup-steps", type=int, default=1000,
                       help="Warmup steps")
    
    # Checkpointing
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                       help="Directory for checkpoints")
    parser.add_argument("--resume-from", type=str, default=None,
                       help="Path to checkpoint to resume from")
    parser.add_argument("--save-interval", type=int, default=1000,
                       help="Save checkpoint every N steps")
    parser.add_argument("--eval-interval", type=int, default=500,
                       help="Evaluate every N steps")
    
    # Hardware
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda/cpu)")
    parser.add_argument("--mixed-precision", action="store_true",
                       help="Use mixed precision training")
    parser.add_argument("--compile", action="store_true",
                       help="Use torch.compile (PyTorch 2.0+)")
    
    # Misc
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    parser.add_argument("--log-interval", type=int, default=10,
                       help="Log every N steps")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Load model configuration
    print(f"Loading configuration from {args.config}")
    model_config = GodGPTConfig.load(args.config)
    
    # Update vocab size if training tokenizer
    if args.tokenizer is None:
        model_config.vocab_size = args.vocab_size
    
    # Create or load tokenizer
    if args.tokenizer and os.path.exists(args.tokenizer):
        print(f"Loading tokenizer from {args.tokenizer}")
        tokenizer = BPETokenizer.load(args.tokenizer)
        model_config.vocab_size = len(tokenizer)
    else:
        print(f"Training BPE tokenizer with vocab_size={args.vocab_size}")
        tokenizer = BPETokenizer(vocab_size=args.vocab_size)
        
        # Load training data for tokenizer training
        with open(args.train_data, "r", encoding="utf-8") as f:
            texts = f.read().split("\n")
        
        tokenizer.train(texts[:10000], verbose=True)  # Train on subset
        
        # Save tokenizer
        tokenizer_path = os.path.join(args.checkpoint_dir, "tokenizer.json")
        os.makedirs(args.checkpoint_dir, exist_ok=True)
        tokenizer.save(tokenizer_path)
        print(f"Saved tokenizer to {tokenizer_path}")
        
        model_config.vocab_size = len(tokenizer)
    
    print(f"Vocabulary size: {model_config.vocab_size}")
    
    # Create model
    print("Creating model...")
    model = GodGPT(model_config)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
    
    # Create training config
    training_config = TrainingConfig(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        save_interval=args.save_interval,
        eval_interval=args.eval_interval,
        log_interval=args.log_interval,
        device=args.device,
        mixed_precision=args.mixed_precision,
        compile_model=args.compile,
        seed=args.seed,
        train_data_path=args.train_data,
        val_data_path=args.val_data
    )
    
    # Create dataloaders
    print(f"Loading training data from {args.train_data}")
    train_dataloader = create_dataloader(
        args.train_data,
        tokenizer,
        batch_size=args.batch_size,
        max_length=model_config.max_seq_length,
        shuffle=True
    )
    
    val_dataloader = None
    if args.val_data:
        print(f"Loading validation data from {args.val_data}")
        val_dataloader = create_dataloader(
            args.val_data,
            tokenizer,
            batch_size=args.batch_size,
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
    print("Starting training...")
    results = trainer.train()
    
    print("\nTraining complete!")
    print(f"Final step: {results['final_step']}")
    print(f"Best validation loss: {results['best_val_loss']:.4f}")


if __name__ == "__main__":
    main()
