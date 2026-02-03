#!/usr/bin/env python3
"""
Inference script for GodGPT.

Usage:
    python scripts/inference.py --checkpoint checkpoints/best_checkpoint.pt --prompt "Once upon a time"

Interactive mode:
    python scripts/inference.py --checkpoint checkpoints/best_checkpoint.pt --interactive
"""

import argparse
import os
import sys

import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from godgpt import GodGPT, BPETokenizer
from godgpt.inference import GodGPTInference


def main():
    parser = argparse.ArgumentParser(description="Generate text with GodGPT")
    
    # Model
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--tokenizer", type=str, default=None,
                       help="Path to tokenizer file (default: same dir as checkpoint)")
    
    # Generation parameters
    parser.add_argument("--prompt", type=str, default=None,
                       help="Input prompt for generation")
    parser.add_argument("--max-tokens", type=int, default=100,
                       help="Maximum tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                       help="Sampling temperature")
    parser.add_argument("--top-k", type=int, default=50,
                       help="Top-k sampling")
    parser.add_argument("--top-p", type=float, default=0.9,
                       help="Nucleus sampling probability")
    parser.add_argument("--repetition-penalty", type=float, default=1.1,
                       help="Repetition penalty")
    parser.add_argument("--no-sample", action="store_true",
                       help="Use greedy decoding instead of sampling")
    
    # Mode
    parser.add_argument("--interactive", action="store_true",
                       help="Interactive generation mode")
    
    # Hardware
    parser.add_argument("--device", type=str, default="cuda",
                       help="Device to use (cuda/cpu)")
    
    args = parser.parse_args()
    
    # Determine tokenizer path
    if args.tokenizer is None:
        checkpoint_dir = os.path.dirname(args.checkpoint)
        args.tokenizer = os.path.join(checkpoint_dir, "tokenizer.json")
    
    # Load tokenizer
    if not os.path.exists(args.tokenizer):
        print(f"Error: Tokenizer not found at {args.tokenizer}")
        print("Please specify tokenizer path with --tokenizer")
        sys.exit(1)
    
    print(f"Loading tokenizer from {args.tokenizer}")
    tokenizer = BPETokenizer.load(args.tokenizer)
    
    # Load model
    print(f"Loading model from {args.checkpoint}")
    inference = GodGPTInference.from_pretrained(
        args.checkpoint,
        tokenizer,
        device=args.device
    )
    print("Model loaded successfully!")
    
    def generate(prompt: str) -> str:
        return inference.generate(
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            do_sample=not args.no_sample
        )
    
    if args.interactive:
        print("\n" + "="*50)
        print("GodGPT Interactive Mode")
        print("Type 'quit' or 'exit' to stop")
        print("="*50 + "\n")
        
        while True:
            try:
                prompt = input("You: ").strip()
                
                if prompt.lower() in ["quit", "exit"]:
                    print("Goodbye!")
                    break
                
                if not prompt:
                    continue
                
                print("\nGodGPT: ", end="", flush=True)
                output = generate(prompt)
                # Remove the prompt from output if present
                if output.startswith(prompt):
                    output = output[len(prompt):]
                print(output.strip())
                print()
                
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    
    elif args.prompt:
        print(f"\nPrompt: {args.prompt}")
        print("-" * 50)
        output = generate(args.prompt)
        print(output)
    
    else:
        print("Error: Please provide --prompt or use --interactive mode")
        sys.exit(1)


if __name__ == "__main__":
    main()
