#!/usr/bin/env python3
"""
Quick start example for GodGPT.

This script demonstrates how to:
1. Create a small GodGPT model
2. Train a tokenizer
3. Perform a simple forward pass
4. Generate text
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from godgpt import GodGPT, GodGPTConfig, MambaConfig, MoEConfig, BPETokenizer


def main():
    print("="*60)
    print("GodGPT Quick Start Example")
    print("="*60)
    
    # Sample text for demonstration
    sample_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning is transforming the world.",
        "Neural networks can learn complex patterns.",
        "Language models understand context and meaning.",
        "Artificial intelligence continues to advance rapidly."
    ]
    
    # 1. Train a simple tokenizer
    print("\n1. Training tokenizer...")
    tokenizer = BPETokenizer(vocab_size=1000, min_frequency=1)
    tokenizer.train(sample_texts * 100, verbose=False)  # Repeat for more data
    print(f"   Vocabulary size: {len(tokenizer)}")
    
    # Test tokenizer
    test_text = "Hello world!"
    tokens = tokenizer.encode(test_text)
    decoded = tokenizer.decode(tokens)
    print(f"   Test: '{test_text}' -> {tokens} -> '{decoded}'")
    
    # 2. Create model configuration
    print("\n2. Creating model configuration...")
    config = GodGPTConfig(
        vocab_size=len(tokenizer),
        hidden_size=128,
        num_layers=2,
        max_seq_length=64,
        mamba=MambaConfig(
            d_model=128,
            d_state=8,
            d_conv=4,
            expand=2
        ),
        moe=MoEConfig(
            num_experts=4,
            num_experts_per_tok=2,
            expert_dim=256
        ),
        use_moe=True,
        dropout=0.1
    )
    print(f"   Hidden size: {config.hidden_size}")
    print(f"   Num layers: {config.num_layers}")
    print(f"   Num experts: {config.moe.num_experts}")
    print(f"   Top-k experts: {config.moe.num_experts_per_tok}")
    
    # 3. Create model
    print("\n3. Creating model...")
    model = GodGPT(config)
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"   Total parameters: {num_params:,}")
    
    # 4. Forward pass
    print("\n4. Testing forward pass...")
    input_text = "Hello world"
    input_ids = torch.tensor([tokenizer.encode(input_text)])
    
    print(f"   Input: '{input_text}'")
    print(f"   Input IDs: {input_ids.tolist()}")
    
    with torch.no_grad():
        output = model(input_ids)
    
    print(f"   Output logits shape: {output['logits'].shape}")
    print(f"   Auxiliary loss: {output['aux_loss'].item():.4f}")
    
    # 5. Test with labels (compute loss)
    print("\n5. Testing loss computation...")
    labels = input_ids.clone()
    
    with torch.no_grad():
        output = model(input_ids, labels=labels)
    
    print(f"   Language modeling loss: {output['loss'].item():.4f}")
    
    # 6. Generate text
    print("\n6. Generating text...")
    model.eval()
    
    prompt = "The"
    prompt_ids = torch.tensor([tokenizer.encode(prompt)])
    
    print(f"   Prompt: '{prompt}'")
    
    with torch.no_grad():
        generated_ids = model.generate(
            prompt_ids,
            max_new_tokens=20,
            temperature=0.8,
            top_k=10,
            do_sample=True
        )
    
    generated_text = tokenizer.decode(generated_ids[0].tolist())
    print(f"   Generated: '{generated_text}'")
    
    # 7. Save and load model
    print("\n7. Testing save/load...")
    save_path = "/tmp/godgpt_test.pt"
    model.save_pretrained(save_path)
    print(f"   Saved to: {save_path}")
    
    loaded_model = GodGPT.from_pretrained(save_path)
    print(f"   Loaded successfully!")
    
    # Verify loaded model produces same output
    with torch.no_grad():
        original_out = model(input_ids)
        loaded_out = loaded_model(input_ids)
    
    diff = (original_out['logits'] - loaded_out['logits']).abs().max().item()
    print(f"   Max difference in logits: {diff:.2e}")
    
    print("\n" + "="*60)
    print("Quick start complete!")
    print("="*60)


if __name__ == "__main__":
    main()
