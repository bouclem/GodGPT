#!/usr/bin/env python3
"""
Example: Analyzing Mamba and MoE components individually.

This script demonstrates how to:
1. Use Mamba blocks for sequence modeling
2. Use MoE layers with different configurations
3. Inspect expert routing behavior
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from godgpt.model.mamba import MambaBlock, MambaLayer
from godgpt.model.moe import MoELayer, Router, Expert
from godgpt.utils.config import MambaConfig, MoEConfig


def demo_mamba():
    """Demonstrate Mamba (State Space Model) component."""
    print("="*60)
    print("Mamba (State Space Model) Demo")
    print("="*60)
    
    # Create Mamba configuration
    config = MambaConfig(
        d_model=256,
        d_state=16,
        d_conv=4,
        expand=2
    )
    
    print(f"\nMamba Configuration:")
    print(f"  d_model (hidden size): {config.d_model}")
    print(f"  d_state (state expansion): {config.d_state}")
    print(f"  d_conv (convolution width): {config.d_conv}")
    print(f"  expand (expansion factor): {config.expand}")
    
    # Create Mamba block
    mamba = MambaBlock(config)
    
    num_params = sum(p.numel() for p in mamba.parameters())
    print(f"\nMamba block parameters: {num_params:,}")
    
    # Test with different sequence lengths
    batch_size = 2
    
    for seq_len in [32, 64, 128, 256]:
        x = torch.randn(batch_size, seq_len, config.d_model)
        
        with torch.no_grad():
            output, cache = mamba(x)
        
        print(f"\nSequence length {seq_len}:")
        print(f"  Input shape: {x.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Cache (conv): {cache[0].shape}")
        print(f"  Cache (ssm): {cache[1].shape}")
    
    # Demonstrate incremental generation (using cache)
    print("\n--- Incremental Generation ---")
    
    # Initial forward pass
    x_init = torch.randn(1, 16, config.d_model)
    with torch.no_grad():
        out_init, cache = mamba(x_init)
    
    print(f"Initial: {x_init.shape} -> {out_init.shape}")
    
    # Incremental step (single token)
    x_step = torch.randn(1, 1, config.d_model)
    with torch.no_grad():
        out_step, cache = mamba(x_step, cache)
    
    print(f"Incremental: {x_step.shape} -> {out_step.shape}")


def demo_moe():
    """Demonstrate Mixture of Experts component."""
    print("\n" + "="*60)
    print("Mixture of Experts (MoE) Demo")
    print("="*60)
    
    hidden_size = 256
    
    # Create MoE configuration
    config = MoEConfig(
        num_experts=8,
        num_experts_per_tok=2,
        expert_dim=1024,
        router_aux_loss_coef=0.01
    )
    
    print(f"\nMoE Configuration:")
    print(f"  num_experts: {config.num_experts}")
    print(f"  num_experts_per_tok (top-k): {config.num_experts_per_tok}")
    print(f"  expert_dim: {config.expert_dim}")
    
    # Create MoE layer
    moe = MoELayer(hidden_size, config)
    
    num_params = sum(p.numel() for p in moe.parameters())
    print(f"\nMoE layer parameters: {num_params:,}")
    print(f"  Parameters per expert: {num_params // config.num_experts:,}")
    
    # Test forward pass
    batch_size = 2
    seq_len = 32
    x = torch.randn(batch_size, seq_len, hidden_size)
    
    with torch.no_grad():
        output, aux_loss = moe(x)
    
    print(f"\nForward pass:")
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output.shape}")
    print(f"  Auxiliary loss: {aux_loss.item():.4f}")
    
    # Analyze routing behavior
    print("\n--- Routing Analysis ---")
    
    router = moe.router
    router_logits = router.gate(moe.layer_norm(x))
    routing_weights, selected_experts, _ = router(moe.layer_norm(x))
    
    print(f"Router logits shape: {router_logits.shape}")
    print(f"Routing weights shape: {routing_weights.shape}")
    print(f"Selected experts shape: {selected_experts.shape}")
    
    # Count expert usage
    expert_usage = torch.zeros(config.num_experts)
    for expert_idx in selected_experts.flatten():
        expert_usage[expert_idx] += 1
    
    print("\nExpert usage distribution:")
    total_assignments = expert_usage.sum().item()
    for i, count in enumerate(expert_usage):
        pct = 100 * count.item() / total_assignments
        bar = "#" * int(pct / 2)
        print(f"  Expert {i}: {count.item():3.0f} ({pct:5.1f}%) {bar}")
    
    # Test with different top-k values
    print("\n--- Effect of Top-K ---")
    
    for top_k in [1, 2, 4]:
        config_k = MoEConfig(
            num_experts=8,
            num_experts_per_tok=top_k,
            expert_dim=1024
        )
        moe_k = MoELayer(hidden_size, config_k)
        
        with torch.no_grad():
            out_k, aux_k = moe_k(x)
        
        print(f"  Top-{top_k}: aux_loss = {aux_k.item():.4f}")


def demo_individual_expert():
    """Demonstrate individual expert behavior."""
    print("\n" + "="*60)
    print("Individual Expert Demo")
    print("="*60)
    
    hidden_size = 256
    expert_dim = 1024
    
    expert = Expert(hidden_size, expert_dim)
    
    num_params = sum(p.numel() for p in expert.parameters())
    print(f"\nExpert parameters: {num_params:,}")
    
    x = torch.randn(2, 32, hidden_size)
    
    with torch.no_grad():
        output = expert(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    
    # Check activation statistics
    print(f"Input mean/std: {x.mean().item():.4f} / {x.std().item():.4f}")
    print(f"Output mean/std: {output.mean().item():.4f} / {output.std().item():.4f}")


if __name__ == "__main__":
    demo_mamba()
    demo_moe()
    demo_individual_expert()
    
    print("\n" + "="*60)
    print("All demos complete!")
    print("="*60)
