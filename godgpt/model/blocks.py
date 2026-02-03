"""
GodGPT blocks combining Mamba (State Space Model) and Mixture of Experts.

Each block consists of:
1. Mamba layer for sequence modeling (linear complexity)
2. MoE layer for feed-forward processing (sparse computation)
"""

from typing import Tuple, Optional, List

import torch
import torch.nn as nn

from godgpt.model.mamba import MambaLayer
from godgpt.model.moe import MoELayer, Expert
from godgpt.utils.config import GodGPTConfig


class StandardFFN(nn.Module):
    """
    Standard Feed-Forward Network (non-MoE version).
    
    Used in layers where MoE is not applied.
    Uses SwiGLU activation for better performance.
    """
    
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        dropout: float = 0.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        
        # SwiGLU-style architecture
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            
        Returns:
            output: Output tensor of shape (batch, seq_len, hidden_size)
            aux_loss: Zero tensor (no auxiliary loss for standard FFN)
        """
        residual = x
        x = self.layer_norm(x)
        
        # SwiGLU activation
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        hidden = self.dropout(hidden)
        output = self.down_proj(hidden)
        
        # Residual connection
        output = output + residual
        
        # Return zero auxiliary loss for compatibility with MoE interface
        aux_loss = torch.tensor(0.0, device=x.device)
        
        return output, aux_loss


class MambaMoEBlock(nn.Module):
    """
    A single Mamba-MoE block.
    
    Architecture:
    1. Mamba layer (state space model for sequence mixing)
    2. MoE layer or Standard FFN (for channel mixing)
    
    This block replaces the traditional attention + FFN pattern
    in transformers with a more efficient alternative.
    """
    
    def __init__(
        self,
        config: GodGPTConfig,
        layer_idx: int,
        use_moe: bool = True
    ):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.use_moe = use_moe
        
        # Mamba layer for sequence modeling
        self.mamba = MambaLayer(
            config=config.mamba,
            dropout=config.dropout
        )
        
        # Feed-forward layer (MoE or standard)
        if use_moe:
            self.ffn = MoELayer(
                hidden_size=config.hidden_size,
                config=config.moe,
                dropout=config.dropout
            )
        else:
            self.ffn = StandardFFN(
                hidden_size=config.hidden_size,
                intermediate_size=config.moe.expert_dim,
                dropout=config.dropout
            )
    
    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass through Mamba-MoE block.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            cache: Optional Mamba state cache
            
        Returns:
            output: Output tensor of shape (batch, seq_len, hidden_size)
            aux_loss: Auxiliary loss from MoE routing (0 if using standard FFN)
            new_cache: Updated Mamba state cache
        """
        # Mamba layer (sequence mixing)
        x, new_cache = self.mamba(x, cache)
        
        # FFN layer (channel mixing)
        x, aux_loss = self.ffn(x)
        
        return x, aux_loss, new_cache


class GodGPTBlockStack(nn.Module):
    """
    Stack of Mamba-MoE blocks forming the core of GodGPT.
    
    Supports:
    - Configurable MoE frequency (every N layers)
    - Gradient checkpointing for memory efficiency
    - KV caching for efficient generation
    """
    
    def __init__(self, config: GodGPTConfig):
        super().__init__()
        self.config = config
        self.num_layers = config.num_layers
        
        # Create blocks
        self.blocks = nn.ModuleList()
        for i in range(config.num_layers):
            # Apply MoE every moe_frequency layers
            use_moe = config.use_moe and (i % config.moe_frequency == 0)
            
            block = MambaMoEBlock(
                config=config,
                layer_idx=i,
                use_moe=use_moe
            )
            self.blocks.append(block)
        
        # Gradient checkpointing flag
        self.gradient_checkpointing = False
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing for memory efficiency."""
        self.gradient_checkpointing = True
    
    def disable_gradient_checkpointing(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing = False
    
    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[List[Tuple[torch.Tensor, torch.Tensor]]]]:
        """
        Forward pass through all blocks.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            cache: Optional list of Mamba state caches (one per layer)
            use_cache: Whether to return updated cache
            
        Returns:
            output: Output tensor of shape (batch, seq_len, hidden_size)
            total_aux_loss: Sum of auxiliary losses from all MoE layers
            new_cache: List of updated state caches (if use_cache=True)
        """
        total_aux_loss = torch.tensor(0.0, device=x.device)
        new_cache = [] if use_cache else None
        
        for i, block in enumerate(self.blocks):
            layer_cache = cache[i] if cache is not None else None
            
            if self.gradient_checkpointing and self.training:
                # Use gradient checkpointing during training
                x, aux_loss, layer_new_cache = torch.utils.checkpoint.checkpoint(
                    block, x, layer_cache,
                    use_reentrant=False
                )
            else:
                x, aux_loss, layer_new_cache = block(x, layer_cache)
            
            total_aux_loss = total_aux_loss + aux_loss
            
            if use_cache:
                new_cache.append(layer_new_cache)
        
        return x, total_aux_loss, new_cache


class OutputProjection(nn.Module):
    """
    Output projection layer for next-token prediction.
    
    Projects hidden states to vocabulary logits.
    Optionally shares weights with token embedding.
    """
    
    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        tie_weights: bool = True
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.tie_weights = tie_weights
        
        # Layer norm before projection
        self.layer_norm = nn.LayerNorm(hidden_size)
        
        # Output projection (may be tied with input embeddings)
        if not tie_weights:
            self.output_proj = nn.Linear(hidden_size, vocab_size, bias=False)
        else:
            self.output_proj = None
    
    def forward(
        self,
        x: torch.Tensor,
        embedding_weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Project hidden states to vocabulary logits.
        
        Args:
            x: Hidden states of shape (batch, seq_len, hidden_size)
            embedding_weight: Token embedding weights for tied projection
            
        Returns:
            Logits of shape (batch, seq_len, vocab_size)
        """
        x = self.layer_norm(x)
        
        if self.tie_weights and embedding_weight is not None:
            # Use transposed embedding weights
            logits = torch.nn.functional.linear(x, embedding_weight)
        elif self.output_proj is not None:
            logits = self.output_proj(x)
        else:
            raise ValueError(
                "Either provide embedding_weight for tied projection "
                "or set tie_weights=False"
            )
        
        return logits
