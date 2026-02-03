"""
Mixture of Experts (MoE) implementation.

This module implements sparse MoE layers where only a subset of experts
process each token, enabling scaling model capacity without proportionally
increasing computation.
"""

from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from godgpt.utils.config import MoEConfig


class Expert(nn.Module):
    """
    A single expert network - a standard feed-forward network.
    
    Architecture: Linear -> Activation -> Linear
    Uses SwiGLU activation for better performance.
    """
    
    def __init__(self, hidden_size: int, expert_dim: int, dropout: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.expert_dim = expert_dim
        
        # SwiGLU-style gated FFN
        self.gate_proj = nn.Linear(hidden_size, expert_dim, bias=False)
        self.up_proj = nn.Linear(hidden_size, expert_dim, bias=False)
        self.down_proj = nn.Linear(expert_dim, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through expert.
        
        Args:
            x: Input tensor of shape (..., hidden_size)
            
        Returns:
            Output tensor of shape (..., hidden_size)
        """
        # SwiGLU activation: SiLU(gate_proj(x)) * up_proj(x)
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        hidden = gate * up
        hidden = self.dropout(hidden)
        output = self.down_proj(hidden)
        return output


class Router(nn.Module):
    """
    Router/Gating network that determines which experts process each token.
    
    Implements top-k routing with auxiliary load balancing loss to ensure
    experts are utilized evenly across tokens.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        router_aux_loss_coef: float = 0.01,
        router_z_loss_coef: float = 0.001
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.router_aux_loss_coef = router_aux_loss_coef
        self.router_z_loss_coef = router_z_loss_coef
        
        # Router projection
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute routing weights for each token.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            
        Returns:
            routing_weights: Normalized weights of shape (batch, seq_len, num_experts_per_tok)
            selected_experts: Expert indices of shape (batch, seq_len, num_experts_per_tok)
            aux_loss: Auxiliary load balancing loss (scalar)
        """
        batch_size, seq_len, hidden_size = x.shape
        
        # Compute router logits
        router_logits = self.gate(x)  # (batch, seq_len, num_experts)
        
        # Top-k routing
        routing_weights, selected_experts = torch.topk(
            router_logits, self.num_experts_per_tok, dim=-1
        )
        
        # Normalize routing weights using softmax
        routing_weights = F.softmax(routing_weights, dim=-1)
        
        # Compute auxiliary losses for load balancing
        aux_loss = self._compute_aux_loss(router_logits, selected_experts)
        
        return routing_weights, selected_experts, aux_loss
    
    def _compute_aux_loss(
        self,
        router_logits: torch.Tensor,
        selected_experts: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute load balancing auxiliary loss.
        
        This loss encourages the router to evenly distribute tokens across experts,
        preventing expert collapse where only a few experts are used.
        
        Components:
        1. Load balancing loss: Encourages equal expert utilization
        2. Router z-loss: Encourages router logits to have low magnitude for stability
        """
        batch_size, seq_len, num_experts = router_logits.shape
        num_tokens = batch_size * seq_len
        
        # Router probabilities
        router_probs = F.softmax(router_logits, dim=-1)  # (batch, seq_len, num_experts)
        router_probs = router_probs.view(-1, num_experts)  # (num_tokens, num_experts)
        
        # Flatten selected experts
        selected_experts_flat = selected_experts.view(-1, self.num_experts_per_tok)
        
        # Compute expert assignment matrix (which tokens go to which experts)
        expert_mask = torch.zeros(
            num_tokens, self.num_experts, 
            device=router_logits.device, dtype=router_logits.dtype
        )
        expert_mask.scatter_(1, selected_experts_flat, 1.0)
        
        # Load balancing loss
        # f_i = fraction of tokens assigned to expert i
        tokens_per_expert = expert_mask.sum(dim=0)  # (num_experts,)
        f = tokens_per_expert / num_tokens
        
        # P_i = average probability assigned to expert i
        P = router_probs.mean(dim=0)  # (num_experts,)
        
        # Auxiliary loss: n_experts * sum(f_i * P_i)
        # This is minimized when both f and P are uniform (1/num_experts each)
        load_balance_loss = self.num_experts * torch.sum(f * P)
        
        # Router z-loss for stability
        z_loss = torch.logsumexp(router_logits.view(-1, self.num_experts), dim=-1)
        z_loss = z_loss.square().mean()
        
        # Combined auxiliary loss
        aux_loss = (
            self.router_aux_loss_coef * load_balance_loss +
            self.router_z_loss_coef * z_loss
        )
        
        return aux_loss


class MoELayer(nn.Module):
    """
    Mixture of Experts layer that routes each token to top-k experts.
    
    This layer replaces the standard feed-forward network in transformer blocks,
    allowing for sparse computation where each token only activates a subset
    of the total model parameters.
    """
    
    def __init__(
        self,
        hidden_size: int,
        config: MoEConfig,
        dropout: float = 0.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.config = config
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.use_expert_residual = config.use_expert_residual
        
        # Create experts
        self.experts = nn.ModuleList([
            Expert(hidden_size, config.expert_dim, dropout)
            for _ in range(config.num_experts)
        ])
        
        # Router
        self.router = Router(
            hidden_size=hidden_size,
            num_experts=config.num_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            router_aux_loss_coef=config.router_aux_loss_coef,
            router_z_loss_coef=config.router_z_loss_coef
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through MoE layer.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            
        Returns:
            output: Output tensor of shape (batch, seq_len, hidden_size)
            aux_loss: Auxiliary load balancing loss
        """
        residual = x
        x = self.layer_norm(x)
        
        batch_size, seq_len, hidden_size = x.shape
        
        # Get routing decisions
        routing_weights, selected_experts, aux_loss = self.router(x)
        
        # Process tokens through selected experts
        output = self._route_tokens(x, routing_weights, selected_experts)
        
        # Residual connection
        if self.use_expert_residual:
            output = output + residual
        
        return output, aux_loss
    
    def _route_tokens(
        self,
        x: torch.Tensor,
        routing_weights: torch.Tensor,
        selected_experts: torch.Tensor
    ) -> torch.Tensor:
        """
        Route tokens to their selected experts and combine outputs.
        
        This implementation processes each expert separately to avoid
        memory issues with very large expert counts.
        """
        batch_size, seq_len, hidden_size = x.shape
        num_tokens = batch_size * seq_len
        
        # Flatten for processing
        x_flat = x.view(-1, hidden_size)  # (num_tokens, hidden_size)
        routing_weights = routing_weights.view(-1, self.num_experts_per_tok)
        selected_experts = selected_experts.view(-1, self.num_experts_per_tok)
        
        # Initialize output
        output = torch.zeros_like(x_flat)
        
        # Process each expert
        for expert_idx in range(self.num_experts):
            expert = self.experts[expert_idx]
            
            # Find tokens routed to this expert
            # expert_mask shape: (num_tokens, num_experts_per_tok)
            expert_mask = (selected_experts == expert_idx)
            
            if not expert_mask.any():
                continue
            
            # Get positions where this expert is selected
            # token_indices: indices of tokens that use this expert
            # slot_indices: which slot (0 to top_k-1) selected this expert
            token_indices, slot_indices = torch.where(expert_mask)
            
            if len(token_indices) == 0:
                continue
            
            # Get the tokens for this expert
            expert_input = x_flat[token_indices]  # (num_selected, hidden_size)
            
            # Get corresponding routing weights
            expert_weights = routing_weights[token_indices, slot_indices]  # (num_selected,)
            
            # Process through expert
            expert_output = expert(expert_input)  # (num_selected, hidden_size)
            
            # Weighted contribution
            expert_output = expert_output * expert_weights.unsqueeze(-1)
            
            # Accumulate to output
            output.index_add_(0, token_indices, expert_output)
        
        # Reshape back
        output = output.view(batch_size, seq_len, hidden_size)
        
        return output


class SharedExpertMoE(nn.Module):
    """
    Mixture of Experts with a shared expert that processes all tokens.
    
    This variant includes one "shared" expert that every token passes through,
    combined with sparse routing to specialized experts.
    """
    
    def __init__(
        self,
        hidden_size: int,
        config: MoEConfig,
        dropout: float = 0.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.config = config
        
        # Shared expert (processes all tokens)
        self.shared_expert = Expert(hidden_size, config.expert_dim, dropout)
        
        # Routed experts
        self.moe = MoELayer(hidden_size, config, dropout)
        
        # Combination weight
        self.shared_weight = nn.Parameter(torch.tensor(0.5))
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass combining shared and routed experts.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            
        Returns:
            output: Output tensor of shape (batch, seq_len, hidden_size)
            aux_loss: Auxiliary loss from MoE routing
        """
        # Shared expert output
        shared_output = self.shared_expert(x)
        
        # Routed expert output
        routed_output, aux_loss = self.moe(x)
        
        # Combine outputs
        weight = torch.sigmoid(self.shared_weight)
        output = weight * shared_output + (1 - weight) * routed_output
        
        return output, aux_loss
