"""
Mamba (Selective State Space Model) implementation.

Based on the Mamba paper: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
https://arxiv.org/abs/2312.00752

The Mamba architecture provides linear complexity O(n) for sequence modeling, as opposed to
quadratic complexity O(n²) of standard attention mechanisms.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat

from godgpt.utils.config import MambaConfig


class SelectiveScan(nn.Module):
    """
    Selective Scan (S6) mechanism - the core of Mamba architecture.
    
    This implements the selective state space model that allows input-dependent
    state transitions, providing both efficiency and expressiveness.
    """
    
    def __init__(self, d_model: int, d_state: int, dt_rank: int, bias: bool = False):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank = dt_rank
        
        # SSM parameters - A, B, C, D
        # A is diagonal for efficiency
        self.A_log = nn.Parameter(torch.randn(d_model, d_state))
        self.D = nn.Parameter(torch.ones(d_model))
        
        # Input-dependent B, C projections
        self.x_proj = nn.Linear(d_model, dt_rank + 2 * d_state, bias=bias)
        
        # Delta (dt) projection
        self.dt_proj = nn.Linear(dt_rank, d_model, bias=True)
    
    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass of selective scan.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            cache: Optional SSM state cache of shape (batch, d_model, d_state)
            
        Returns:
            output: Output tensor of shape (batch, seq_len, d_model)
            new_cache: Updated state cache
        """
        batch, seq_len, d_model = x.shape
        
        # Project input to get dt, B, C
        x_proj = self.x_proj(x)  # (batch, seq_len, dt_rank + 2*d_state)
        
        dt, B, C = torch.split(
            x_proj,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1
        )
        
        # Compute delta from dt projection
        dt = F.softplus(self.dt_proj(dt))  # (batch, seq_len, d_model)
        
        # Get A (negative exponential for stability)
        A = -torch.exp(self.A_log.float())  # (d_model, d_state)
        
        # Perform selective scan
        output, ssm_state = self._selective_scan(x, dt, A, B, C, cache)
        
        # Apply D (skip connection)
        output = output + x * self.D.unsqueeze(0).unsqueeze(0)
        
        return output, ssm_state
    
    def _selective_scan(
        self,
        u: torch.Tensor,
        delta: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
        ssm_state: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform the selective scan operation.
        
        This is the core recurrence of the SSM:
        h_t = A * h_{t-1} + B * u_t
        y_t = C * h_t
        
        Where A, B, C are input-dependent (selective).
        """
        batch, seq_len, d_model = u.shape
        d_state = A.shape[1]
        
        # Discretize A and B
        # deltaA = exp(delta * A), deltaB = delta * B
        deltaA = torch.exp(delta.unsqueeze(-1) * A)  # (batch, seq_len, d_model, d_state)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)  # (batch, seq_len, d_model, d_state)
        
        # Initialize state
        if ssm_state is None:
            ssm_state = torch.zeros(batch, d_model, d_state, device=u.device, dtype=u.dtype)
        
        # Run the recurrence
        outputs = []
        for t in range(seq_len):
            # State update: h_t = A * h_{t-1} + B * u_t
            ssm_state = deltaA[:, t] * ssm_state + deltaB[:, t] * u[:, t, :, None]
            # Output: y_t = C * h_t
            y = torch.einsum("bdn,bn->bd", ssm_state, C[:, t])
            outputs.append(y)
        
        output = torch.stack(outputs, dim=1)  # (batch, seq_len, d_model)
        
        return output, ssm_state


class MambaBlock(nn.Module):
    """
    A single Mamba block combining:
    1. Input projection and expansion
    2. Depthwise convolution for local context
    3. Selective state space model (S6)
    4. Gated activation (SiLU/Swish)
    5. Output projection
    """
    
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        
        d_model = config.d_model
        d_inner = config.expand * d_model
        
        # Input projection (expanded dimension)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=config.bias)
        
        # Depthwise convolution for local context
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=config.d_conv,
            padding=config.d_conv - 1,
            groups=d_inner,
            bias=config.conv_bias
        )
        
        # SSM dt_rank
        dt_rank = config.dt_rank if isinstance(config.dt_rank, int) else max(1, d_model // 16)
        
        # Selective scan (S6)
        self.selective_scan = SelectiveScan(
            d_model=d_inner,
            d_state=config.d_state,
            dt_rank=dt_rank,
            bias=config.bias
        )
        
        # Output projection
        self.out_proj = nn.Linear(d_inner, d_model, bias=config.bias)
        
        # Layer norm
        self.norm = nn.LayerNorm(d_model)
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights following Mamba paper recommendations."""
        # Initialize A_log to approximate a discretized HiPPO matrix
        A_log = self.selective_scan.A_log.data
        A = torch.arange(1, self.config.d_state + 1, dtype=torch.float32)
        A = repeat(A, "n -> d n", d=self.config.expand * self.config.d_model)
        A_log.copy_(torch.log(A))
        
        # Initialize dt projection bias
        dt = torch.exp(
            torch.rand(self.config.expand * self.config.d_model) 
            * (math.log(self.config.dt_max) - math.log(self.config.dt_min))
            + math.log(self.config.dt_min)
        ).clamp(min=self.config.dt_init_floor)
        
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.selective_scan.dt_proj.bias.copy_(inv_dt)
        
        # Initialize D to ones (skip connection)
        nn.init.ones_(self.selective_scan.D)
    
    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        Forward pass of Mamba block.
        
        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            cache: Optional tuple of (conv_cache, ssm_cache) for incremental decoding
            
        Returns:
            output: Output tensor of shape (batch, seq_len, d_model)
            new_cache: Updated cache tuple
        """
        residual = x
        x = self.norm(x)
        
        batch, seq_len, d_model = x.shape
        
        # Unpack cache
        conv_cache = None
        ssm_cache = None
        if cache is not None:
            conv_cache, ssm_cache = cache
        
        # Input projection with gating
        xz = self.in_proj(x)  # (batch, seq_len, 2 * d_inner)
        x_proj, z = xz.chunk(2, dim=-1)  # Each: (batch, seq_len, d_inner)
        
        # Convolution for local context
        x_conv = rearrange(x_proj, "b l d -> b d l")
        
        if conv_cache is not None:
            # Incremental mode: prepend cached values
            x_conv = torch.cat([conv_cache, x_conv], dim=-1)
        
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]  # Truncate to seq_len
        x_conv = rearrange(x_conv, "b d l -> b l d")
        
        # Store new conv cache (last d_conv-1 values)
        new_conv_cache = rearrange(x_proj, "b l d -> b d l")[:, :, -(self.config.d_conv - 1):]
        
        # Apply SiLU activation
        x_conv = F.silu(x_conv)
        
        # Selective scan (SSM)
        x_ssm, new_ssm_cache = self.selective_scan(x_conv, ssm_cache)
        
        # Gated output
        z = F.silu(z)
        output = x_ssm * z
        
        # Output projection
        output = self.out_proj(output)
        
        # Residual connection
        output = output + residual
        
        new_cache = (new_conv_cache, new_ssm_cache)
        
        return output, new_cache


class MambaLayer(nn.Module):
    """
    Full Mamba layer with optional dropout and layer normalization.
    Provides a cleaner interface for stacking multiple Mamba blocks.
    """
    
    def __init__(self, config: MambaConfig, dropout: float = 0.0):
        super().__init__()
        self.mamba_block = MambaBlock(config)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
    
    def forward(
        self,
        x: torch.Tensor,
        cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with optional dropout."""
        output, new_cache = self.mamba_block(x, cache)
        output = self.dropout(output)
        return output, new_cache
