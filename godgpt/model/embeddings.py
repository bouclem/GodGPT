"""
Embedding layers for GodGPT.

Implements token embeddings and positional encodings for the model.
Since Mamba has implicit positional awareness through its recurrent nature,
we provide optional positional embeddings for flexibility.
"""

import math
from typing import Optional

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Token embedding layer with optional scaling.
    
    Converts token IDs to dense vector representations.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        padding_idx: Optional[int] = None,
        scale_by_sqrt: bool = True
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.scale_by_sqrt = scale_by_sqrt
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=hidden_size,
            padding_idx=padding_idx
        )
        
        # Scaling factor for embeddings
        self.scale = math.sqrt(hidden_size) if scale_by_sqrt else 1.0
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Convert token IDs to embeddings.
        
        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            
        Returns:
            Token embeddings of shape (batch, seq_len, hidden_size)
        """
        embeddings = self.embedding(input_ids)
        return embeddings * self.scale


class SinusoidalPositionalEncoding(nn.Module):
    """
    Sinusoidal positional encoding as in "Attention Is All You Need".
    
    Uses fixed sine and cosine functions of different frequencies
    to encode position information.
    """
    
    def __init__(
        self,
        hidden_size: int,
        max_seq_length: int = 8192,
        dropout: float = 0.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_seq_length = max_seq_length
        self.dropout = nn.Dropout(dropout)
        
        # Create positional encodings
        pe = torch.zeros(max_seq_length, hidden_size)
        position = torch.arange(0, max_seq_length, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(
            torch.arange(0, hidden_size, 2).float() * 
            (-math.log(10000.0) / hidden_size)
        )
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Register as buffer (not a parameter, but saved with model)
        self.register_buffer("pe", pe.unsqueeze(0))
    
    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0
    ) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            position_offset: Starting position (for incremental decoding)
            
        Returns:
            Input with positional encoding added
        """
        seq_len = x.size(1)
        pe = self.pe[:, position_offset:position_offset + seq_len, :]
        x = x + pe
        return self.dropout(x)


class LearnedPositionalEmbedding(nn.Module):
    """
    Learned positional embeddings.
    
    Uses a learnable embedding table for each position.
    """
    
    def __init__(
        self,
        hidden_size: int,
        max_seq_length: int = 8192,
        dropout: float = 0.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_seq_length = max_seq_length
        self.dropout = nn.Dropout(dropout)
        
        self.embedding = nn.Embedding(max_seq_length, hidden_size)
    
    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0
    ) -> torch.Tensor:
        """
        Add learned positional embeddings to input.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            position_offset: Starting position (for incremental decoding)
            
        Returns:
            Input with positional embedding added
        """
        batch_size, seq_len, _ = x.shape
        
        positions = torch.arange(
            position_offset, 
            position_offset + seq_len,
            device=x.device
        ).unsqueeze(0).expand(batch_size, -1)
        
        pos_embeddings = self.embedding(positions)
        x = x + pos_embeddings
        return self.dropout(x)


class RoPEPositionalEncoding(nn.Module):
    """
    Rotary Position Embedding (RoPE).
    
    Implements position encoding through rotation of embedding dimensions,
    as described in "RoFormer: Enhanced Transformer with Rotary Position Embedding".
    
    Note: RoPE is typically applied to attention queries and keys. Since Mamba
    doesn't use attention, this is provided for potential hybrid architectures
    or for educational purposes.
    """
    
    def __init__(
        self,
        hidden_size: int,
        max_seq_length: int = 8192,
        base: float = 10000.0
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.max_seq_length = max_seq_length
        self.base = base
        
        # Compute inverse frequencies
        inv_freq = 1.0 / (
            base ** (torch.arange(0, hidden_size, 2).float() / hidden_size)
        )
        self.register_buffer("inv_freq", inv_freq)
        
        # Build cos/sin cache
        self._build_cache(max_seq_length)
    
    def _build_cache(self, seq_len: int):
        """Build rotation matrix cache."""
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        
        # Cache cos and sin
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().unsqueeze(0))
        self.register_buffer("sin_cached", emb.sin().unsqueeze(0))
    
    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate half the hidden dims."""
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)
    
    def forward(
        self,
        x: torch.Tensor,
        position_offset: int = 0
    ) -> torch.Tensor:
        """
        Apply rotary positional encoding.
        
        Args:
            x: Input tensor of shape (batch, seq_len, hidden_size)
            position_offset: Starting position
            
        Returns:
            Rotated input tensor
        """
        seq_len = x.size(1)
        
        if seq_len + position_offset > self.max_seq_length:
            self._build_cache(seq_len + position_offset)
        
        cos = self.cos_cached[:, position_offset:position_offset + seq_len, :]
        sin = self.sin_cached[:, position_offset:position_offset + seq_len, :]
        
        return (x * cos) + (self._rotate_half(x) * sin)


class GodGPTEmbedding(nn.Module):
    """
    Complete embedding layer for GodGPT.
    
    Combines token embeddings with optional positional encoding.
    For Mamba-based models, positional encoding is optional since
    Mamba has inherent positional awareness through its recurrent structure.
    """
    
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        max_seq_length: int = 8192,
        dropout: float = 0.1,
        use_positional_encoding: bool = True,
        positional_encoding_type: str = "sinusoidal",  # "sinusoidal", "learned", "rope", "none"
        padding_idx: Optional[int] = None
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.use_positional_encoding = use_positional_encoding
        self.positional_encoding_type = positional_encoding_type
        
        # Token embedding
        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            padding_idx=padding_idx,
            scale_by_sqrt=True
        )
        
        # Positional encoding
        self.positional_encoding = None
        if use_positional_encoding and positional_encoding_type != "none":
            if positional_encoding_type == "sinusoidal":
                self.positional_encoding = SinusoidalPositionalEncoding(
                    hidden_size=hidden_size,
                    max_seq_length=max_seq_length,
                    dropout=dropout
                )
            elif positional_encoding_type == "learned":
                self.positional_encoding = LearnedPositionalEmbedding(
                    hidden_size=hidden_size,
                    max_seq_length=max_seq_length,
                    dropout=dropout
                )
            elif positional_encoding_type == "rope":
                self.positional_encoding = RoPEPositionalEncoding(
                    hidden_size=hidden_size,
                    max_seq_length=max_seq_length
                )
        
        # Dropout (applied if no positional encoding or using RoPE)
        self.dropout = nn.Dropout(dropout)
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        position_offset: int = 0
    ) -> torch.Tensor:
        """
        Convert token IDs to embedded representation.
        
        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            position_offset: Starting position for positional encoding
            
        Returns:
            Embedded representation of shape (batch, seq_len, hidden_size)
        """
        # Token embeddings
        x = self.token_embedding(input_ids)
        
        # Add positional encoding
        if self.positional_encoding is not None:
            x = self.positional_encoding(x, position_offset)
        else:
            x = self.dropout(x)
        
        # Layer normalization
        x = self.layer_norm(x)
        
        return x
