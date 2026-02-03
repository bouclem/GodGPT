"""
GodGPT - Main model implementation.

A GPT-style language model combining:
- Mamba (Selective State Space Model) for linear-complexity sequence modeling
- Mixture of Experts (MoE) for efficient scaling of model capacity

This architecture provides:
- Linear O(n) complexity instead of quadratic O(n²) attention
- Sparse computation through expert routing
- Better scalability for long sequences
"""

from typing import Optional, Tuple, List, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from godgpt.model.embeddings import GodGPTEmbedding
from godgpt.model.blocks import GodGPTBlockStack, OutputProjection
from godgpt.utils.config import GodGPTConfig


class GodGPTPreTrainedModel(nn.Module):
    """
    Base class for GodGPT models with weight initialization.
    """
    
    def __init__(self, config: GodGPTConfig):
        super().__init__()
        self.config = config
    
    def _init_weights(self, module: nn.Module):
        """Initialize weights following best practices."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    @classmethod
    def from_pretrained(cls, path: str, **kwargs) -> "GodGPTPreTrainedModel":
        """Load model from pretrained checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        
        # Load config
        if "config" in checkpoint:
            config = GodGPTConfig.from_dict(checkpoint["config"])
        else:
            raise ValueError("Checkpoint must contain 'config' key")
        
        # Override config with kwargs
        for key, value in kwargs.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        # Create model
        model = cls(config)
        
        # Load weights
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        
        return model
    
    def save_pretrained(self, path: str):
        """Save model checkpoint."""
        checkpoint = {
            "config": self.config.to_dict(),
            "model_state_dict": self.state_dict()
        }
        torch.save(checkpoint, path)


class GodGPT(GodGPTPreTrainedModel):
    """
    GodGPT Language Model.
    
    A GPT-style model using Mamba for sequence modeling and MoE for
    efficient feed-forward processing.
    
    Architecture:
    1. Token + Positional Embedding
    2. Stack of Mamba-MoE blocks
    3. Output projection to vocabulary
    
    Example:
        >>> config = GodGPTConfig(vocab_size=32000, hidden_size=768, num_layers=12)
        >>> model = GodGPT(config)
        >>> input_ids = torch.randint(0, 32000, (2, 128))
        >>> output = model(input_ids)
        >>> logits = output["logits"]  # (2, 128, 32000)
    """
    
    def __init__(self, config: GodGPTConfig):
        super().__init__(config)
        
        # Embedding layer
        self.embedding = GodGPTEmbedding(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_size,
            max_seq_length=config.max_seq_length,
            dropout=config.embed_dropout,
            use_positional_encoding=True,
            positional_encoding_type="sinusoidal"  # Mamba has implicit position, but we add explicit
        )
        
        # Mamba-MoE block stack
        self.blocks = GodGPTBlockStack(config)
        
        # Output projection
        self.output_proj = OutputProjection(
            hidden_size=config.hidden_size,
            vocab_size=config.vocab_size,
            tie_weights=config.tie_word_embeddings
        )
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Tie embedding weights if configured
        if config.tie_word_embeddings:
            self._tie_weights()
    
    def _tie_weights(self):
        """Tie input and output embedding weights."""
        # Output projection will use embedding weights directly
        pass
    
    def get_input_embeddings(self) -> nn.Module:
        """Get input embedding layer."""
        return self.embedding.token_embedding.embedding
    
    def set_input_embeddings(self, embeddings: nn.Module):
        """Set input embedding layer."""
        self.embedding.token_embedding.embedding = embeddings
    
    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        cache: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        position_offset: int = 0,
        return_dict: bool = True
    ) -> Dict[str, Any]:
        """
        Forward pass of GodGPT.
        
        Args:
            input_ids: Token IDs of shape (batch, seq_len)
            labels: Target token IDs for loss computation (batch, seq_len)
            cache: List of Mamba state caches for incremental decoding
            use_cache: Whether to return updated cache
            position_offset: Starting position for positional encoding
            return_dict: Whether to return dict (always True for this model)
            
        Returns:
            Dictionary containing:
                - logits: Vocabulary logits (batch, seq_len, vocab_size)
                - loss: Language modeling loss (if labels provided)
                - aux_loss: MoE auxiliary loss
                - cache: Updated state cache (if use_cache=True)
        """
        # Input validation
        batch_size, seq_len = input_ids.shape
        
        if seq_len > self.config.max_seq_length:
            raise ValueError(
                f"Input sequence length ({seq_len}) exceeds maximum "
                f"({self.config.max_seq_length})"
            )
        
        # Embedding
        hidden_states = self.embedding(input_ids, position_offset)
        
        # Process through blocks
        hidden_states, aux_loss, new_cache = self.blocks(
            hidden_states, cache, use_cache
        )
        
        # Output projection
        embedding_weight = None
        if self.config.tie_word_embeddings:
            embedding_weight = self.embedding.token_embedding.embedding.weight
        
        logits = self.output_proj(hidden_states, embedding_weight)
        
        # Compute loss if labels provided
        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            # Flatten for cross-entropy
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100  # Standard ignore index for padding
            )
            
            # Add auxiliary loss
            loss = loss + aux_loss
        
        # Build output
        output = {
            "logits": logits,
            "aux_loss": aux_loss,
        }
        
        if loss is not None:
            output["loss"] = loss
        
        if use_cache:
            output["cache"] = new_cache
        
        return output
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        do_sample: bool = True
    ) -> torch.Tensor:
        """
        Generate text autoregressively.
        
        Args:
            input_ids: Initial token IDs (batch, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (higher = more random)
            top_k: Keep only top-k tokens for sampling
            top_p: Nucleus sampling probability threshold
            repetition_penalty: Penalty for repeating tokens
            eos_token_id: End of sequence token ID
            pad_token_id: Padding token ID
            do_sample: Whether to sample (False = greedy decoding)
            
        Returns:
            Generated token IDs (batch, seq_len + max_new_tokens)
        """
        self.eval()
        
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Initialize cache
        cache = None
        
        # Process initial sequence
        output = self.forward(input_ids, use_cache=True, position_offset=0)
        cache = output["cache"]
        next_token_logits = output["logits"][:, -1, :]
        
        # Track generated tokens
        generated = input_ids
        
        for _ in range(max_new_tokens):
            # Apply temperature
            next_token_logits = next_token_logits / temperature
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(generated[i].tolist()):
                        next_token_logits[i, token_id] /= repetition_penalty
            
            # Apply top-k filtering
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float("-inf")
            
            # Apply top-p (nucleus) filtering
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(
                    dim=-1, index=sorted_indices, src=sorted_indices_to_remove
                )
                next_token_logits[indices_to_remove] = float("-inf")
            
            # Sample or greedy decode
            if do_sample:
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            
            # Append to generated
            generated = torch.cat([generated, next_token], dim=-1)
            
            # Check for EOS
            if eos_token_id is not None:
                if (next_token == eos_token_id).all():
                    break
            
            # Get next token logits
            position_offset = generated.shape[1] - 1
            output = self.forward(
                next_token, 
                use_cache=True, 
                cache=cache,
                position_offset=position_offset
            )
            cache = output["cache"]
            next_token_logits = output["logits"][:, -1, :]
        
        return generated


class GodGPTForCausalLM(GodGPT):
    """
    GodGPT for Causal Language Modeling.
    
    Alias for GodGPT with a more explicit name indicating its purpose.
    """
    pass
