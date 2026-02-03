"""
Inference utilities for GodGPT.

Provides easy-to-use functions for text generation and model loading.
"""

from typing import Optional, List, Union

import torch

from godgpt.model.godgpt import GodGPT
from godgpt.utils.config import GodGPTConfig


class GodGPTInference:
    """
    Inference wrapper for GodGPT models.
    
    Provides a simple interface for text generation.
    
    Example:
        >>> inference = GodGPTInference.from_pretrained("checkpoint.pt", tokenizer)
        >>> text = inference.generate("Once upon a time", max_new_tokens=100)
    """
    
    def __init__(
        self,
        model: GodGPT,
        tokenizer: any,
        device: str = "cuda"
    ):
        """
        Initialize inference wrapper.
        
        Args:
            model: Trained GodGPT model
            tokenizer: Tokenizer for encoding/decoding
            device: Device to run inference on
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer
    
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        tokenizer: any,
        device: str = "cuda"
    ) -> "GodGPTInference":
        """
        Load model from checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            tokenizer: Tokenizer instance
            device: Device to load model on
            
        Returns:
            GodGPTInference instance
        """
        model = GodGPT.from_pretrained(checkpoint_path)
        return cls(model, tokenizer, device)
    
    @torch.no_grad()
    def generate(
        self,
        prompt: Union[str, List[str]],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = 50,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.1,
        do_sample: bool = True
    ) -> Union[str, List[str]]:
        """
        Generate text from prompt(s).
        
        Args:
            prompt: Input text or list of texts
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            top_p: Nucleus sampling parameter
            repetition_penalty: Penalty for repeating tokens
            do_sample: Whether to sample (False = greedy)
            
        Returns:
            Generated text or list of texts
        """
        # Handle single string input
        single_input = isinstance(prompt, str)
        if single_input:
            prompt = [prompt]
        
        # Encode prompts
        encoded = self.tokenizer.batch_encode(
            prompt,
            add_special_tokens=True,
            padding=True
        )
        
        input_ids = torch.tensor(encoded["input_ids"], dtype=torch.long).to(self.device)
        
        # Generate
        output_ids = self.model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=self.tokenizer.eos_token_id,
            do_sample=do_sample
        )
        
        # Decode
        generated_texts = self.tokenizer.batch_decode(
            output_ids.tolist(),
            skip_special_tokens=True
        )
        
        if single_input:
            return generated_texts[0]
        
        return generated_texts
    
    @torch.no_grad()
    def get_logits(
        self,
        text: str
    ) -> torch.Tensor:
        """
        Get model logits for input text.
        
        Args:
            text: Input text
            
        Returns:
            Logits tensor of shape (seq_len, vocab_size)
        """
        input_ids = torch.tensor(
            [self.tokenizer.encode(text, add_special_tokens=True)],
            dtype=torch.long
        ).to(self.device)
        
        output = self.model(input_ids)
        return output["logits"][0]
    
    @torch.no_grad()
    def get_perplexity(self, text: str) -> float:
        """
        Calculate perplexity of text.
        
        Args:
            text: Input text
            
        Returns:
            Perplexity score
        """
        import math
        
        input_ids = torch.tensor(
            [self.tokenizer.encode(text, add_special_tokens=True)],
            dtype=torch.long
        ).to(self.device)
        
        output = self.model(input_ids, labels=input_ids)
        loss = output["loss"].item()
        
        return math.exp(loss)


def generate_text(
    model: GodGPT,
    tokenizer: any,
    prompt: str,
    max_new_tokens: int = 100,
    device: str = "cuda",
    **kwargs
) -> str:
    """
    Simple function to generate text.
    
    Args:
        model: GodGPT model
        tokenizer: Tokenizer instance
        prompt: Input prompt text
        max_new_tokens: Maximum tokens to generate
        device: Device to run on
        **kwargs: Additional generation parameters
        
    Returns:
        Generated text
    """
    inference = GodGPTInference(model, tokenizer, device)
    return inference.generate(prompt, max_new_tokens=max_new_tokens, **kwargs)
