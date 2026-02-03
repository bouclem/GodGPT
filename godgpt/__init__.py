"""
GodGPT - A GPT implementation with Mamba (State Space Model) and Mixture of Experts (MoE) architecture.
"""

from godgpt.model.godgpt import GodGPT
from godgpt.utils.config import GodGPTConfig, MambaConfig, MoEConfig
from godgpt.tokenizer.bpe import BPETokenizer

__version__ = "0.1.0"
__all__ = ["GodGPT", "GodGPTConfig", "MambaConfig", "MoEConfig", "BPETokenizer"]
