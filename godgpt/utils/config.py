"""
Configuration classes for GodGPT model components.
"""

from dataclasses import dataclass, field
from typing import Optional
import json
import yaml


@dataclass
class MambaConfig:
    """Configuration for Mamba (State Space Model) layers."""
    d_model: int = 768              # Model dimension
    d_state: int = 16               # SSM state expansion factor
    d_conv: int = 4                 # Local convolution width
    expand: int = 2                 # Block expansion factor
    dt_rank: str = "auto"           # Rank of dt projection ("auto" or int)
    dt_min: float = 0.001           # Minimum delta
    dt_max: float = 0.1             # Maximum delta
    dt_init: str = "random"         # Delta initialization: "random" or "constant"
    dt_scale: float = 1.0           # Delta scaling factor
    dt_init_floor: float = 1e-4     # Minimum delta value
    conv_bias: bool = True          # Use bias in conv layer
    bias: bool = False              # Use bias in linear layers


@dataclass
class MoEConfig:
    """Configuration for Mixture of Experts layers."""
    num_experts: int = 8            # Total number of experts
    num_experts_per_tok: int = 2    # Number of experts to route each token to (top-k)
    expert_dim: int = 3072          # Hidden dimension of expert FFN
    router_aux_loss_coef: float = 0.01  # Coefficient for load balancing loss
    router_z_loss_coef: float = 0.001   # Coefficient for router z-loss
    use_expert_residual: bool = True    # Add residual connection around experts


@dataclass
class GodGPTConfig:
    """Main configuration for GodGPT model."""
    # Model architecture
    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 12
    max_seq_length: int = 2048
    
    # Mamba configuration
    mamba: MambaConfig = field(default_factory=MambaConfig)
    
    # MoE configuration
    moe: MoEConfig = field(default_factory=MoEConfig)
    use_moe: bool = True            # Whether to use MoE or standard FFN
    moe_frequency: int = 1          # Apply MoE every N layers (1 = all layers)
    
    # Regularization
    dropout: float = 0.1
    embed_dropout: float = 0.1
    
    # Training
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02
    
    # Hardware optimization
    use_cache: bool = True
    dtype: str = "float32"          # "float32", "float16", "bfloat16"
    
    def __post_init__(self):
        """Ensure nested configs are proper dataclass instances."""
        if isinstance(self.mamba, dict):
            self.mamba = MambaConfig(**self.mamba)
        if isinstance(self.moe, dict):
            self.moe = MoEConfig(**self.moe)
        
        # Sync d_model with hidden_size
        self.mamba.d_model = self.hidden_size
        
        # Auto-compute dt_rank if set to "auto"
        if self.mamba.dt_rank == "auto":
            self.mamba.dt_rank = max(1, self.hidden_size // 16)
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "max_seq_length": self.max_seq_length,
            "mamba": {
                "d_model": self.mamba.d_model,
                "d_state": self.mamba.d_state,
                "d_conv": self.mamba.d_conv,
                "expand": self.mamba.expand,
                "dt_rank": self.mamba.dt_rank,
                "dt_min": self.mamba.dt_min,
                "dt_max": self.mamba.dt_max,
                "dt_init": self.mamba.dt_init,
                "dt_scale": self.mamba.dt_scale,
                "dt_init_floor": self.mamba.dt_init_floor,
                "conv_bias": self.mamba.conv_bias,
                "bias": self.mamba.bias,
            },
            "moe": {
                "num_experts": self.moe.num_experts,
                "num_experts_per_tok": self.moe.num_experts_per_tok,
                "expert_dim": self.moe.expert_dim,
                "router_aux_loss_coef": self.moe.router_aux_loss_coef,
                "router_z_loss_coef": self.moe.router_z_loss_coef,
                "use_expert_residual": self.moe.use_expert_residual,
            },
            "use_moe": self.use_moe,
            "moe_frequency": self.moe_frequency,
            "dropout": self.dropout,
            "embed_dropout": self.embed_dropout,
            "tie_word_embeddings": self.tie_word_embeddings,
            "initializer_range": self.initializer_range,
            "use_cache": self.use_cache,
            "dtype": self.dtype,
        }
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "GodGPTConfig":
        """Create config from dictionary."""
        mamba_dict = config_dict.pop("mamba", {})
        moe_dict = config_dict.pop("moe", {})
        
        return cls(
            mamba=MambaConfig(**mamba_dict),
            moe=MoEConfig(**moe_dict),
            **config_dict
        )
    
    def save(self, path: str) -> None:
        """Save config to file (JSON or YAML)."""
        config_dict = self.to_dict()
        
        if path.endswith(".yaml") or path.endswith(".yml"):
            with open(path, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            with open(path, "w") as f:
                json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "GodGPTConfig":
        """Load config from file (JSON or YAML)."""
        with open(path, "r") as f:
            if path.endswith(".yaml") or path.endswith(".yml"):
                config_dict = yaml.safe_load(f)
            else:
                config_dict = json.load(f)
        
        return cls.from_dict(config_dict)


@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    
    # Learning rate schedule
    lr_scheduler: str = "cosine"    # "cosine", "linear", "constant"
    warmup_steps: int = 1000
    min_lr: float = 1e-5
    
    # Batch settings
    batch_size: int = 32
    gradient_accumulation_steps: int = 1
    
    # Training duration
    max_steps: int = 100000
    eval_interval: int = 500
    log_interval: int = 10
    save_interval: int = 1000
    
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    resume_from: Optional[str] = None
    
    # Data
    train_data_path: str = "data/train.txt"
    val_data_path: Optional[str] = "data/val.txt"
    
    # Hardware
    device: str = "cuda"
    mixed_precision: bool = True
    compile_model: bool = False     # Use torch.compile (PyTorch 2.0+)
    
    # Reproducibility
    seed: int = 42
    
    def to_dict(self) -> dict:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items()}
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "TrainingConfig":
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, path: str) -> None:
        """Save config to file."""
        config_dict = self.to_dict()
        
        if path.endswith(".yaml") or path.endswith(".yml"):
            with open(path, "w") as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        else:
            with open(path, "w") as f:
                json.dump(config_dict, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "TrainingConfig":
        """Load config from file."""
        with open(path, "r") as f:
            if path.endswith(".yaml") or path.endswith(".yml"):
                config_dict = yaml.safe_load(f)
            else:
                config_dict = json.load(f)
        
        return cls.from_dict(config_dict)
