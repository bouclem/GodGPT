# GodGPT

A GPT-style language model implemented from scratch, combining **Mamba** (Selective State Space Model) for efficient sequence modeling and **Mixture of Experts (MoE)** for scalable model capacity.

## 🌟 Key Features

- **Mamba Architecture**: Linear O(n) complexity sequence modeling instead of quadratic O(n²) attention
- **Mixture of Experts**: Sparse computation with configurable number of experts and top-k routing
- **Efficient Training**: Gradient accumulation, mixed precision, and gradient checkpointing support
- **From Scratch**: Complete implementation with no external model dependencies
- **Flexible Configuration**: YAML-based configuration for easy experimentation

## 📐 Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                        GodGPT Model                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Token + Positional Embedding            │   │
│   └─────────────────────────────────────────────────────┘   │
│                            ↓                                 │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Mamba-MoE Block (×N layers)             │   │
│   │  ┌─────────────────────────────────────────────┐    │   │
│   │  │     Mamba Layer (Selective State Space)     │    │   │
│   │  │  • Selective scan for O(n) complexity       │    │   │
│   │  │  • Depthwise convolution for local context  │    │   │
│   │  │  • Gated activation (SiLU)                  │    │   │
│   │  └─────────────────────────────────────────────┘    │   │
│   │                        ↓                             │   │
│   │  ┌─────────────────────────────────────────────┐    │   │
│   │  │           MoE Layer (Sparse FFN)            │    │   │
│   │  │  • Router selects top-k experts per token   │    │   │
│   │  │  • Multiple expert FFN networks             │    │   │
│   │  │  • Load balancing auxiliary loss            │    │   │
│   │  └─────────────────────────────────────────────┘    │   │
│   └─────────────────────────────────────────────────────┘   │
│                            ↓                                 │
│   ┌─────────────────────────────────────────────────────┐   │
│   │              Output Projection (LM Head)             │   │
│   └─────────────────────────────────────────────────────┘   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### Mamba (State Space Model)

The Mamba layer replaces traditional attention with a selective state space model:

- **Linear Complexity**: O(n) instead of O(n²) for sequence length n
- **Selective Mechanism**: Input-dependent state transitions for expressiveness
- **Efficient for Long Sequences**: Better scalability than attention

### Mixture of Experts (MoE)

The MoE layer enables sparse computation:

- **Expert Networks**: Multiple feed-forward networks (experts)
- **Router/Gating**: Learned routing to select top-k experts per token
- **Load Balancing**: Auxiliary loss ensures even expert utilization
- **Efficient Scaling**: Increase capacity without proportional compute increase

## 📁 Project Structure

```
GodGPT/
├── godgpt/
│   ├── __init__.py
│   ├── model/
│   │   ├── mamba.py         # Mamba (State Space Model) implementation
│   │   ├── moe.py           # Mixture of Experts implementation
│   │   ├── embeddings.py    # Token and positional embeddings
│   │   ├── blocks.py        # Mamba-MoE blocks
│   │   └── godgpt.py        # Main model class
│   ├── training/
│   │   ├── trainer.py       # Training loop with gradient accumulation
│   │   ├── dataloader.py    # Data loading utilities
│   │   └── checkpointing.py # Checkpoint management
│   ├── tokenizer/
│   │   └── bpe.py           # BPE tokenizer implementation
│   ├── utils/
│   │   ├── config.py        # Configuration classes
│   │   └── logger.py        # Logging utilities
│   └── inference.py         # Inference utilities
├── configs/
│   ├── default.yaml         # Default model configuration
│   └── small.yaml           # Small model for testing
├── scripts/
│   ├── train.py             # Training script
│   └── inference.py         # Inference/generation script
├── examples/
│   ├── quick_start.py       # Quick start example
│   └── component_analysis.py # Component demonstrations
├── requirements.txt
└── README.md
```

## 🚀 Installation

```bash
# Clone the repository
git clone <repository-url>
cd GodGPT

# Install dependencies
pip install -r requirements.txt
```

## 📖 Quick Start

### Basic Usage

```python
from godgpt import GodGPT, GodGPTConfig, BPETokenizer

# Create configuration
config = GodGPTConfig(
    vocab_size=32000,
    hidden_size=768,
    num_layers=12,
    max_seq_length=2048,
    use_moe=True
)

# Create model
model = GodGPT(config)

# Create and train tokenizer
tokenizer = BPETokenizer(vocab_size=32000)
tokenizer.train(["Your training texts here..."])

# Forward pass
import torch
input_ids = torch.randint(0, config.vocab_size, (1, 128))
output = model(input_ids)
logits = output["logits"]  # Shape: (1, 128, vocab_size)

# Generate text
generated = model.generate(
    input_ids,
    max_new_tokens=100,
    temperature=0.8,
    top_p=0.9
)
```

### Run Quick Start Example

```bash
python examples/quick_start.py
```

## 🏋️ Training

### Prepare Data

Create a text file with your training data (one text per line or continuous text):

```bash
# Example: Create sample training data
echo "Your training text goes here..." > data/train.txt
echo "Validation text..." > data/val.txt
```

### Start Training

```bash
python scripts/train.py \
    --config configs/small.yaml \
    --train-data data/train.txt \
    --val-data data/val.txt \
    --batch-size 8 \
    --max-steps 10000 \
    --checkpoint-dir checkpoints
```

### Training Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Model configuration file | `configs/default.yaml` |
| `--train-data` | Training data path | Required |
| `--val-data` | Validation data path | None |
| `--batch-size` | Batch size | 32 |
| `--learning-rate` | Learning rate | 3e-4 |
| `--max-steps` | Maximum training steps | 100000 |
| `--gradient-accumulation-steps` | Gradient accumulation | 1 |
| `--mixed-precision` | Use FP16 training | False |
| `--checkpoint-dir` | Checkpoint directory | `checkpoints` |
| `--resume-from` | Resume from checkpoint | None |

## 🔮 Inference

### Command Line

```bash
# Single prompt
python scripts/inference.py \
    --checkpoint checkpoints/best_checkpoint.pt \
    --prompt "Once upon a time"

# Interactive mode
python scripts/inference.py \
    --checkpoint checkpoints/best_checkpoint.pt \
    --interactive
```

### Python API

```python
from godgpt import GodGPT, BPETokenizer
from godgpt.inference import GodGPTInference

# Load model and tokenizer
tokenizer = BPETokenizer.load("checkpoints/tokenizer.json")
inference = GodGPTInference.from_pretrained(
    "checkpoints/best_checkpoint.pt",
    tokenizer
)

# Generate text
text = inference.generate(
    "The meaning of life is",
    max_new_tokens=100,
    temperature=0.8,
    top_p=0.9
)
print(text)
```

## ⚙️ Configuration

### Model Configuration (YAML)

```yaml
# Model architecture
vocab_size: 32000
hidden_size: 768
num_layers: 12
max_seq_length: 2048

# Mamba configuration
mamba:
  d_model: 768
  d_state: 16        # SSM state dimension
  d_conv: 4          # Convolution width
  expand: 2          # Expansion factor

# MoE configuration
moe:
  num_experts: 8           # Total experts
  num_experts_per_tok: 2   # Top-k experts
  expert_dim: 3072         # Expert hidden dim
  router_aux_loss_coef: 0.01

use_moe: true
dropout: 0.1
```

### Available Configurations

| Config | Parameters | Description |
|--------|------------|-------------|
| `default.yaml` | ~150M | Standard configuration |
| `small.yaml` | ~10M | For testing/debugging |

## 🔬 Component Deep Dive

### Mamba Layer

The Mamba layer implements the selective state space model:

```python
from godgpt.model.mamba import MambaBlock
from godgpt.utils.config import MambaConfig

config = MambaConfig(
    d_model=256,
    d_state=16,    # State expansion
    d_conv=4,      # Local convolution
    expand=2       # Channel expansion
)

mamba = MambaBlock(config)
x = torch.randn(batch, seq_len, d_model)
output, cache = mamba(x)
```

### MoE Layer

The MoE layer routes tokens to expert networks:

```python
from godgpt.model.moe import MoELayer
from godgpt.utils.config import MoEConfig

config = MoEConfig(
    num_experts=8,
    num_experts_per_tok=2,  # Top-2 routing
    expert_dim=1024
)

moe = MoELayer(hidden_size=256, config=config)
x = torch.randn(batch, seq_len, hidden_size)
output, aux_loss = moe(x)
```

### BPE Tokenizer

Train a custom BPE tokenizer:

```python
from godgpt import BPETokenizer

tokenizer = BPETokenizer(vocab_size=8000)
tokenizer.train(["Text corpus for training..."])

# Encode/decode
tokens = tokenizer.encode("Hello world!")
text = tokenizer.decode(tokens)

# Save/load
tokenizer.save("tokenizer.json")
tokenizer = BPETokenizer.load("tokenizer.json")
```

## 📊 Performance

### Complexity Comparison

| Architecture | Sequence Complexity | Memory |
|--------------|---------------------|--------|
| Transformer (Attention) | O(n²) | O(n²) |
| **Mamba (SSM)** | **O(n)** | **O(n)** |

### MoE Efficiency

With MoE, you can scale model capacity while keeping computation constant:

- **8 experts, top-2**: 8x parameters, 2x compute per token
- **16 experts, top-2**: 16x parameters, 2x compute per token

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- [ ] Flash attention integration for hybrid models
- [ ] Distributed training support
- [ ] ONNX/TensorRT export
- [ ] Additional tokenizer types (SentencePiece, WordPiece)
- [ ] Pre-trained model weights

## 📚 References

### Mamba
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [Efficiently Modeling Long Sequences with Structured State Spaces (S4)](https://arxiv.org/abs/2111.00396)

### Mixture of Experts
- [Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer](https://arxiv.org/abs/1701.06538)
- [Switch Transformers: Scaling to Trillion Parameter Models](https://arxiv.org/abs/2101.03961)
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)

### GPT Architecture
- [Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Language Models are Few-Shot Learners (GPT-3)](https://arxiv.org/abs/2005.14165)

## 📜 Acknowledgments

This implementation is inspired by:
- The original Mamba implementation by Albert Gu and Tri Dao
- Hugging Face Transformers library
- Meta's Llama architecture
- Mistral AI's Mixtral
