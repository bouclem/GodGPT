"""
Data loading utilities for GodGPT training.

Provides efficient data loading for text datasets with support for:
- Streaming from large text files
- Dynamic batching
- Shuffling and preprocessing
"""

import os
import random
from typing import List, Optional, Iterator, Callable, Dict, Any
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader, IterableDataset


class TextDataset(Dataset):
    """
    In-memory text dataset for smaller datasets.
    
    Loads all text into memory and creates fixed-length sequences.
    """
    
    def __init__(
        self,
        file_path: str,
        tokenizer: Any,
        max_length: int = 512,
        stride: Optional[int] = None,
        add_special_tokens: bool = True
    ):
        """
        Initialize text dataset.
        
        Args:
            file_path: Path to text file
            tokenizer: Tokenizer with encode() method
            max_length: Maximum sequence length
            stride: Stride between sequences (default: max_length // 2)
            add_special_tokens: Whether to add BOS/EOS tokens
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride if stride is not None else max_length // 2
        self.add_special_tokens = add_special_tokens
        
        # Load and tokenize text
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        
        self.tokens = tokenizer.encode(text, add_special_tokens=False)
        
        # Create sequence starting positions
        self.positions = list(range(0, len(self.tokens) - max_length + 1, self.stride))
        
        if len(self.positions) == 0 and len(self.tokens) > 0:
            # Handle short texts
            self.positions = [0]
    
    def __len__(self) -> int:
        return len(self.positions)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        start = self.positions[idx]
        end = start + self.max_length
        
        # Get sequence
        tokens = self.tokens[start:end]
        
        # Pad if necessary (for last sequence)
        if len(tokens) < self.max_length:
            padding = [self.tokenizer.pad_token_id] * (self.max_length - len(tokens))
            tokens = tokens + padding
        
        input_ids = torch.tensor(tokens, dtype=torch.long)
        
        # Labels are shifted input_ids (next token prediction)
        labels = input_ids.clone()
        
        return {
            "input_ids": input_ids,
            "labels": labels
        }


class StreamingTextDataset(IterableDataset):
    """
    Streaming dataset for large text files.
    
    Reads and processes text in chunks without loading entire file into memory.
    """
    
    def __init__(
        self,
        file_path: str,
        tokenizer: Any,
        max_length: int = 512,
        chunk_size: int = 1024 * 1024,  # 1MB chunks
        shuffle_buffer_size: int = 10000
    ):
        """
        Initialize streaming dataset.
        
        Args:
            file_path: Path to text file
            tokenizer: Tokenizer with encode() method
            max_length: Maximum sequence length
            chunk_size: Size of chunks to read at a time
            shuffle_buffer_size: Number of sequences to buffer for shuffling
        """
        self.file_path = file_path
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_size = chunk_size
        self.shuffle_buffer_size = shuffle_buffer_size
    
    def __iter__(self) -> Iterator[Dict[str, torch.Tensor]]:
        """Iterate through dataset."""
        buffer = []
        token_buffer = []
        
        with open(self.file_path, "r", encoding="utf-8") as f:
            while True:
                chunk = f.read(self.chunk_size)
                
                if not chunk:
                    break
                
                # Tokenize chunk
                tokens = self.tokenizer.encode(chunk, add_special_tokens=False)
                token_buffer.extend(tokens)
                
                # Create sequences from token buffer
                while len(token_buffer) >= self.max_length:
                    sequence = token_buffer[:self.max_length]
                    token_buffer = token_buffer[self.max_length // 2:]  # Overlap
                    
                    input_ids = torch.tensor(sequence, dtype=torch.long)
                    
                    buffer.append({
                        "input_ids": input_ids,
                        "labels": input_ids.clone()
                    })
                    
                    # Yield from buffer when full
                    if len(buffer) >= self.shuffle_buffer_size:
                        random.shuffle(buffer)
                        for item in buffer:
                            yield item
                        buffer = []
        
        # Handle remaining tokens
        if len(token_buffer) > 0:
            # Pad if necessary
            if len(token_buffer) < self.max_length:
                padding = [self.tokenizer.pad_token_id] * (self.max_length - len(token_buffer))
                token_buffer.extend(padding)
            
            sequence = token_buffer[:self.max_length]
            input_ids = torch.tensor(sequence, dtype=torch.long)
            
            buffer.append({
                "input_ids": input_ids,
                "labels": input_ids.clone()
            })
        
        # Yield remaining buffer
        random.shuffle(buffer)
        for item in buffer:
            yield item


class MultiFileDataset(Dataset):
    """
    Dataset that loads from multiple text files.
    """
    
    def __init__(
        self,
        file_paths: List[str],
        tokenizer: Any,
        max_length: int = 512,
        stride: Optional[int] = None
    ):
        """
        Initialize multi-file dataset.
        
        Args:
            file_paths: List of paths to text files
            tokenizer: Tokenizer with encode() method
            max_length: Maximum sequence length
            stride: Stride between sequences
        """
        self.datasets = []
        self.cumulative_sizes = []
        
        total = 0
        for path in file_paths:
            if os.path.exists(path):
                ds = TextDataset(path, tokenizer, max_length, stride)
                self.datasets.append(ds)
                total += len(ds)
                self.cumulative_sizes.append(total)
    
    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Find which dataset contains this index
        for i, cumsize in enumerate(self.cumulative_sizes):
            if idx < cumsize:
                if i == 0:
                    return self.datasets[i][idx]
                return self.datasets[i][idx - self.cumulative_sizes[i - 1]]
        
        raise IndexError(f"Index {idx} out of range")


def create_dataloader(
    file_path: str,
    tokenizer: Any,
    batch_size: int = 32,
    max_length: int = 512,
    shuffle: bool = True,
    num_workers: int = 0,
    streaming: bool = False,
    **kwargs
) -> DataLoader:
    """
    Create a DataLoader for text data.
    
    Args:
        file_path: Path to text file or directory
        tokenizer: Tokenizer instance
        batch_size: Batch size
        max_length: Maximum sequence length
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        streaming: Whether to use streaming dataset
        **kwargs: Additional arguments for dataset
        
    Returns:
        DataLoader instance
    """
    if os.path.isdir(file_path):
        # Load all .txt files from directory
        files = [
            os.path.join(file_path, f) 
            for f in os.listdir(file_path) 
            if f.endswith(".txt")
        ]
        dataset = MultiFileDataset(files, tokenizer, max_length)
    elif streaming:
        dataset = StreamingTextDataset(file_path, tokenizer, max_length, **kwargs)
        shuffle = False  # Streaming datasets handle their own shuffling
    else:
        dataset = TextDataset(file_path, tokenizer, max_length, **kwargs)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and not streaming,
        num_workers=num_workers,
        pin_memory=True
    )


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching.
    
    Args:
        batch: List of samples
        
    Returns:
        Batched dictionary
    """
    input_ids = torch.stack([item["input_ids"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    
    return {
        "input_ids": input_ids,
        "labels": labels
    }
