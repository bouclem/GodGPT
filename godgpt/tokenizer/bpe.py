"""
BPE (Byte Pair Encoding) Tokenizer implementation.

This module provides a trainable BPE tokenizer for text processing,
supporting training on custom data and serialization.
"""

import json
import re
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path


class BPETokenizer:
    """
    Byte Pair Encoding tokenizer.
    
    BPE iteratively merges the most frequent pair of bytes/characters
    to build a vocabulary of subword units.
    
    Example:
        >>> tokenizer = BPETokenizer(vocab_size=1000)
        >>> tokenizer.train(["Hello world!", "How are you?"])
        >>> tokens = tokenizer.encode("Hello!")
        >>> text = tokenizer.decode(tokens)
    """
    
    # Special tokens
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    
    def __init__(
        self,
        vocab_size: int = 32000,
        min_frequency: int = 2,
        special_tokens: Optional[List[str]] = None
    ):
        """
        Initialize BPE tokenizer.
        
        Args:
            vocab_size: Target vocabulary size
            min_frequency: Minimum frequency for a merge to be considered
            special_tokens: Additional special tokens
        """
        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        
        # Special tokens
        self.special_tokens = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN
        ]
        if special_tokens:
            self.special_tokens.extend(special_tokens)
        
        # Vocabulary
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        
        # Merge rules (pair -> merged token)
        self.merges: Dict[Tuple[str, str], str] = {}
        self.merge_ranks: Dict[Tuple[str, str], int] = {}
        
        # Pre-tokenization pattern (GPT-2 style)
        self.pattern = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
            re.UNICODE
        )
        
        # Byte encoder/decoder for handling all Unicode
        self.byte_encoder = self._bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        
        self._initialize_vocab()
    
    def _bytes_to_unicode(self) -> Dict[int, str]:
        """
        Create a mapping from bytes to unicode characters.
        
        This handles all possible byte values, mapping them to printable
        Unicode characters.
        """
        # Printable ASCII range
        bs = list(range(ord("!"), ord("~") + 1))
        bs += list(range(ord("¡"), ord("¬") + 1))
        bs += list(range(ord("®"), ord("ÿ") + 1))
        
        cs = bs[:]
        n = 0
        
        # Map remaining bytes to unused Unicode range
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        
        cs = [chr(n) for n in cs]
        return dict(zip(bs, cs))
    
    def _initialize_vocab(self):
        """Initialize vocabulary with special tokens and byte-level characters."""
        self.vocab = {}
        
        # Add special tokens
        for i, token in enumerate(self.special_tokens):
            self.vocab[token] = i
        
        # Add byte-level characters
        start_idx = len(self.special_tokens)
        for byte_char in self.byte_encoder.values():
            if byte_char not in self.vocab:
                self.vocab[byte_char] = start_idx
                start_idx += 1
        
        self._update_inverse_vocab()
    
    def _update_inverse_vocab(self):
        """Update inverse vocabulary mapping."""
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
    
    def _get_pairs(self, word: List[str]) -> Set[Tuple[str, str]]:
        """Get all adjacent pairs in a word."""
        pairs = set()
        for i in range(len(word) - 1):
            pairs.add((word[i], word[i + 1]))
        return pairs
    
    def _get_pair_counts(
        self, 
        word_freqs: Dict[Tuple[str, ...], int]
    ) -> Counter:
        """Count frequency of all pairs across the corpus."""
        pair_counts = Counter()
        
        for word, freq in word_freqs.items():
            if len(word) < 2:
                continue
            
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] += freq
        
        return pair_counts
    
    def _merge_pair(
        self,
        word: Tuple[str, ...],
        pair: Tuple[str, str],
        merged: str
    ) -> Tuple[str, ...]:
        """Merge a specific pair in a word."""
        new_word = []
        i = 0
        
        while i < len(word):
            if i < len(word) - 1 and word[i] == pair[0] and word[i + 1] == pair[1]:
                new_word.append(merged)
                i += 2
            else:
                new_word.append(word[i])
                i += 1
        
        return tuple(new_word)
    
    def train(
        self,
        texts: List[str],
        verbose: bool = True
    ) -> None:
        """
        Train the BPE tokenizer on a corpus.
        
        Args:
            texts: List of text strings to train on
            verbose: Whether to print progress
        """
        if verbose:
            print(f"Training BPE tokenizer with vocab_size={self.vocab_size}")
        
        # Pre-tokenize and count word frequencies
        word_freqs: Dict[Tuple[str, ...], int] = defaultdict(int)
        
        for text in texts:
            # Pre-tokenize using regex pattern
            try:
                words = re.findall(self.pattern, text)
            except:
                # Fallback to simple whitespace splitting
                words = text.split()
            
            for word in words:
                # Convert to bytes then to unicode characters
                word_bytes = word.encode("utf-8")
                word_chars = tuple(self.byte_encoder[b] for b in word_bytes)
                word_freqs[word_chars] += 1
        
        if verbose:
            print(f"Found {len(word_freqs)} unique pre-tokens")
        
        # Current vocabulary size
        current_vocab_size = len(self.vocab)
        num_merges = self.vocab_size - current_vocab_size
        
        if verbose:
            print(f"Performing up to {num_merges} merges")
        
        # Iteratively merge most frequent pairs
        for merge_idx in range(num_merges):
            # Count all pairs
            pair_counts = self._get_pair_counts(word_freqs)
            
            if not pair_counts:
                if verbose:
                    print(f"No more pairs to merge at step {merge_idx}")
                break
            
            # Find most frequent pair
            best_pair = pair_counts.most_common(1)[0]
            pair, freq = best_pair
            
            if freq < self.min_frequency:
                if verbose:
                    print(f"Stopping: best pair frequency ({freq}) below threshold")
                break
            
            # Create merged token
            merged = pair[0] + pair[1]
            
            # Add to vocabulary
            self.vocab[merged] = current_vocab_size + merge_idx
            self.merges[pair] = merged
            self.merge_ranks[pair] = merge_idx
            
            # Apply merge to all words
            new_word_freqs = {}
            for word, word_freq in word_freqs.items():
                new_word = self._merge_pair(word, pair, merged)
                new_word_freqs[new_word] = word_freq
            word_freqs = new_word_freqs
            
            if verbose and (merge_idx + 1) % 1000 == 0:
                print(f"Merge {merge_idx + 1}/{num_merges}: {pair} -> {merged} (freq={freq})")
        
        self._update_inverse_vocab()
        
        if verbose:
            print(f"Training complete. Vocabulary size: {len(self.vocab)}")
    
    def _tokenize_word(self, word: str) -> List[str]:
        """Tokenize a single word using learned BPE merges."""
        # Convert to byte-level characters
        word_bytes = word.encode("utf-8")
        word_chars = [self.byte_encoder[b] for b in word_bytes]
        
        if len(word_chars) <= 1:
            return word_chars
        
        # Apply merges in order of rank
        while True:
            pairs = self._get_pairs(word_chars)
            
            if not pairs:
                break
            
            # Find pair with lowest rank (highest priority)
            best_pair = None
            best_rank = float("inf")
            
            for pair in pairs:
                if pair in self.merge_ranks:
                    rank = self.merge_ranks[pair]
                    if rank < best_rank:
                        best_rank = rank
                        best_pair = pair
            
            if best_pair is None:
                break
            
            # Apply the merge
            merged = self.merges[best_pair]
            new_word_chars = []
            i = 0
            
            while i < len(word_chars):
                if (i < len(word_chars) - 1 and 
                    word_chars[i] == best_pair[0] and 
                    word_chars[i + 1] == best_pair[1]):
                    new_word_chars.append(merged)
                    i += 2
                else:
                    new_word_chars.append(word_chars[i])
                    i += 1
            
            word_chars = new_word_chars
        
        return word_chars
    
    def encode(
        self,
        text: str,
        add_special_tokens: bool = False
    ) -> List[int]:
        """
        Encode text to token IDs.
        
        Args:
            text: Input text string
            add_special_tokens: Whether to add BOS/EOS tokens
            
        Returns:
            List of token IDs
        """
        tokens = []
        
        if add_special_tokens:
            tokens.append(self.vocab[self.BOS_TOKEN])
        
        # Pre-tokenize
        try:
            words = re.findall(self.pattern, text)
        except:
            words = text.split()
        
        # Tokenize each word
        for word in words:
            word_tokens = self._tokenize_word(word)
            
            for token in word_tokens:
                if token in self.vocab:
                    tokens.append(self.vocab[token])
                else:
                    tokens.append(self.vocab[self.UNK_TOKEN])
        
        if add_special_tokens:
            tokens.append(self.vocab[self.EOS_TOKEN])
        
        return tokens
    
    def decode(
        self,
        token_ids: List[int],
        skip_special_tokens: bool = True
    ) -> str:
        """
        Decode token IDs back to text.
        
        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to skip special tokens in output
            
        Returns:
            Decoded text string
        """
        tokens = []
        
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                
                if skip_special_tokens and token in self.special_tokens:
                    continue
                
                tokens.append(token)
            else:
                if not skip_special_tokens:
                    tokens.append(self.UNK_TOKEN)
        
        # Join tokens and convert from byte-level
        text = "".join(tokens)
        
        # Convert back from unicode to bytes
        try:
            byte_list = [self.byte_decoder[c] for c in text]
            text = bytes(byte_list).decode("utf-8", errors="replace")
        except:
            pass
        
        return text
    
    def batch_encode(
        self,
        texts: List[str],
        add_special_tokens: bool = False,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = False
    ) -> Dict[str, List[List[int]]]:
        """
        Encode a batch of texts.
        
        Args:
            texts: List of input texts
            add_special_tokens: Whether to add BOS/EOS tokens
            max_length: Maximum sequence length
            padding: Whether to pad to max_length
            truncation: Whether to truncate to max_length
            
        Returns:
            Dictionary with 'input_ids' and 'attention_mask'
        """
        input_ids = []
        attention_mask = []
        
        for text in texts:
            ids = self.encode(text, add_special_tokens)
            
            # Truncation
            if truncation and max_length is not None:
                ids = ids[:max_length]
            
            input_ids.append(ids)
        
        # Determine padding length
        if padding and max_length is None:
            max_length = max(len(ids) for ids in input_ids)
        
        # Apply padding
        if padding and max_length is not None:
            pad_id = self.vocab[self.PAD_TOKEN]
            
            for i, ids in enumerate(input_ids):
                mask = [1] * len(ids)
                
                if len(ids) < max_length:
                    padding_length = max_length - len(ids)
                    ids.extend([pad_id] * padding_length)
                    mask.extend([0] * padding_length)
                
                input_ids[i] = ids
                attention_mask.append(mask)
        else:
            attention_mask = [[1] * len(ids) for ids in input_ids]
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
    
    def batch_decode(
        self,
        token_ids_batch: List[List[int]],
        skip_special_tokens: bool = True
    ) -> List[str]:
        """Decode a batch of token IDs."""
        return [
            self.decode(ids, skip_special_tokens)
            for ids in token_ids_batch
        ]
    
    @property
    def pad_token_id(self) -> int:
        """Get pad token ID."""
        return self.vocab[self.PAD_TOKEN]
    
    @property
    def unk_token_id(self) -> int:
        """Get unknown token ID."""
        return self.vocab[self.UNK_TOKEN]
    
    @property
    def bos_token_id(self) -> int:
        """Get beginning of sequence token ID."""
        return self.vocab[self.BOS_TOKEN]
    
    @property
    def eos_token_id(self) -> int:
        """Get end of sequence token ID."""
        return self.vocab[self.EOS_TOKEN]
    
    def __len__(self) -> int:
        """Get vocabulary size."""
        return len(self.vocab)
    
    def save(self, path: str) -> None:
        """
        Save tokenizer to file.
        
        Args:
            path: Path to save tokenizer (JSON format)
        """
        # Convert tuple keys to strings for JSON serialization
        merges_serializable = {
            f"{k[0]}|||{k[1]}": v for k, v in self.merges.items()
        }
        merge_ranks_serializable = {
            f"{k[0]}|||{k[1]}": v for k, v in self.merge_ranks.items()
        }
        
        data = {
            "vocab_size": self.vocab_size,
            "min_frequency": self.min_frequency,
            "special_tokens": self.special_tokens,
            "vocab": self.vocab,
            "merges": merges_serializable,
            "merge_ranks": merge_ranks_serializable,
            "byte_encoder": {str(k): v for k, v in self.byte_encoder.items()}
        }
        
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        """
        Load tokenizer from file.
        
        Args:
            path: Path to tokenizer file
            
        Returns:
            Loaded BPETokenizer instance
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        tokenizer = cls(
            vocab_size=data["vocab_size"],
            min_frequency=data["min_frequency"]
        )
        
        tokenizer.special_tokens = data["special_tokens"]
        tokenizer.vocab = data["vocab"]
        tokenizer._update_inverse_vocab()
        
        # Deserialize merges
        tokenizer.merges = {
            tuple(k.split("|||")): v for k, v in data["merges"].items()
        }
        tokenizer.merge_ranks = {
            tuple(k.split("|||")): v for k, v in data["merge_ranks"].items()
        }
        
        # Restore byte encoder
        tokenizer.byte_encoder = {int(k): v for k, v in data["byte_encoder"].items()}
        tokenizer.byte_decoder = {v: k for k, v in tokenizer.byte_encoder.items()}
        
        return tokenizer


class CharacterTokenizer:
    """
    Simple character-level tokenizer for testing and small-scale experiments.
    """
    
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"
    
    def __init__(self, chars: Optional[str] = None):
        """
        Initialize character tokenizer.
        
        Args:
            chars: String of characters to include in vocabulary.
                   If None, uses printable ASCII.
        """
        if chars is None:
            # Printable ASCII + common whitespace
            chars = (
                "abcdefghijklmnopqrstuvwxyz"
                "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "0123456789"
                " \t\n"
                ".,!?;:'\"()-_/\\@#$%^&*+=<>[]{}|`~"
            )
        
        self.special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.BOS_TOKEN, self.EOS_TOKEN]
        
        self.vocab = {token: i for i, token in enumerate(self.special_tokens)}
        for char in chars:
            if char not in self.vocab:
                self.vocab[char] = len(self.vocab)
        
        self.inverse_vocab = {v: k for k, v in self.vocab.items()}
    
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Encode text to token IDs."""
        ids = []
        
        if add_special_tokens:
            ids.append(self.vocab[self.BOS_TOKEN])
        
        for char in text:
            if char in self.vocab:
                ids.append(self.vocab[char])
            else:
                ids.append(self.vocab[self.UNK_TOKEN])
        
        if add_special_tokens:
            ids.append(self.vocab[self.EOS_TOKEN])
        
        return ids
    
    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """Decode token IDs to text."""
        chars = []
        
        for token_id in token_ids:
            if token_id in self.inverse_vocab:
                token = self.inverse_vocab[token_id]
                if skip_special_tokens and token in self.special_tokens:
                    continue
                chars.append(token)
        
        return "".join(chars)
    
    @property
    def pad_token_id(self) -> int:
        return self.vocab[self.PAD_TOKEN]
    
    @property
    def eos_token_id(self) -> int:
        return self.vocab[self.EOS_TOKEN]
    
    def __len__(self) -> int:
        return len(self.vocab)
