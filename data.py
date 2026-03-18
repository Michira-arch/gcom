from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor

from config import TrainConfig

log = logging.getLogger(__name__)

@dataclass
class DataBundle:
    train: Tensor
    val: Tensor
    vocab_size: int
    custom_to_gpt2: dict[int, int]
    gpt2_to_custom: dict[int, int]
    tokenizer: object  # tiktoken.Encoding


def load_data(cfg: TrainConfig) -> DataBundle:
    """Load text, tokenise with GPT-2 BPE, and return train/val splits."""
    import tiktoken

    text = _acquire_text(cfg)
    enc  = tiktoken.get_encoding("gpt2")

    gpt2_tokens = enc.encode(text)
    if not gpt2_tokens:
        raise RuntimeError("Text tokenised to zero tokens.")

    unique = sorted(set(gpt2_tokens))
    g2c = {g: i for i, g in enumerate(unique)}
    c2g = {i: g for g, i in g2c.items()}
    custom_tokens = [g2c[t] for t in gpt2_tokens]
    vocab_size = len(unique)

    data = torch.tensor(custom_tokens, dtype=torch.long)
    n_train = max(int(0.9 * len(data)), len(data) - cfg.max_seq_len - 1)
    train_data, val_data = data[:n_train], data[n_train:]

    # Entropy diagnostic
    counts = torch.bincount(train_data, minlength=vocab_size).float()
    probs  = counts[counts > 0] / counts.sum()
    entropy = -(probs * probs.log()).sum().item()
    log.info("Vocab size: %d  |  Train tokens: %d  |  Val tokens: %d  |  Entropy: %.4f nats",
             vocab_size, len(train_data), len(val_data), entropy)

    return DataBundle(
        train=train_data,
        val=val_data,
        vocab_size=vocab_size,
        custom_to_gpt2=c2g,
        gpt2_to_custom=g2c,
        tokenizer=enc,
    )


def _acquire_text(cfg: TrainConfig) -> str:
    if cfg.use_dataset:
        return _load_from_huggingface(cfg)
    return _load_from_clipboard()


def _load_from_huggingface(cfg: TrainConfig) -> str:
    from datasets import load_dataset as hf_load

    log.info("Loading dataset '%s' …", cfg.dataset_name)
    dataset = hf_load(cfg.dataset_name)
    split   = dataset["train"]
    n       = min(cfg.num_stories, len(split))
    stories = [
        split[i]["text"]
        for i in range(n)
        if split[i].get("text", "").strip()
    ]
    if not stories:
        raise RuntimeError(f"No usable stories found in '{cfg.dataset_name}'.")
    log.info("Loaded %d stories from '%s'.", len(stories), cfg.dataset_name)
    return " ".join(stories)


def _load_from_clipboard() -> str:
    import pyperclip  # type: ignore

    text = pyperclip.paste()
    if not text or text.isspace():
        raise RuntimeError("Clipboard is empty or contains only whitespace.")
    log.info("Loaded %d characters from clipboard.", len(text))
    return text


# ---------------------------------------------------------------------------
# Batch sampler
# ---------------------------------------------------------------------------

def make_get_batch(bundle: DataBundle, cfg: TrainConfig, device: torch.device):
    """Returns a ``get_batch(split)`` closure."""

    def get_batch(split: str) -> tuple[Optional[Tensor], Optional[Tensor]]:
        src = bundle.train if split == "train" else bundle.val
        if src is None or len(src) <= cfg.max_seq_len:
            return None, None
        starts = len(src) - cfg.max_seq_len
        bs     = min(cfg.batch_size, starts)
        ix     = torch.randint(starts, (bs,))
        x = torch.stack([src[i : i + cfg.max_seq_len]     for i in ix]).to(device)
        y = torch.stack([src[i + 1 : i + cfg.max_seq_len + 1] for i in ix]).to(device)
        return x, y

    return get_batch

