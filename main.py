"""
Causal Convolution Language Model — Training Pipeline
======================================================
Architecture: Multi-Head Self-Convolution with Dual-Stream (Syntax + Equivalence)
"""

from __future__ import annotations

import logging
import random

import torch

from config import TrainConfig
from data import load_data
from inference import interactive_session
from model import CausalConvLM
from train import train
from utils import get_device, setup_logging

log = logging.getLogger(__name__)

def main() -> None:
    setup_logging()
    cfg    = TrainConfig()          # customise here or wire to argparse/yaml
    device = get_device()

    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)

    # ---- Validate config ----
    if cfg.num_alpha_heads % cfg.num_beta_groups != 0:
        raise ValueError(
            f"num_alpha_heads ({cfg.num_alpha_heads}) must be divisible by "
            f"num_beta_groups ({cfg.num_beta_groups})."
        )
    if cfg.gen_max_new_tokens > cfg.max_seq_len:
        log.warning(
            "gen_max_new_tokens (%d) > max_seq_len (%d). "
            "Generation beyond training length may be unstable.",
            cfg.gen_max_new_tokens, cfg.max_seq_len,
        )

    # ---- Data ----
    bundle = load_data(cfg)

    # ---- Model ----
    model = CausalConvLM(vocab_size=bundle.vocab_size, cfg=cfg).to(device)

    # ---- Train ----
    train(model, bundle, cfg, device)

    # ---- Interactive ----
    interactive_session(model, bundle, cfg, device)


if __name__ == "__main__":
    main()