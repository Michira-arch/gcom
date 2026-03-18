from __future__ import annotations

import logging
import sys

import torch

log = logging.getLogger(__name__)

def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

def get_device() -> torch.device:
    if torch.cuda.is_available():
        log.info("Using CUDA.")
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        log.info("Using Apple MPS.")
        return torch.device("mps")
    log.info("Using CPU.")
    return torch.device("cpu")

