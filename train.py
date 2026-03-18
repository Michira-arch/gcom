from __future__ import annotations

import logging
import random
import time
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor
from tqdm import tqdm

from config import TrainConfig
from data import DataBundle, make_get_batch
from model import CausalConvLM

log = logging.getLogger(__name__)

@torch.no_grad()
def estimate_loss(
    model: CausalConvLM,
    get_batch,
    eval_iters: int,
) -> dict[str, float]:
    model.eval()
    results: dict[str, float] = {}

    for split in ("train", "val"):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split)
            if x is None:
                continue
            out     = model(x)
            B, T, C = out.shape
            loss    = F.cross_entropy(
                out.reshape(B * T, C),
                y.reshape(B * T).long(),
            )
            if torch.isfinite(loss):
                losses.append(loss.item())

        results[split] = sum(losses) / len(losses) if losses else float("nan")

    model.train()
    return results


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    model: CausalConvLM,
    bundle: DataBundle,
    cfg: TrainConfig,
    device: torch.device,
) -> None:
    if len(bundle.train) <= cfg.max_seq_len:
        log.warning("Training data too short (%d tokens). Skipping training.", len(bundle.train))
        return

    get_batch = make_get_batch(bundle, cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    iters_per_epoch = cfg.eval_interval * cfg.iter_factor
    opt_steps       = 0
    rng             = random.Random(cfg.seed)

    train_loss_history: list[float] = []
    val_loss_history:   list[float] = []
    t0 = time.time()

    for epoch in range(cfg.max_epochs):
        model.train()
        running_loss, n_batches = 0.0, 0

        pbar = tqdm(range(iters_per_epoch), desc=f"Epoch {epoch + 1}/{cfg.max_epochs}")
        optimizer.zero_grad(set_to_none=True)

        for step in pbar:
            x, y = get_batch("train")
            if x is None:
                log.warning("get_batch returned None — stopping epoch early.")
                break

            out     = model(x)
            B, T, C = out.shape
            loss    = F.cross_entropy(
                out.reshape(B * T, C),
                y.reshape(B * T).long(),
            )

            if not torch.isfinite(loss):
                log.warning("Non-finite loss at step %d — skipping.", step)
                optimizer.zero_grad(set_to_none=True)
                continue

            (loss / cfg.grad_accum_steps).backward()
            running_loss += loss.item()
            n_batches    += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}")

            if (step + 1) % cfg.grad_accum_steps == 0:
                # LR warmup
                if cfg.warmup_steps > 0 and opt_steps < cfg.warmup_steps:
                    scale = (opt_steps + 1) / cfg.warmup_steps
                    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
                        pg["lr"] = base_lr * scale

                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

            # Periodic evaluation
            if (step + 1) % (cfg.eval_interval * 3) == 0 and n_batches > 0:
                avg = running_loss / n_batches
                est = estimate_loss(model, get_batch, cfg.eval_iters)
                train_loss_history.append(avg)
                val_loss_history.append(est.get("val", float("nan")))
                log.info(
                    "Epoch %d  step %d  |  train %.4f  val %.4f",
                    epoch + 1, step + 1, avg,
                    est.get("val", float("nan")),
                )
                running_loss, n_batches = 0.0, 0
                model.train()

        # End-of-epoch sample
        _log_sample(model, bundle, cfg, device, rng, epoch)
        model.train()

    log.info("Training complete in %.1f s", time.time() - t0)
    log.info("Train losses: %s", [f"{v:.4f}" for v in train_loss_history])
    log.info("Val   losses: %s", [f"{v:.4f}" for v in val_loss_history])


# ---------------------------------------------------------------------------
# Text generation helpers
# ---------------------------------------------------------------------------

def _log_sample(
    model: CausalConvLM,
    bundle: DataBundle,
    cfg: TrainConfig,
    device: torch.device,
    rng: random.Random,
    epoch: int,
) -> None:
    model.eval()
    seed_ids = _pick_seed(bundle, cfg, rng, device)
    seed_text = _decode(bundle, seed_ids.squeeze(0).tolist())
    log.info("Epoch %d seed:\n%s", epoch + 1, seed_text)

    new_tokens = list(model.generate(
        seed_ids,
        max_new_tokens=cfg.gen_max_new_tokens,
        temperature=cfg.gen_temperature,
        top_k=cfg.gen_top_k,
        top_p=cfg.gen_top_p,
    ))
    if new_tokens:
        full = torch.cat((seed_ids, torch.cat(new_tokens, dim=1)), dim=1)
    else:
        full = seed_ids

    log.info("Epoch %d sample:\n%s\n%s", epoch + 1, "-" * 60, _decode(bundle, full.squeeze(0).tolist()))


def _pick_seed(
    bundle: DataBundle,
    cfg: TrainConfig,
    rng: random.Random,
    device: torch.device,
    seed_len: Optional[int] = None,
) -> Tensor:
    seed_len = seed_len or cfg.inference_seed_len
    src = bundle.val if len(bundle.val) >= seed_len else bundle.train
    max_start = max(0, len(src) - seed_len)
    start = rng.randint(0, max_start)
    ids   = src[start : start + seed_len].tolist()
    if not ids:
        ids = [0]
    return torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)


def _decode(bundle: DataBundle, custom_ids: list[int]) -> str:
    eot = getattr(bundle.tokenizer, "eot_token", 0)
    gpt2_ids = [bundle.custom_to_gpt2.get(i, eot) for i in custom_ids]
    return bundle.tokenizer.decode(gpt2_ids)

