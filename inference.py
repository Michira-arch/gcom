from __future__ import annotations

import logging

import torch

from config import TrainConfig
from data import DataBundle
from model import CausalConvLM

log = logging.getLogger(__name__)

def interactive_session(
    model: CausalConvLM,
    bundle: DataBundle,
    cfg: TrainConfig,
    device: torch.device,
) -> None:
    log.info("Starting interactive session. Type 'exit' or 'quit' to stop.")
    model.eval()

    while True:
        try:
            print("\nPrompt (blank line to submit) >> ", end="", flush=True)
            lines: list[str] = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            prompt_text = "\n".join(lines)
        except (KeyboardInterrupt, EOFError):
            print()
            log.info("Session ended.")
            break

        if prompt_text.strip().lower() in {"exit", "quit"}:
            log.info("Session ended.")
            break

        gpt2_ids  = bundle.tokenizer.encode(prompt_text)
        custom_ids = [bundle.gpt2_to_custom[t] for t in gpt2_ids if t in bundle.gpt2_to_custom]

        if not custom_ids:
            log.warning("Prompt tokens not in vocabulary — using fallback token [0].")
            custom_ids = [0]

        input_tensor = torch.tensor(custom_ids, dtype=torch.long, device=device).unsqueeze(0)
        eot = getattr(bundle.tokenizer, "eot_token", 0)

        print("Model: ", end="", flush=True)
        try:
            for token_tensor in model.generate(
                input_tensor,
                max_new_tokens=cfg.gen_max_new_tokens,
                temperature=cfg.gen_temperature,
                top_k=cfg.gen_top_k,
                top_p=cfg.gen_top_p,
            ):
                cid = token_tensor.item()
                gid = bundle.custom_to_gpt2.get(cid, eot)
                print(bundle.tokenizer.decode([gid]), end="", flush=True)
        except Exception:
            log.exception("Error during generation.")
        print()

