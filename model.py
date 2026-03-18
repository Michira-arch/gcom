from __future__ import annotations

import logging
from typing import Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from config import TrainConfig

log = logging.getLogger(__name__)

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalisation (no re-centring bias)."""

    def __init__(self, dim: int, eps: float = 1e-8) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.scale * (x / rms)


class GatedMLP(nn.Module):
    """SwiGLU feed-forward block."""

    def __init__(self, d_model: int, expansion: float, dropout: float) -> None:
        super().__init__()
        hidden = int(d_model * expansion)
        self.w_up   = nn.Linear(d_model, hidden, bias=True)
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)
        self.drop   = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.drop(self.w_down(F.silu(self.w_up(x)) * self.w_gate(x)))


class MultiHeadSelfConv(nn.Module):
    """
    Multi-Head Causal Self-Convolution.

    Supports both a full-sequence prefill/training path (FFT convolution)
    and a single-token incremental decode path (cached dot-product).
    """

    def __init__(
        self,
        seq_len: int,
        d_model: int,
        num_alpha_heads: int,
        num_beta_groups: int,
    ) -> None:
        super().__init__()
        assert d_model % num_alpha_heads == 0, "d_model must be divisible by num_alpha_heads"
        assert num_alpha_heads % num_beta_groups == 0, "num_alpha_heads must be divisible by num_beta_groups"

        self.max_seq_len = seq_len
        self.d_model = d_model
        self.num_alpha_heads = num_alpha_heads
        self.num_beta_groups = num_beta_groups
        self.d_head = d_model // num_alpha_heads
        self.alpha_heads_per_beta_group = num_alpha_heads // num_beta_groups

        self.alpha_proj = nn.Linear(d_model, d_model, bias=False)
        self.beta_proj  = nn.Sequential(
            nn.Mish(),
            nn.Linear(d_model, num_beta_groups * self.d_head),
        )
        self.out_proj   = nn.Linear(d_model, d_model, bias=False)
        self.mid_norm   = nn.GroupNorm(num_groups=num_alpha_heads, num_channels=d_model)

        # Learnable per-head exponential decay rates
        head_idx = torch.arange(num_alpha_heads, dtype=torch.float32)
        initial_rates = 8.0 / (2.0 ** head_idx)
        self.decay_params = nn.Parameter(torch.log(torch.exp(initial_rates) - 1))

        # Inference cache — non-persistent (excluded from state_dict)
        self.register_buffer("_cached_alphas", None, persistent=False)
        self.register_buffer("_cached_betas",  None, persistent=False)
        self._cached_seq_len: int = 0

        self._init_weights()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_weights(self) -> None:
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                gain = nn.init.calculate_gain("relu") if "beta_proj" in name else 1.0
                nn.init.orthogonal_(module.weight, gain=gain)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def reset_cache(self) -> None:
        self._cached_alphas  = None
        self._cached_betas   = None
        self._cached_seq_len = 0

    # ------------------------------------------------------------------
    # Core
    # ------------------------------------------------------------------

    def _decay_mask(self, length: int, device: torch.device) -> Tensor:
        """Full causal decay mask — shape ``(1, H, T, 1)``."""
        rates = F.softplus(self.decay_params)
        times = torch.arange(length, device=device, dtype=torch.float32)
        return torch.exp(
            -rates.view(1, -1, 1, 1)
            * times.view(1, 1, -1, 1)
            / self.max_seq_len
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        Parameters
        ----------
        x:
            Input tensor of shape ``(B, T, D)``.

        Returns
        -------
        Tensor of shape ``(B, T, D)``.
        """
        B, T, D = x.shape
        H, Dh   = self.num_alpha_heads, self.d_head

        is_incremental = (T == 1) and (self._cached_alphas is not None) and (not self.training)

        # ------------------------------------------------------------------
        # INCREMENTAL PATH — single-token decode step
        # ------------------------------------------------------------------
        if is_incremental:
            # 1. Project the single new token
            alpha_new = self.alpha_proj(x).view(B, 1, H, Dh).permute(0, 2, 1, 3)  # (B,H,1,Dh)
            beta_new  = self.beta_proj(x).view(B, 1, -1, Dh).permute(0, 2, 1, 3)  # (B,G,1,Dh)
            beta_new  = F.silu(beta_new)

            if self.alpha_heads_per_beta_group > 1:
                beta_new = beta_new.repeat_interleave(self.alpha_heads_per_beta_group, dim=1)

            # 2. Apply positional decay for this specific time-step
            rates = F.softplus(self.decay_params)
            step_decay = torch.exp(-rates * self._cached_seq_len / self.max_seq_len)
            beta_new = beta_new * step_decay.view(1, H, 1, 1)

            # 3. Append to cache and convolve via dot-product over time axis
            self._cached_alphas  = torch.cat([self._cached_alphas, alpha_new], dim=2)
            self._cached_betas   = torch.cat([self._cached_betas,  beta_new],  dim=2)
            self._cached_seq_len += 1

            # Causal conv at position t = sum_τ α[τ] · β[t−τ]  →  dot over reversed betas
            conv_out = torch.einsum(
                "bhtd,bhtd->bhd",
                self._cached_alphas,
                torch.flip(self._cached_betas, dims=[2]),
            )  # (B, H, Dh)

            # 4. Inner residual + GroupNorm gain control
            combined = conv_out.view(B, 1, D) + x                       # (B, 1, D)
            combined = self.mid_norm(combined.permute(0, 2, 1)).permute(0, 2, 1)

            return self.out_proj(combined)

        # ------------------------------------------------------------------
        # PREFILL / TRAINING PATH — full sequence
        # ------------------------------------------------------------------
        # 1. Projections
        alphas = self.alpha_proj(x).view(B, T, H, Dh).permute(0, 2, 1, 3)  # (B,H,T,Dh)
        betas  = self.beta_proj(x).view(B, T, -1, Dh).permute(0, 2, 1, 3)  # (B,G,T,Dh)
        betas  = F.silu(betas)

        if self.alpha_heads_per_beta_group > 1:
            betas = betas.repeat_interleave(self.alpha_heads_per_beta_group, dim=1)

        betas = betas * self._decay_mask(T, x.device)

        # Populate cache during inference prefill (not during training)
        if not self.training:
            self._cached_alphas  = alphas.detach()
            self._cached_betas   = betas.detach()
            self._cached_seq_len = T

        # 2. FFT Causal Convolution
        n_fft       = 2 * T
        conv_fft    = torch.fft.rfft(alphas, n=n_fft, dim=2) * torch.fft.rfft(betas, n=n_fft, dim=2)
        causal_conv = torch.fft.irfft(conv_fft, n=n_fft, dim=2)[:, :, :T, :].to(dtype=x.dtype)

        # 3. Inner residual + GroupNorm gain control
        combined = causal_conv.permute(0, 2, 1, 3).contiguous().view(B, T, D) + x  # (B,T,D)
        combined = self.mid_norm(combined.permute(0, 2, 1)).permute(0, 2, 1)        # GroupNorm on (B,D,T)

        # 4. Standard output projection
        return self.out_proj(combined)


# ---------------------------------------------------------------------------
# Full Model
# ---------------------------------------------------------------------------

class CausalConvLM(nn.Module):
    """
    Language model built from stacked ``MultiHeadSelfConv`` + ``GatedMLP`` blocks.

    The forward pass returns a ``(B, T, vocab_size)`` logit tensor.
    """

    def __init__(
        self,
        vocab_size: int,
        cfg: TrainConfig,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        C = cfg.d_model

        self.token_embed    = nn.Embedding(vocab_size, C)
        self.position_embed = nn.Embedding(cfg.max_seq_len, C)
        self.embed_drop     = nn.Dropout(cfg.dropout)

        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "norm1":      RMSNorm(C),
                "conv":       MultiHeadSelfConv(
                                  cfg.max_seq_len, C,
                                  cfg.num_alpha_heads,
                                  cfg.num_beta_groups,
                              ),
                "drop1":      nn.Dropout(cfg.dropout),
                "norm2":      RMSNorm(C),
                "ffn":        GatedMLP(C, cfg.ffn_expansion, cfg.dropout),
                "drop2":      nn.Dropout(cfg.dropout),
            })
            for _ in range(cfg.num_layers)
        ])

        self.final_norm  = RMSNorm(C)
        self.output_proj = nn.Linear(C, vocab_size, bias=False)

        if cfg.tie_embeddings:
            self.output_proj.weight = self.token_embed.weight

        self.apply(self._init_weights)

        n_params = sum(p.numel() for p in self.parameters())
        log.info("Model initialised — %.2fM parameters", n_params / 1e6)

    # ------------------------------------------------------------------

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------

    def forward(self, x: Tensor, start_pos: int = 0) -> Tensor:
        B, T = x.shape

        pos_ids = torch.arange(start_pos, start_pos + T, device=x.device) % self.cfg.max_seq_len
        h = self.embed_drop(self.token_embed(x) + self.position_embed(pos_ids))

        for block in self.layers:
            residual = h
            h = residual + block["drop1"](block["conv"](block["norm1"](h)))

            residual = h
            h = residual + block["drop2"](block["ffn"](block["norm2"](h)))

        return self.output_proj(self.final_norm(h))

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> Iterator[Tensor]:
        """
        Yields one ``(B, 1)`` token tensor per step.

        Uses a prefill + decode pattern: the full prompt is processed in one
        forward pass, then tokens are generated one at a time.
        """
        self.eval()
        for block in self.layers:
            block["conv"].reset_cache()

        # --- Prefill ---
        prompt_len = idx.size(1)
        logits_last = self(idx, start_pos=0)[:, -1, :]
        idx_next = _sample(logits_last, temperature, top_k, top_p)
        yield idx_next

        # --- Decode ---
        for step in range(max_new_tokens - 1):
            logits_last = self(idx_next, start_pos=prompt_len + step).squeeze(1)
            idx_next = _sample(logits_last, temperature, top_k, top_p)
            yield idx_next


# ---------------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------------

def _sample(
    logits: Tensor,
    temperature: float,
    top_k: Optional[int],
    top_p: Optional[float],
) -> Tensor:
    if temperature > 0:
        logits = logits / temperature

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        threshold = logits.topk(k).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cum_probs - F.softmax(sorted_logits, dim=-1) > top_p
        sorted_logits[remove] = float("-inf")
        logits = torch.zeros_like(logits).scatter_(1, sorted_idx, sorted_logits)

    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

