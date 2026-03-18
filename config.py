from dataclasses import dataclass
from typing import Optional

@dataclass
class TrainConfig:
    # Data
    use_dataset: bool = False          # True → HuggingFace; False → clipboard
    dataset_name: str = "roneneldan/TinyStories"
    num_stories: int = 60_000

    # Sequence
    max_seq_len: int = 128
    batch_size: int = 4

    # Model
    d_model: int = 128
    num_layers: int = 1
    num_alpha_heads: int = 1
    num_beta_groups: int = 1
    ffn_expansion: float = 2.6
    dropout: float = 0.1
    tie_embeddings: bool = True

    # Training
    max_epochs: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 0.1
    warmup_steps: int = 1
    grad_accum_steps: int = 1
    grad_clip: float = 1.0
    eval_interval: int = 500
    eval_iters: int = 50
    iter_factor: int = 3            # multiplies eval_interval → iters per epoch
    seed: int = 1337

    # Generation
    gen_max_new_tokens: int = 256
    gen_temperature: float = 1.0
    gen_top_k: Optional[int] = 20
    gen_top_p: Optional[float] = 0.9
    inference_seed_len: int = 10     # tokens used as generation prompt after training
