"""
Per-decode-step attention sparsity (--attn_sparsity_dir, docs/quantonly.md)

For every forward of the generation stage (step 0: the forward over the question tokens after the video, at its
last query position, the one that predicts the first answer token; step s >= 1: the forward of generated token s),
every decoder layer and every query head: the softmax attention p over all N keys the query attends (system,
kept vision tokens, question, generated tokens; INT parts dequantized as the model's attention uses them) and

    k_mass = smallest k such that the k largest p sum to >= mass (default 0.95)
    sparsity = 1 - k_mass / N

The probabilities come from a side computation on the same q and keys (quant_kv.ATTN_OBSERVER, called by the
attention wrapper for every decoder layer while the recorder is installed); the model's own attention is unchanged.
Its time, GPU synchronizations included, is attn_sparsity_time_s, so latency columns can leave it out.

Per question, DIR/<question_id>.npz:
    sparsity [S, L, Hq] float16, sparsity_head_mean [S, L] float32, k_mass [S, L, Hq] int32,
    n_keys_head [S, L, Hq] int32 (keys each head attends), n_keys [S] int32 (max over layers and heads; every head
    attends the same keys unless a mixed layer's head groups keep different token counts),
    mass, video_name, question_id, condition, gen_token_ids [gen tokens] int32, kv_bits
"""

import os
import time
from typing import Callable, Optional

import numpy as np
import torch

import vkv.quant_kv as quant_kv


def mass_count(probs: torch.Tensor, mass: float) -> torch.Tensor:
    """probs [..., N] (each row sums to 1) -> int64 [...]: the smallest number of entries whose largest values sum to
    >= mass (cumulative sum in float64; at most N, also when rounding leaves the total just below mass)"""
    if not 0.0 < mass <= 1.0:
        raise ValueError(f"mass must be in (0, 1], got {mass}")
    cum = probs.double().sort(dim=-1, descending=True).values.cumsum(dim=-1)
    k = (cum < mass).sum(dim=-1) + 1
    return k.clamp(max=probs.shape[-1])


def sparsity_of(probs: torch.Tensor, mass: float):
    """(sparsity = 1 - k / N [...] float64, k [...] int64, N) of probs [..., N]"""
    k = mass_count(probs, mass)
    n = probs.shape[-1]
    return 1.0 - k.double() / n, k, n


class AttnSparsityRecorder:
    """
    Collects the per-step, per-layer, per-query-head sparsity of one question's generation stage. Install with
    start() (sets quant_kv.ATTN_OBSERVER), call begin_step() before every forward, stop() after the last one;
    arrays() gives the npz contents. observe() is what the attention wrapper calls.
    """

    def __init__(self, num_layers: int, num_heads: int, mass: float = 0.95, sync: Optional[Callable] = None):
        mass_count(torch.ones(1), mass)  # validates mass
        self.L, self.H, self.mass = num_layers, num_heads, mass
        self.sync = sync or (lambda: None)
        self.time_s = 0.0
        self._steps: list = []

    def start(self) -> None:
        if quant_kv.ATTN_OBSERVER is not None:
            raise RuntimeError("another attention observer is installed")
        self.time_s = 0.0
        self._steps = []
        quant_kv.set_attn_observer(self)

    def stop(self) -> None:
        if quant_kv.ATTN_OBSERVER is self:
            quant_kv.set_attn_observer(None)

    def begin_step(self) -> None:
        self._steps.append({"k": torch.full((self.L, self.H), -1, dtype=torch.int64),
                            "n": torch.full((self.L, self.H), -1, dtype=torch.int64)})

    def observe(self, layer_idx: int, fn: Callable, *args) -> None:
        """fn(*args) -> logits [Hq, N], or [(query head ids, logits [h, N_g])] for a head-mixed layer"""
        if not self._steps:
            raise RuntimeError("AttnSparsityRecorder.observe before begin_step")
        self.sync()
        t0 = time.perf_counter()
        out = fn(*args)
        parts = out if isinstance(out, list) else [(None, out)]
        step = self._steps[-1]
        for heads, logits in parts:
            _, k, n = sparsity_of(torch.softmax(logits.float(), dim=-1), self.mass)
            rows = slice(None) if heads is None else heads.cpu()
            step["k"][layer_idx, rows] = k.cpu()
            step["n"][layer_idx, rows] = n
        self.sync()
        self.time_s += time.perf_counter() - t0

    @property
    def num_steps(self) -> int:
        return len(self._steps)

    def arrays(self) -> dict:
        """sparsity / sparsity_head_mean / k_mass / n_keys_head / n_keys / mass; raises if a layer / head was not
        observed in some step (an attention call that bypassed the wrapper)"""
        if not self._steps:
            raise RuntimeError("no generation step was recorded")
        k = torch.stack([s["k"] for s in self._steps])
        n = torch.stack([s["n"] for s in self._steps])
        if bool((n < 1).any()):
            missing = sorted({int(i) for i in (n < 1).any(dim=2).nonzero()[:, 1]})
            raise RuntimeError(f"attention sparsity: layers {missing} were not observed in every step")
        sparsity = 1.0 - k.double() / n.double()
        return {
            "sparsity": sparsity.numpy().astype(np.float16),
            "sparsity_head_mean": sparsity.mean(dim=2).numpy().astype(np.float32),
            "k_mass": k.numpy().astype(np.int32),
            "n_keys_head": n.numpy().astype(np.int32),
            "n_keys": n.flatten(1).max(dim=1).values.numpy().astype(np.int32),
            "mass": np.float32(self.mass),
        }

    def save(self, path: str, meta: dict) -> None:
        """arrays() and meta to path (npz, written to a temporary file first)"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, **self.arrays(), **meta)
        os.replace(tmp, path)
