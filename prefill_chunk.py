"""
Chunked LLM prefill of one block along the sequence (--prefill_chunk_tokens)

A block of L tokens is fed to the language model as consecutive chunks of N tokens, each appended to the same cache.
Chunk c's queries attend to every cached token (the system tokens, the compressed past, the block's earlier chunks)
plus their own chunk causally: the model derives cache_position from the cache length and builds a bottom-right
aligned causal mask (FlashAttention-2 / SDPA in transformers; QuantKVLayer.attend aligns the same way and attends to
all quantized past tokens), which is exactly the block's causal mask restricted to the chunk's rows. Each layer's
keys / values of a chunk depend only on its input hidden states, so the final cache and the hidden states of every
token equal the one-shot forward (up to floating-point accumulation order); the peak activations (MLP intermediates,
attention outputs) scale with N instead of L.

The 3D mrope position ids [3, B, L] are sliced with the embeddings; nothing is recomputed from the chunk.

Only the cache is used downstream of a block forward (InfiniPot-V's TaR / VaN score the cached keys / values after
the forward, KeptKVQuantizer / FakeQuantEviction rewrite the cache after it), so no outputs are concatenated: the
helper returns the last token's last-layer hidden state only.
"""

import torch


def check_prefill_chunk_tokens(chunk_tokens):
    """--prefill_chunk_tokens must be 0 (off) or positive"""
    if not isinstance(chunk_tokens, int) or chunk_tokens < 0:
        raise ValueError(f"prefill_chunk_tokens must be 0 (off) or a positive number of tokens, got {chunk_tokens}")


def chunk_bounds(length, chunk_tokens):
    """[(start, stop)] covering range(length) in chunks of chunk_tokens (0 or >= length: one chunk)"""
    step = length if chunk_tokens <= 0 else min(chunk_tokens, length)
    return [(start, min(start + step, length)) for start in range(0, length, max(step, 1))]


def prefill_forward(language_model, inputs_embeds, position_ids, past_key_values, chunk_tokens=0):
    """
    language_model(inputs_embeds, position_ids, past_key_values, use_cache=True) over one block, chunk_tokens tokens
    at a time (0 or a block that fits: one call)

    Args:
        language_model: model.model of Qwen2(.5)-VL (or any decoder taking 3D / 2D position_ids), no LM head
        inputs_embeds: [B, L, hidden]
        position_ids: [3, B, L] mrope (or [B, L]) positions of these tokens
        past_key_values: Cache the block is appended to (DynamicCache, QuantizedKVCache)

    Returns:
        (past_key_values, last_hidden): the updated cache and the last token's last-layer hidden state [B, hidden]
    """
    length = inputs_embeds.shape[1]
    if position_ids.shape[-1] != length:
        raise ValueError(f"position_ids cover {position_ids.shape[-1]} tokens, inputs_embeds {length}")
    last_hidden = None
    for start, stop in chunk_bounds(length, chunk_tokens):
        outputs = language_model(
            position_ids=position_ids[..., start:stop],
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds[:, start:stop],
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        # A copy, so that the chunk's [B, chunk, hidden] states are freed before the next chunk
        last_hidden = outputs.last_hidden_state[:, -1].clone()
        del outputs
    return past_key_values, last_hidden
