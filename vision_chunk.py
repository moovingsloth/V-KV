"""
Temporal chunking of the Qwen2-VL / Qwen2.5-VL vision tower (--vision_chunk_frames)

The vision tower attends within one temporal patch only (cu_seqlens per t slice of grid_thw; Qwen2.5-VL's windows lie
within a t slice too) and its rotary embedding depends on (h, w) only. Encoding a video's grid t axis in chunks and
concatenating the outputs therefore gives the embeddings of one call, while only one chunk's pixels and activations
are on the GPU at a time.

Units: grid t counts temporal patches (temporal_patch_size raw frames each, 2 for Qwen2-VL); --vision_chunk_frames
counts raw frames.
"""

import torch


def temporal_patch_size(model, processor=None, default=2):
    """Raw frames per temporal patch: the model's vision config, else the processor's, else default"""
    sources = [getattr(getattr(model, "config", None), "vision_config", None)]
    sources += [getattr(processor, name, None) for name in ("video_processor", "image_processor")]
    for source in sources:
        value = getattr(source, "temporal_patch_size", None)
        if isinstance(value, int) and value > 0:
            return value
    return default


def check_chunk_frames(chunk_frames):
    """--vision_chunk_frames must be 0 (off) or a positive even number of frames"""
    if chunk_frames < 0 or chunk_frames % 2:
        raise ValueError(f"vision_chunk_frames must be 0 (off) or a positive even number of frames, got {chunk_frames}")


def chunk_temporal_patches(chunk_frames, patch_frames):
    """Temporal patches (grid t) per chunk for chunk_frames raw frames (0: off); ValueError if not a whole number"""
    check_chunk_frames(chunk_frames)
    if chunk_frames % patch_frames:
        raise ValueError(f"vision_chunk_frames must be a multiple of temporal_patch_size {patch_frames}, "
                         f"got {chunk_frames}")
    return chunk_frames // patch_frames


def encode_video_chunked(encode, pixel_values, grid_thw, chunk_t, device=None, dtype=None):
    """
    Vision embeddings of one video, encoded chunk_t temporal patches at a time (the last chunk may be shorter)

    Args:
        encode: encode(pixel_values, grid_thw) -> embeddings, a tensor or a list / tuple of tensors (concatenated),
            e.g. model.get_video_features
        pixel_values: [t * h * w, patch_dim] patches, contiguous by t
        grid_thw: [[t, h, w]] in temporal patches / patches
        chunk_t: Temporal patches per call (0 or >= t: one call)
        device, dtype: Each chunk alone is moved to these before encode

    Returns:
        [t * h * w / merge**2, hidden] embeddings, equal to one encode() call over the whole video
    """
    if grid_thw.shape[0] != 1:
        raise ValueError(f"encode_video_chunked takes one video, got grid_thw {grid_thw.tolist()}")
    t, h, w = (int(x) for x in grid_thw[0].tolist())
    rows_per_t = h * w
    if pixel_values.shape[0] != t * rows_per_t:
        raise ValueError(f"{pixel_values.shape[0]} pixel rows do not match grid_thw {[t, h, w]}")
    step = t if chunk_t <= 0 else min(chunk_t, t)
    outputs = []
    for start in range(0, t, step):
        stop = min(start + step, t)
        chunk_pixels = pixel_values[start * rows_per_t:stop * rows_per_t].to(device=device, dtype=dtype)
        chunk_grid = grid_thw.clone()
        chunk_grid[0, 0] = stop - start
        embeds = encode(chunk_pixels, chunk_grid)
        if isinstance(embeds, (list, tuple)):
            embeds = embeds[0] if len(embeds) == 1 else torch.cat(list(embeds), dim=0)
        outputs.append(embeds)
        del chunk_pixels, chunk_grid, embeds
    if len(outputs) == 1:
        return outputs[0]
    video_embeds = torch.cat(outputs, dim=0)
    del outputs
    return video_embeds
