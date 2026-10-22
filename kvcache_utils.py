import torch
from typing import Tuple
from van_utils import check_van_budget, select_van_units, validate_van_options

# Layer-adaptive pooling of the VaN scores: pooling dims and kernel size per quarter of the layers (-1: no pooling)
POOLING_FUNC_LIST = [3, 2, 1, -1]
POOL_SIZE_LIST = [7, 5, 3, 1]


def layer_pooling(layer_idx: int, num_layers: int) -> Tuple[int, int]:
    """(pooling dims, kernel size) of layer `layer_idx` with adaptive pooling"""
    idx = layer_idx // max(1, (num_layers // len(POOLING_FUNC_LIST)))
    #idx = layer_idx // (model.config.num_hidden_layers // len(POOLING_FUNC_LIST))
    return POOLING_FUNC_LIST[idx], POOL_SIZE_LIST[idx]


def pool_scores(val_norm_score, avg_pooling_nd: int, pool_size: int, frame_num: int, patch_size):
    """
    Average-pool per-head scores [heads, frame_num * tokens per frame] laid out as frames of patch_size rows
    (zero padding, counted in the average). 1D pools along the sequence, 2D over each frame, 3D over frames x rows
    x cols; the 2D / 3D kernel shrinks to the largest odd size that fits.
    """
    head_num, _ = val_norm_score.shape

    if avg_pooling_nd == 1:
        avg_pool = torch.nn.AvgPool1d(kernel_size=pool_size, stride=1, padding=pool_size // 2)
    elif avg_pooling_nd == 2:
        avg_pool = torch.nn.AvgPool2d(kernel_size=(pool_size, pool_size), stride=(1, 1), padding=(pool_size // 2, pool_size // 2))
    elif avg_pooling_nd == 3:
        avg_pool = torch.nn.AvgPool3d(kernel_size=(pool_size, pool_size, pool_size), stride=(1, 1, 1), padding=(pool_size // 2, pool_size // 2, pool_size // 2))
    else:
        raise NotImplementedError("We support 1D - 3D Pooling")

    if avg_pooling_nd > 1:
        original_numel = val_norm_score.numel()
        val_norm_reshaped = val_norm_score.reshape(head_num, frame_num, patch_size, -1)

        T = val_norm_reshaped.shape[-3]
        H = val_norm_reshaped.shape[-2]
        W = val_norm_reshaped.shape[-1]

        pool_size_eff = min(pool_size, T, H, W)

        if pool_size_eff % 2 == 0:
            pool_size_eff -= 1

        if pool_size_eff < 2:
            pass
        else:
            if pool_size_eff != pool_size:
                pool_size = pool_size_eff
                if avg_pooling_nd == 2:
                    avg_pool = torch.nn.AvgPool2d(
                        kernel_size=(pool_size, pool_size),
                        stride=(1, 1),
                        padding=(pool_size // 2, pool_size // 2),
                    )
                elif avg_pooling_nd == 3:
                    avg_pool = torch.nn.AvgPool3d(
                        kernel_size=(pool_size, pool_size, pool_size),
                        stride=(1, 1, 1),
                        padding=(pool_size // 2, pool_size // 2, pool_size // 2),
                    )

            val_norm_pooled = avg_pool(val_norm_reshaped)
            val_norm_score = val_norm_pooled.reshape(head_num, -1)
            assert original_numel == val_norm_score.numel()
    # 1D pooling
    else:
        val_norm_score = avg_pool(val_norm_score)
    return val_norm_score


def pool_scores_at_positions(score, positions, token_per_frame: int, patch_size, avg_pooling_nd: int,
                             pool_size: int):
    """
    pool_scores for tokens at arbitrary positions (the INT KV path keeps a different subset of tokens per head)

    score [heads, N] float; positions [heads, N] distinct vision token indices (frame * token_per_frame + patch).
    The scores are placed on the frame grid spanned by the positions and pooled with pool_scores; each result is then
    rescaled by (kernel cells inside the video) / (kernel cells holding a token), i.e. a position without a token
    (evicted) counts as the mean of the tokens around it, a position outside the video as zero (pool_scores' zero
    padding). When the positions are whole frames this equals pool_scores on them exactly.

    The grid holds only the frames of each head that have a token, with up to `reach` empty frames kept between
    two of them (the frames a kernel can span), so it is at most heads x min(span, N * (reach + 1)) frames whatever
    the distance between the positions: frames no kernel around a token touches add nothing to the sums. The
    kernel size and the kernel cells inside the video are those of the whole span.
    Returns the pooled scores [heads, N].
    """
    if avg_pooling_nd <= 0:
        return score
    T = token_per_frame
    cols = T // patch_size
    frame = positions // T
    first = frame.min()
    span = int(frame.max() - first) + 1
    rel = positions - first * T
    if avg_pooling_nd == 1:
        kernel, reach = pool_size, -(-(pool_size // 2) // T)
    else:
        kernel = min(pool_size, span, patch_size, cols)  # pool_scores' kernel on the whole span
        if kernel % 2 == 0:
            kernel -= 1
        if kernel < 2:
            return score
        reach = kernel // 2 if avg_pooling_nd == 3 else 0
    r = kernel // 2

    # Compact frame of each token: per head, occupied frames in order with min(gap, reach) empty frames between them
    sorted_frame, order = frame.sort(dim=1)
    gap = sorted_frame.diff(dim=1)
    step = torch.where(gap == 0, 0, 1 + (gap - 1).clamp(max=reach))
    # Leading zero column sized from the heads, not from step (empty when N == 1)
    compact_sorted = torch.cat([step.new_zeros((step.shape[0], 1)), step.cumsum(dim=1)], dim=1)
    compact = torch.empty_like(compact_sorted).scatter_(1, order, compact_sorted)
    frame_num = int(compact_sorted[:, -1].max()) + 1
    if avg_pooling_nd > 1:
        frame_num = max(frame_num, kernel)  # so that pool_scores does not shrink the kernel below the span's
    flat = compact * T + positions % T

    shape = (score.shape[0], frame_num * T)
    grid = score.new_zeros(shape).scatter_(1, flat, score)
    present = score.new_zeros(shape).scatter_(1, flat, 1.0)
    pooled = pool_scores(grid, avg_pooling_nd, kernel, frame_num, patch_size).gather(1, flat)
    del grid
    covered = (pool_scores(present, avg_pooling_nd, kernel, frame_num, patch_size).gather(1, flat)
               * kernel ** avg_pooling_nd).round()
    del present

    # Kernel cells inside the video [first frame, last frame] (pool_scores' zero padding outside)
    def inside_count(i, n):
        return (torch.clamp(i + r, max=n - 1) - torch.clamp(i - r, min=0) + 1).to(score.dtype)

    if avg_pooling_nd == 1:
        inside = inside_count(rel, span * T)
    else:
        patch = positions % T
        inside = inside_count(patch // cols, patch_size) * inside_count(patch % cols, cols)
        if avg_pooling_nd == 3:
            inside = inside * inside_count(frame - first, span)
    return pooled * (inside / covered)


def process_kv_cache(
    past_key_values,
    model,
    system_size: int,
    inst_size: int,
    token_per_frame: int,
    compress_frame_num: int,
    method: str = "uniform",
    tar_ratio: float = 0.5,
    query_ratio: float = 0.25,
    adaptive_pooling: bool = False,
    is_first_block: bool = False,
    is_last_block: bool = False,
    per_frame: bool = False,
    quantizer=None,
    van_granularity="token",
    van_segment_frames=1,
    van_agg="mean",
) -> Tuple:
    """
    Compress KV cache by keeping only specified number of frames in vision tokens
    
    Args:
        past_key_values: Current KV cache (DynamicCache)
        model: The model instance
        system_size: Size of system tokens
        inst_size: Size of instruction tokens
        token_per_frame: Number of tokens per frame
        compress_frame_num: Number of frames to keep after compression
        method: Compression method ('swa', 'uniform', 'tar_val')
        tar_ratio: Ratio for tar vs other methods (used in 'tar_val')
        query_ratio: Ratio of query frames for tar method
        adaptive_pooling: Whether to use adaptive pooling
        is_first_block: Whether this is the first block
        is_last_block: Whether this is the last block
        per_frame: Whether to select complete frames (for val_norm method)
        quantizer: quant_kv.KeptKVQuantizer storing the kept vision tokens in INT4 / INT2 (None: FP16)
        
    Returns:
        tuple: (compressed_past_key_values, kept_indices): kept_indices is a per-layer list of [heads, kept] sorted
            indices into the vision tokens before compression, or None if nothing was compressed
    """
    
    validate_van_options(van_granularity, van_segment_frames, van_agg)
    if van_granularity != "token" and method != "infinipot-v":
        raise ValueError("VaN units require compression_method infinipot-v")
    if compress_frame_num <= 0:
        return past_key_values, None
    
    # Get current sequence length
    current_seq_len = past_key_values.get_seq_length()
    
    # Calculate vision token range
    vision_start = system_size
    vision_end = current_seq_len
    vision_length = vision_end - vision_start
    current_frame_num = vision_length // token_per_frame
    assert vision_length % token_per_frame == 0, "Vision length must be divisible by token_per_frame"
    
    if current_frame_num <= compress_frame_num:
        return past_key_values, None
    
    # Get key and value states for processing
    num_layers = len(model.model.language_model.layers)
    
    kept_indices = []
    # Process each layer
    for layer_idx in range(num_layers):

        # Layer-Adaptive Pooling
        if adaptive_pooling:
            avg_pooling_nd, attn_pool_size = layer_pooling(layer_idx, num_layers)
        else:
            avg_pooling_nd = -1

        key_states = past_key_values.layers[layer_idx].keys
        value_states = past_key_values.layers[layer_idx].values
        bsz, num_heads, q_len, head_dim = key_states.shape
        
        # Extract vision tokens to compress
        key_states_to_compress = key_states[:, :, system_size:, :]
        value_states_to_compress = value_states[:, :, system_size:, :]
        
        # Select compression method
        # Calculate total tokens to keep
        total_tokens_to_keep = compress_frame_num * token_per_frame
        
        if method == "swa":
            # SWA: Keep the most recent tokens
            start_idx = key_states_to_compress.shape[2] - total_tokens_to_keep
            all_indices = torch.arange(start_idx, key_states_to_compress.shape[2], device=key_states.device)
            all_indices = all_indices.unsqueeze(0).expand(num_heads, -1)
            
        elif method == "uniform":
            # Uniform: Sample tokens uniformly across the sequence
            total_tokens = key_states_to_compress.shape[2]
            step = total_tokens / total_tokens_to_keep
            selected_token_indices = [int(i * step) for i in range(total_tokens_to_keep)]
            all_indices = torch.tensor(selected_token_indices, device=key_states.device)
            all_indices = all_indices.unsqueeze(0).expand(num_heads, -1)
                        
        elif method == "infinipot-v":
            # Combined tar + Value norm approach
            attn_budget = round((1 - tar_ratio) * compress_frame_num * token_per_frame)
            
            # tar part
            if tar_ratio > 0:
                tar_budget = compress_frame_num * token_per_frame - attn_budget
                # At least one recent frame: with 0, the [-0:] slices below would select every frame
                query_frame = max(1, int(current_frame_num * query_ratio))
                query_length = int(query_frame * token_per_frame)
                total_length = key_states_to_compress.shape[2]
                
                # Get query and key embeddings
                query_frame_emb = key_states_to_compress[:, :, -query_length:, :]
                query_emb_norm = query_frame_emb / (query_frame_emb.norm(dim=-1, keepdim=True) + 1e-9)
                
                key_frame_emb = key_states_to_compress[:, :, :-query_length, :]
                key_emb_norm = key_frame_emb / (key_frame_emb.norm(dim=-1, keepdim=True) + 1e-9)
                
                # Pix2pix similarity calculation
                query_emb_norm_reshaped = query_emb_norm.reshape(
                    query_emb_norm.shape[0], query_emb_norm.shape[1],
                    query_frame, token_per_frame, query_emb_norm.shape[-1]
                )
                key_emb_norm_reshaped = key_emb_norm.reshape(
                    key_emb_norm.shape[0], key_emb_norm.shape[1],
                    -1, token_per_frame, key_emb_norm.shape[-1]
                )
                
                key_score = -(
                    query_emb_norm_reshaped.unsqueeze(3) *   # [b, h, q, 1, t, d]
                    key_emb_norm_reshaped.unsqueeze(2)       # [b, h, 1, k, t, d]
                ).sum(dim=-1).mean(dim=2).reshape(query_emb_norm.shape[0], query_emb_norm.shape[1], -1)
                
                recent_indices = torch.arange(
                    total_length - query_length, total_length
                ).unsqueeze(0).expand(num_heads, -1).to(key_states_to_compress.device)
                
                selected_indices = key_score.topk(tar_budget - query_length, dim=-1).indices.squeeze(0)
                tar_indices_combined = torch.cat([selected_indices, recent_indices], dim=-1)
                tar_indices, _ = tar_indices_combined.sort(dim=-1)
            else:
                tar_indices = None
            
            # Value norm part
            val_norm_score = value_states_to_compress.norm(dim=-1)[0, :, :]  # [head, seq_len]
            
            # Apply pooling if enabled
            if avg_pooling_nd > 0:
                patch_size = model.config.height_width if hasattr(model.config, 'height_width') else 14  # fallback
                val_norm_score = pool_scores(val_norm_score, avg_pooling_nd, attn_pool_size,
                                             val_norm_score.shape[-1] // token_per_frame, patch_size)
            
            # Combine tar and Value norm scoring
            if van_granularity != "token":
                protected = torch.zeros_like(val_norm_score, dtype=torch.bool)
                if tar_indices is not None:
                    protected.scatter_(1, tar_indices, True)
                positions = torch.arange(vision_length, device=key_states.device).expand(num_heads, -1)
                all_indices = select_van_units(
                    val_norm_score, total_tokens_to_keep, positions, token_per_frame,
                    van_granularity, van_segment_frames, van_agg, protected).sort(dim=-1).values
            else:
                # Keep the original token path, including topk tie handling, byte-identical.
                if tar_indices is not None:
                    head_indices = torch.arange(num_heads, device=key_states.device).unsqueeze(1).expand(-1, tar_indices.size(1))
                    val_norm_score[head_indices, tar_indices] = val_norm_score.max() + 1

                all_indices = val_norm_score.topk(compress_frame_num * token_per_frame, dim=-1).indices
                all_indices, _ = all_indices.sort(dim=-1)
            
        else:
            raise ValueError(f"Unknown compression method: {method}. Available methods: 'swa', 'uniform', 'tar', 'val_norm', 'tar_val'")
        
        # Apply compression using advanced indexing
        if all_indices.shape[-1] != total_tokens_to_keep:
            raise ValueError("KV token budget was not filled exactly")
        batch_indices = torch.zeros_like(all_indices)
        head_indices = torch.arange(num_heads, device=key_states.device).unsqueeze(1).expand(-1, all_indices.size(1))
        
        # Ensure indices are within bounds
        assert all_indices.max() <= key_states_to_compress.shape[2], \
            f"Selected index max {all_indices.max()} exceeds key length {key_states_to_compress.shape[2]}"
        
        # Gather selected tokens
        new_key_states_to_compress = key_states_to_compress[batch_indices, head_indices, all_indices].unsqueeze(0)
        new_value_states_to_compress = value_states_to_compress[batch_indices, head_indices, all_indices].unsqueeze(0)
        if quantizer is not None:
            new_key_states_to_compress, new_value_states_to_compress = quantizer.apply(
                layer_idx, key_states_to_compress, new_key_states_to_compress, new_value_states_to_compress,
                all_indices)
        
        # Concatenate with system tokens
        new_k = torch.cat([key_states[:, :, :system_size, :], new_key_states_to_compress], dim=2)
        new_v = torch.cat([value_states[:, :, :system_size, :], new_value_states_to_compress], dim=2)
        check_van_budget(new_k.numel() * new_k.element_size() + new_v.numel() * new_v.element_size(),
                         (system_size + total_tokens_to_keep) * num_heads * head_dim *
                         (new_k.element_size() + new_v.element_size()))

        past_key_values.layers[layer_idx].keys = new_k
        past_key_values.layers[layer_idx].values = new_v
        kept_indices.append(all_indices)

    return past_key_values, kept_indices
