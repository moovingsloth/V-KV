# Frozen copy of OfflineVideoEval._block_wise_prefill and block_process from qwen_inference_ovu.py at 0923788
# (dev/equal-bytes, before the real INT storage of --kept_kv_bits, quant_kv.KeptKVCache): the reference for
# tests/test_kept_kv_real.py, which checks that --kv_bits 16 with --kept_kv_bits 16 and the simulated minmax
# --kept_kv_bits stay identical to it. The methods are verbatim; patch them onto OfflineVideoEval. Do not edit.
import time

import torch
from transformers import DynamicCache

from kvcache_utils import process_kv_cache
from quant_kv import FakeQuantEviction, KeptKVQuantizer, dynamic_cache_stats


class RefFP16Prefill:
    def _block_wise_prefill(self, inputs, input_ids, past_key_values, system_size, inst_size, 
                             token_per_frame, vision_length, total_frames, quantizer=None):
        """
        Perform block-wise prefill with integrated vision encoding
        
        Features:
        - Vision encoding happens within the block loop
        - Each iteration: extract frame pixels -> vision tower -> LLM forward -> KV compression
        
        Args:
            inputs: Original inputs containing pixel_values_videos and video_grid_thw
            input_ids: Input token IDs
            past_key_values: KV cache to update
            system_size: Size of system tokens
            inst_size: Size of instruction tokens
            token_per_frame: Number of tokens per frame (after patch merger)
            vision_length: Total vision token length
            total_frames: Total number of frames in the video
            quantizer: KeptKVQuantizer storing the kept vision tokens in INT (None: FP16)
            
        Returns:
            tuple: (past_key_values, position_ids_full) - Updated KV cache and position IDs for generation
        """
        cur_frame = 0  # Track by frame index instead of token position
        
        # Get system token embeddings (these are text embeddings, processed once)
        system_input_ids = input_ids[:, :system_size]
        system_embeds = self.model.model.get_input_embeddings()(system_input_ids)
        
        # Get pixel values and grid info
        pixel_values_videos = inputs["pixel_values_videos"]
        video_grid_thw = inputs["video_grid_thw"]
        
        # Calculate position_ids for the full sequence (needed for 3D RoPE)
        position_ids_full, _ = self.model.model.get_rope_index(input_ids, video_grid_thw=video_grid_thw)
        
        # Store height_width for KV cache compression
        self.model.config.height_width = (
            position_ids_full[1, :, system_size:system_size + token_per_frame].max() - 
            position_ids_full[1, :, system_size:system_size + token_per_frame].min() + 1
        )
        
        self.fake_quant = (FakeQuantEviction(self._new_quant_cache(system_size, self.fake_quant_bits),
                                             self.recent_fp16_frames) if self.fake_quant_bits else None)

        # Calculate how many frames to process per block
        # Considering compression: actual new frames = block_size - compress_frame_num (except first block)
        
        while cur_frame < total_frames:
            # Calculate frame range for this block
            frame_start = cur_frame
            
            # Calculate how many frames can be processed in this block
            # For first block: full block_size frames
            # For subsequent blocks: block_size - compress_frame_num (since compress_frame_num frames are cached)
            if frame_start == 0:
                frames_in_block = min(self.block_size, total_frames)
            else:
                # Account for compressed frames in cache
                vis_cache_frames = self.compress_frame_num
                frames_in_block = min(self.block_size - vis_cache_frames, total_frames - frame_start)
            
            frame_end = frame_start + frames_in_block
            
            # Determine block type
            is_first_block = (frame_start == 0)
            is_last_block = (frame_end >= total_frames)
            
            # Step 1: Vision encoding for this block of frames
            block_video_embeds = self._visual_encoding_block(
                pixel_values_videos, video_grid_thw, 
                frame_start, frame_end, total_frames
            )
            block_video_embeds = block_video_embeds.to(system_embeds.device, system_embeds.dtype)
            
            # Step 2: Prepare inputs_embeds for this block
            if is_first_block:
                # First block: system tokens + vision tokens
                block_inputs_embeds = torch.cat([system_embeds, block_video_embeds.unsqueeze(0)], dim=1)
                # Calculate token range for position_ids
                token_start = 0
                token_end = system_size + frames_in_block * token_per_frame
            else:
                # Subsequent blocks: only vision tokens (system tokens are in cache)
                block_inputs_embeds = block_video_embeds.unsqueeze(0)
                # Token range for position_ids
                token_start = system_size + frame_start * token_per_frame
                token_end = system_size + frame_end * token_per_frame
            
            # Get position_ids for this block from the full position_ids
            position_ids = position_ids_full[:, :, token_start:token_end]
            
            # Step 3: LLM forward for this block
            # The language model alone: prefill logits are unused, and Qwen2-VL in transformers 4.57 has no
            # logits_to_keep, so the LM head would materialize block_tokens x vocab logits.
            with torch.inference_mode():
                outputs = self.model.model(
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=block_inputs_embeds,
                    use_cache=True
                )

            # Update cache
            past_key_values = outputs.past_key_values
            
            # Step 4: KV cache compression for non-last blocks ("none": chunked full-KV prefill)
            if not is_last_block and self.compression_method != "none":
                # Calculate remaining frames
                res_frame_num = total_frames - frame_end
                
                # Dynamic compression frame calculation
                if (self.compress_frame_num + res_frame_num) >= self.block_size:
                    compress_frame_num = self.compress_frame_num
                else:
                    compress_frame_num = self.block_size - res_frame_num
                
                # Apply KV cache compression
                n_vis_before = past_key_values.get_seq_length() - system_size
                past_key_values, kept_indices = self._timed_compress(
                    process_kv_cache,
                    past_key_values=past_key_values,
                    model=self.model,
                    system_size=system_size,
                    inst_size=inst_size,
                    token_per_frame=token_per_frame,
                    compress_frame_num=compress_frame_num,
                    method=self.compression_method,
                    tar_ratio=self.tar_ratio,
                    query_ratio=self.query_ratio,
                    adaptive_pooling=self.adaptive_pooling,
                    is_first_block=is_first_block,
                    is_last_block=is_last_block,
                    per_frame=self.per_frame,
                    quantizer=quantizer
                )
                if self.fake_quant is not None and kept_indices is not None:
                    self._timed_compress(self.fake_quant.apply, past_key_values, kept_indices, n_vis_before,
                                         token_per_frame)
            
            # Move to next block
            cur_frame = frame_end
        
        # Return the last position for generation stage
        return past_key_values, position_ids_full

    def block_process(self, inputs):
        """
        Block processing approach with integrated vision-LLM processing
        
        This is the main entry point for block processing.
        Vision encoding happens inside the block loop.
        
        Args:
            inputs: Preprocessed inputs
            
        Returns:
            Generated response text
        """
        # Extract video tokens and calculate dimensions
        input_ids = inputs["input_ids"]
        video_token_id = self.model.config.video_token_id
        frame_number = inputs["video_grid_thw"][0, 0].item()
        
        # Calculate token positions and dimensions
        mask_indices = (input_ids[0, :] == video_token_id).nonzero(as_tuple=True)[0]
        system_size = input_ids[0, :mask_indices[0] - 1].shape[-1] + 1  # vision_start
        inst_size = input_ids[0, mask_indices[-1] + 2:].shape[-1] + 1  # including vision end token
        token_per_frame = int((input_ids == video_token_id).sum() // frame_number)
        
        # Calculate video-related dimensions
        total_frames = frame_number
        
        token_length = input_ids.shape[1]
        vision_length = token_length - system_size - inst_size
        
        self._print(f"Block Processing: {total_frames} frames, {token_per_frame} tokens/frame")
        self._print(f"Block size: {self.block_size}, Compress frames: {self.compress_frame_num}, KV bits: {self.kv_bits}, "
                    f"kept KV bits: {self.kept_kv_bits}")

        # Step 1: Block-wise Prefill with integrated vision encoding
        self.compress_time_s = 0.0
        self._sync()
        prefill_start = time.time()
        if self.kv_bits == 16:
            # Initialize past_key_values for caching
            past_key_values = DynamicCache()
            quantizer = None
            if self.kept_kv_bits < 16:
                quantizer = KeptKVQuantizer(len(self.model.model.language_model.layers), self.kept_kv_bits,
                                            key_channel_norm=self.key_channel_norm)
            past_key_values, position_ids_full = self._block_wise_prefill(
                inputs, input_ids, past_key_values,
                system_size, inst_size, token_per_frame, vision_length,
                total_frames, quantizer=quantizer
            )
            if quantizer is None:
                kv_stats = dynamic_cache_stats(past_key_values, system_size)
            else:
                self._timed_compress(quantizer.finalize, past_key_values, system_size)
                kv_stats = quantizer.stats(past_key_values, system_size)
            if self.fake_quant is not None:
                kv_stats.update(self.fake_quant.stats(past_key_values))
        else:
            past_key_values, position_ids_full = self._block_wise_prefill_quant(
                inputs, input_ids, system_size, token_per_frame, total_frames
            )
            kv_stats = past_key_values.stats()
            if self.dump_positions:
                self.last_positions = dict(past_key_values.positions(), total_frames=total_frames,
                                           token_per_frame=token_per_frame)
        self._sync()
        decode_start = time.time()

        # Step 2: Generation Stage
        response = self._generation_stage(inputs, past_key_values, position_ids_full)
        self._sync()

        self.last_stats = {
            "prefill_time": decode_start - prefill_start,
            "decode_time": time.time() - decode_start,
            "total_frames": total_frames,
            "token_per_frame": token_per_frame,
            **kv_stats,
        }
        if self.compress_timer:
            self.last_stats.update(
                compress_time_s=self.compress_time_s,
                compress_overhead_pct=self.compress_time_s / self.last_stats["prefill_time"] * 100,
            )
        if self.kv_bits < 16:
            log = self.last_block_log
            self.last_stats.update(
                num_blocks=len(log),
                num_compressions=sum(e["compressed"] for e in log),
                compress_time=sum(e.get("compress_time", 0.0) for e in log),
                max_kv_bytes_before_compress=max(e["bytes_after_insert"] for e in log),
                kv_budget_before_compress=log[0]["budget_pre"],
                max_kv_bytes_after_compress=max((e["bytes_after_compress"] for e in log if e["compressed"]), default=None),
                kv_budget_after_compress=log[0]["budget_post"],
                # Compressions near the end target more than budget_post (dynamic compress_frame_num)
                kv_budget_ok=all(e["bytes_after_insert"] <= e["budget_pre"]
                                 and (not e["compressed"] or e["bytes_after_compress"] <= e["target_bytes"])
                                 for e in log),
            )
            if self.equal_bytes:
                self.last_stats["fp16_fill_frames"] = max(e.get("fp16_fill_frames", 0) for e in log)
        self._print(f"KV stats: {kv_stats}")

        return response

