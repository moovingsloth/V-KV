# Frozen copy of OfflineVideoEval._new_quant_cache and _block_wise_prefill_quant from qwen_inference_ovu.py at main
# 6668085 (the code of baseline job 112986, before the INT KV ablation flags --tar / --van / --uniform_select): the
# reference for tests/test_int4_ablation.py, which checks that the default INT prefill stays identical to it. The
# methods are verbatim; patch them onto OfflineVideoEval. Do not edit.
import time

import torch

from vkv.quant_kv import QuantizedKVCache, tar_share_of_past


class RefPrefill:
    def _new_quant_cache(self, system_size, bits=None):
        num_layers, num_kv_heads, head_dim = self._kv_shape()
        return QuantizedKVCache(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            bits=self.kv_bits if bits is None else bits,
            sys_len=system_size,
            key_channel_norm=self.key_channel_norm,
            q_chunk=self.attn_q_chunk,
            k_tile=self.attn_k_tile,
            fp_elem_bytes=torch.finfo(self.model.dtype).bits // 8,
            coverage_time_bin=self.coverage_time_bin,
            coverage_space_block=self.coverage_space_block,
            track_core=self.dump_positions > 0,
            quantizer=self.kv_quantizer,
            oscar_rot_k=self.oscar_rot_k,
            oscar_rot_v=self.oscar_rot_v,
            oscar_clip_k=self.oscar_clip_k,
            oscar_clip_v=self.oscar_clip_v,
            oscar_center_keys=self.oscar_center_keys,
            adaptive_pooling=self.adaptive_pooling and bits is None,
            kivi_residual=self.kivi_residual,
        )

    def _block_wise_prefill_quant(self, inputs, input_ids, system_size, token_per_frame, total_frames):
        """
        Block-wise prefill with a mixed-precision KV cache (kv_bits 4 / 2)

        Budgets are bytes, in FP16 equivalents of the original settings:
            before compression: system + block_size frames      after compression: system + compress_frame_num frames
        Before each block, the frames that still fit are computed from the actual cache size. If fewer than the
        usual (block_size - compress_frame_num) frames fit, the cache is compressed first (to a larger target near
        the end, like the original's dynamic compress_frame_num). A budget that cannot take a single frame raises.

        Returns:
            tuple: (cache, position_ids_full)
        """
        T = token_per_frame
        R = self.recent_fp16_frames
        step = self.block_size - self.compress_frame_num
        if step < 1:
            raise ValueError(f"block_size ({self.block_size}) must exceed compress_frame_num ({self.compress_frame_num})")
        if not 0 <= R < self.compress_frame_num:
            raise ValueError(f"recent_fp16_frames ({R}) must be in [0, compress_frame_num={self.compress_frame_num})")

        cache = self._new_quant_cache(system_size)
        vision_config = getattr(self.model.config, "vision_config", None)
        merge = getattr(vision_config, "spatial_merge_size", 2)
        rows, cols = (inputs["video_grid_thw"][0, 1:] // merge).tolist()
        if rows * cols != T:
            raise ValueError(f"frame grid {rows} x {cols} does not match {T} tokens per frame")
        cache.frame_grid = (rows, cols)
        # Recent frames the compressions keep FP16 and take TaR queries from (kivi: raised to cover its residual);
        # the TaR allocation uses the same count
        R_fp16 = cache.fp16_recent_frames(T, R)
        if R_fp16 >= self.compress_frame_num:
            raise ValueError(f"{R_fp16} recent FP16 frames (recent_fp16_frames {R}, kivi_residual "
                             f"{self.kivi_residual} at {T} tokens per frame) leave no room for older tokens in "
                             f"compress_frame_num={self.compress_frame_num}")
        token_bytes = cache.fp16_token_bytes
        frame_bytes = T * token_bytes
        budget_pre = (system_size + self.block_size * T) * token_bytes
        budget_post = (system_size + self.compress_frame_num * T) * token_bytes

        system_embeds = self.model.model.get_input_embeddings()(input_ids[:, :system_size])
        pixel_values_videos = inputs["pixel_values_videos"]
        video_grid_thw = inputs["video_grid_thw"]
        position_ids_full, _ = self.model.model.get_rope_index(input_ids, video_grid_thw=video_grid_thw)

        self.last_block_log = []
        cur_frame = 0
        with torch.inference_mode():
            while cur_frame < total_frames:
                remaining = total_frames - cur_frame
                used = cache.nbytes() if cur_frame > 0 else system_size * token_bytes
                fit = (budget_pre - used) // frame_bytes
                entry = {"frame_start": cur_frame, "bytes_before": used, "compressed": False}

                if fit < min(remaining, step):
                    target = max(budget_post, budget_pre - remaining * frame_bytes)
                    target_frames = (target / token_bytes - system_size) / T
                    compress_start = time.time()
                    entry["compressed"] = cache.compress(
                        target_bytes=target,
                        token_per_frame=T,
                        recent_frames=R,
                        method=self.compression_method,
                        tar_share=tar_share_of_past(self.tar_ratio, target_frames, R_fp16),
                    )
                    used = cache.nbytes()
                    if entry["compressed"] and used > target:
                        raise RuntimeError(f"KV cache {used} B after compression exceeds the target {target} B")
                    fit = (budget_pre - used) // frame_bytes
                    entry.update(target_bytes=target, bytes_after_compress=used,
                                 compress_time=time.time() - compress_start)

                frames_in_block = min(remaining, fit)
                if frames_in_block < 1:
                    raise RuntimeError(
                        f"KV budget cannot take a single frame: {used} B in cache after compression, "
                        f"budget {budget_pre} B, one frame {frame_bytes} B (block_size={self.block_size}, "
                        f"compress_frame_num={self.compress_frame_num}, recent_fp16_frames={R} ({R_fp16} kept FP16), "
                        f"kv_bits={self.kv_bits})")
                frame_end = cur_frame + frames_in_block

                block_video_embeds = self._visual_encoding_block(
                    pixel_values_videos, video_grid_thw, cur_frame, frame_end, total_frames
                ).to(system_embeds.device, system_embeds.dtype)
                if cur_frame == 0:
                    block_inputs_embeds = torch.cat([system_embeds, block_video_embeds.unsqueeze(0)], dim=1)
                    token_start = 0
                else:
                    block_inputs_embeds = block_video_embeds.unsqueeze(0)
                    token_start = system_size + cur_frame * T
                token_end = system_size + frame_end * T

                # Language model only: Qwen2-VL ignores logits_to_keep in transformers 4.57
                self.model.model(
                    position_ids=position_ids_full[:, :, token_start:token_end],
                    past_key_values=cache,
                    inputs_embeds=block_inputs_embeds,
                    use_cache=True,
                )
                del block_video_embeds, block_inputs_embeds

                entry.update(frame_end=frame_end, bytes_after_insert=cache.nbytes(),
                             budget_pre=budget_pre, budget_post=budget_post, **cache.stats())
                if entry["bytes_after_insert"] > budget_pre:
                    raise RuntimeError(f"KV cache {entry['bytes_after_insert']} B exceeds the budget {budget_pre} B")
                self.last_block_log.append(entry)
                cur_frame = frame_end

        return cache, position_ids_full
