"""
Tests for vision_chunk.py (--vision_chunk_frames): the vision tower encoded in chunks along grid t equals one call.

    python -m unittest tests.test_vision_chunk -v

- A fake per-temporal-patch vision function: chunked == unchunked for every chunk size, the last chunk partial too;
  each call sees only its chunk's pixel rows and grid t.
- Validation: odd / negative frames, frames not a multiple of temporal_patch_size, pixel rows not matching the grid.
- A tiny random Qwen2-VL vision tower (CPU): chunked == unchunked.
- OfflineVideoEval._visual_encoding_block with vision_chunk_frames (skipped without qwen_vl_utils).
CPU only.
"""

import importlib.util
import os
import sys
import unittest
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vision_chunk import (check_chunk_frames, chunk_temporal_patches, encode_video_chunked,  # noqa: E402
                          temporal_patch_size)

MERGE = 2


def fake_visual(pixel_values, grid_thw, calls=None, as_list=True):
    """Per temporal patch: mix the patches of each t slice (like attention restricted by cu_seqlens), then merge
    MERGE x MERGE patches. Returns a list per video like get_video_features."""
    t, h, w = (int(x) for x in grid_thw[0].tolist())
    if calls is not None:
        calls.append((pixel_values.shape[0], t, pixel_values.dtype))
    x = pixel_values.reshape(t, h * w, -1)
    x = torch.tanh(x @ torch.linspace(-1, 1, x.shape[-1] ** 2, dtype=x.dtype).reshape(x.shape[-1], -1))
    x = x + x.mean(dim=1, keepdim=True)  # every patch sees its whole t slice, nothing outside it
    x = x.reshape(t * h * w // MERGE ** 2, MERGE ** 2 * x.shape[-1])
    return [x] if as_list else x


def video(t, h=4, w=6, dim=5, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(t * h * w, dim, generator=g), torch.tensor([[t, h, w]])


class TestEncodeChunked(unittest.TestCase):
    def test_chunked_equals_unchunked(self):
        pixels, grid = video(t=7)
        ref = torch.cat(fake_visual(pixels, grid), dim=0)
        for chunk_t in (0, 1, 2, 3, 4, 6, 7, 8, 100):
            for as_list in (True, False):
                with self.subTest(chunk_t=chunk_t, as_list=as_list):
                    calls = []
                    out = encode_video_chunked(lambda p, g: fake_visual(p, g, calls, as_list), pixels, grid, chunk_t)
                    torch.testing.assert_close(out, ref, rtol=0, atol=0)
                    step = 7 if chunk_t in (0,) or chunk_t >= 7 else chunk_t
                    chunk_ts = [min(step, 7 - s) for s in range(0, 7, step)]
                    self.assertEqual([c[1] for c in calls], chunk_ts)  # last chunk partial (e.g. 3+3+1)
                    self.assertEqual([c[0] for c in calls], [ct * 4 * 6 for ct in chunk_ts])

    def test_chunks_are_converted_one_at_a_time(self):
        pixels, grid = video(t=5)
        calls = []
        out = encode_video_chunked(lambda p, g: fake_visual(p, g, calls), pixels, grid, 2,
                                   device="cpu", dtype=torch.float64)
        self.assertEqual([c[2] for c in calls], [torch.float64] * 3)
        self.assertEqual(out.dtype, torch.float64)
        torch.testing.assert_close(out, fake_visual(pixels.double(), grid)[0], rtol=0, atol=0)

    def test_grid_is_not_modified(self):
        pixels, grid = video(t=5)
        encode_video_chunked(fake_visual, pixels, grid, 2)
        self.assertEqual(grid.tolist(), [[5, 4, 6]])

    def test_rows_must_match_grid(self):
        pixels, grid = video(t=5)
        with self.assertRaises(ValueError):
            encode_video_chunked(fake_visual, pixels[:-1], grid, 2)
        with self.assertRaises(ValueError):
            encode_video_chunked(fake_visual, pixels, torch.tensor([[5, 4, 6], [1, 4, 6]]), 2)


class TestValidation(unittest.TestCase):
    def test_frames_to_temporal_patches(self):
        self.assertEqual(chunk_temporal_patches(0, 2), 0)
        self.assertEqual(chunk_temporal_patches(2, 2), 1)
        self.assertEqual(chunk_temporal_patches(16, 2), 8)
        self.assertEqual(chunk_temporal_patches(8, 4), 2)

    def test_invalid_frames(self):
        for frames, patch in ((1, 2), (3, 2), (15, 2), (-2, 2), (6, 4), (2, 4)):
            with self.subTest(frames=frames, patch=patch), self.assertRaises(ValueError):
                chunk_temporal_patches(frames, patch)
        for frames in (1, 7, -4):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                check_chunk_frames(frames)
        check_chunk_frames(0)
        check_chunk_frames(6)

    def test_temporal_patch_size_lookup(self):
        model = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(temporal_patch_size=4)))
        self.assertEqual(temporal_patch_size(model, object()), 4)
        processor = SimpleNamespace(image_processor=SimpleNamespace(temporal_patch_size=3))
        self.assertEqual(temporal_patch_size(SimpleNamespace(config=SimpleNamespace()), processor), 3)
        self.assertEqual(temporal_patch_size(object(), object()), 2)


def tiny_qwen2vl_visual():
    """Random Qwen2-VL vision tower (what get_video_features runs before splitting per video)"""
    from transformers.models.qwen2_vl.configuration_qwen2_vl import Qwen2VLVisionConfig
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VisionTransformerPretrainedModel
    config = Qwen2VLVisionConfig(depth=2, embed_dim=32, hidden_size=64, num_heads=2, mlp_ratio=2, patch_size=14,
                                 spatial_merge_size=2, temporal_patch_size=2, in_channels=3)
    torch.manual_seed(0)
    return Qwen2VisionTransformerPretrainedModel._from_config(config, attn_implementation="sdpa").eval(), config


@unittest.skipUnless(importlib.util.find_spec("transformers"), "needs transformers")
class TestTinyQwen2VLTower(unittest.TestCase):
    def test_chunked_equals_unchunked(self):
        visual, config = tiny_qwen2vl_visual()
        self.assertEqual(temporal_patch_size(SimpleNamespace(config=SimpleNamespace(vision_config=config))), 2)
        encode = lambda pixels, grid: visual(pixels, grid_thw=grid)  # noqa: E731
        pixels, grid = video(t=5, h=4, w=6, dim=3 * 2 * 14 * 14, seed=1)
        with torch.inference_mode():
            ref = encode_video_chunked(encode, pixels, grid, 0)
            self.assertEqual(ref.shape, (5 * 4 * 6 // 4, 64))
            for chunk_t in (1, 2, 3):
                with self.subTest(chunk_t=chunk_t):
                    torch.testing.assert_close(encode_video_chunked(encode, pixels, grid, chunk_t), ref,
                                               rtol=1e-5, atol=1e-5)


@unittest.skipUnless(importlib.util.find_spec("qwen_vl_utils") and importlib.util.find_spec("transformers"),
                     "needs qwen_vl_utils and transformers")
class TestOfflineVideoEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_quant_kv
        from qwen_inference_ovu import OfflineVideoEval
        cls.Eval = OfflineVideoEval
        cls.model = test_quant_kv.tiny_qwen25vl()
        cls.inputs = test_quant_kv.tiny_inputs(frames=9)[0]

    def _evaluator(self, frames):
        return self.Eval("tiny", model=self.model, processor=object(), kv_bits=16, block_size=8, compress_frame_num=0,
                         compression_method="none", vision_chunk_frames=frames)

    def test_block_encoding_matches(self):
        pixels, grid = self.inputs["pixel_values_videos"], self.inputs["video_grid_thw"]
        ref = self._evaluator(0)._visual_encoding_block(pixels, grid, 1, 8, 9)
        for frames in (2, 4, 6, 14, 20):
            with self.subTest(frames=frames):
                ev = self._evaluator(frames)
                self.assertEqual(ev.vision_chunk_t, frames // 2)
                self.assertEqual(ev.experiment_config("videomme")["vision_chunk_frames"], frames)
                torch.testing.assert_close(ev._visual_encoding_block(pixels, grid, 1, 8, 9), ref,
                                           rtol=1e-5, atol=1e-5)

    def test_invalid_frames(self):
        for frames in (3, -2):
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                self._evaluator(frames)


if __name__ == "__main__":
    unittest.main()
