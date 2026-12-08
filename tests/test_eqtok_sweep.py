"""CPU integration of FP16 keep-step dumps, forced INT storage, and decode-tps logging.

The mocked-peak cases exercise CUDA counter serialization with a CPU model; their peak values are fixtures,
not GPU memory measurements. The unmocked cases preserve the CPU behavior (no CUDA peak fields).
"""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_decode_tps import _Processor
from test_equal_bytes import random_rotations
from test_quant_kv import tiny_inputs, tiny_qwen25vl

from vkv.force_keep import compare_dumps
from vkv.quant_kv import OSCAR_K_ROTATION, OSCAR_V_ROTATION
from vkv.qwen_inference_ovu import GIB, OfflineVideoEval, build_parser

PEAK_BYTES = {"peak_mem_allocated_gib": 3 * GIB, "peak_mem_reserved_gib": 4 * GIB}
ITEM = {"question_id": "001-1", "video_name": "tiny", "video": "unused.mp4", "questions": "Which option?",
        "choices": ["A. first", "B. second"], "answer": "A", "task_type": "tiny", "duration": "short"}


def _evaluate(model, inputs, output_dir, mock_peaks, **kwargs):
    evaluator = OfflineVideoEval(
        "tiny/Qwen2.5-VL-tiny", model=model, processor=_Processor(-1), block_size=8, compress_frame_num=6,
        compression_method="infinipot-v", adaptive_pooling=True, dump_retained_tokens=True, **kwargs,
    )
    evaluator.MAX_GEN_TOKENS = 3
    # Reuse synthetic vision inputs; evaluate_dataset still runs real prefill, compression, decode, and saving.
    evaluator.prepare_video_input = lambda *args: dict(inputs)
    assert model.device.type == "cpu"
    with ExitStack() as stack:
        if mock_peaks:
            stack.enter_context(patch.object(torch.cuda, "is_available", return_value=True))
            for name in ("reset_peak_memory_stats", "synchronize", "empty_cache"):
                stack.enter_context(patch.object(torch.cuda, name))
            stack.enter_context(patch.object(torch.cuda, "max_memory_allocated",
                                           return_value=PEAK_BYTES["peak_mem_allocated_gib"]))
            stack.enter_context(patch.object(torch.cuda, "max_memory_reserved",
                                           return_value=PEAK_BYTES["peak_mem_reserved_gib"]))
        result = evaluator.evaluate_dataset([ITEM], "videomme", str(output_dir), "run")
    path = Path(evaluator.output_path(str(output_dir), "run"))
    with (path / "partial.jsonl").open() as stream:
        row = json.loads(stream.readline())
    with (path / "results.json").open() as stream:
        saved = json.load(stream)
    assert saved["results"] == result["results"] == [row]
    with np.load(path / "retained_tokens" / "001-1.npz") as dump:
        retained = dict(dump)
    with (path / "efficiency.json").open() as stream:
        efficiency = json.load(stream)["overall"]
    assert row["gen_tokens"] == row["decode_timed_tokens"] == evaluator.MAX_GEN_TOKENS
    assert row["decode_time_s"] > 0
    assert row["decode_tok_per_s"] == pytest.approx(row["decode_timed_tokens"] / row["decode_time_s"])
    assert row["prefill_time"] > 0
    assert row["kv_bytes"] > 0
    assert efficiency["decode_gen_tokens_mean"] == row["gen_tokens"]
    assert efficiency["decode_time_s_mean"] == row["decode_time_s"]
    assert efficiency["decode_tok_per_s_mean"] == row["decode_tok_per_s"]
    assert efficiency["decode_tok_per_s_total"] == row["decode_tok_per_s"]
    for key, value in PEAK_BYTES.items():
        if mock_peaks:
            assert row[key] == efficiency[key] == value / GIB
        else:
            assert key not in row
            assert key not in efficiency
    return path, row, retained


@pytest.fixture(scope="module", params=[False, True], ids=["cpu", "mocked-peak-counters"])
def reference(request, tmp_path_factory):
    root = tmp_path_factory.mktemp("eqtok-sweep")
    model = tiny_qwen25vl()
    # 64 tokens per frame lets KIVI g64 keep its default residual of 128 in the two recent FP16 frames.
    inputs = tiny_inputs(frames=16, grid_h=16, grid_w=16)[0]
    path, row, retained = _evaluate(model, inputs, root / "reference", request.param,
                                    kv_bits=16, dump_keep_steps=True)
    assert bool(retained["keep_steps"])
    assert int(retained["num_steps"]) > 1
    rotations = root / "oscar"
    rotations.mkdir()
    for name, seed in ((OSCAR_K_ROTATION, 0), (OSCAR_V_ROTATION, 1)):
        rotation = random_rotations(2, 64, seed)
        torch.save({"layers": {layer: {"rotation": rotation[layer]} for layer in range(2)}}, rotations / name)
    return {"model": model, "inputs": inputs, "path": path, "row": row, "retained": retained,
            "rotations": rotations, "mock_peaks": request.param}


@pytest.mark.parametrize("quantizer,bits", [("kivi", 4), ("oscar", 2)], ids=["int4-kivi-g64", "int2-oscar"])
def test_forced_int_decode_fields(reference, tmp_path, quantizer, bits):
    options = {"kivi_group_size": 64} if quantizer == "kivi" else {
        "oscar_rotation_dir": str(reference["rotations"]),
    }
    _, row, retained = _evaluate(
        reference["model"], reference["inputs"], tmp_path, reference["mock_peaks"], kv_bits=bits,
        kv_quantizer=quantizer, force_keep_indices_from=str(reference["path"]), **options,
    )
    assert row["force_keep_ok"] is True
    assert row["force_keep_steps"] == int(reference["retained"]["num_steps"])
    assert row["retained_vision_tokens_per_head"] == reference["row"]["retained_vision_tokens_per_head"]
    assert row["force_keep_vision_tokens_per_head"] == row["retained_vision_tokens_per_head"]
    assert row["quant_tokens_per_head"] > 0
    assert row["kv_bytes"] < reference["row"]["kv_bytes"]
    assert compare_dumps(reference["retained"], retained)["ok"]
    for key in ("step_frames_seen", "step_kv_tokens_before", "step_kv_tokens_after"):
        np.testing.assert_array_equal(retained[key], reference["retained"][key])


@pytest.mark.parametrize("arguments,expected", [
    (("--kv_bits 16 --dump_retained_tokens --dump_keep_steps --adaptive_pooling --video_max_pixels 0 "
      "--video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 --video_list X"),
     {"kv_bits": 16, "dump_retained_tokens": True, "dump_keep_steps": True}),
    (("--kv_bits 4 --kv_quantizer kivi --kivi_group_size 64 --force_keep_indices_from DIR --adaptive_pooling "
      "--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 --video_list X"),
     {"kv_bits": 4, "kv_quantizer": "kivi", "kivi_group_size": 64, "force_keep_indices_from": "DIR"}),
    (("--kv_bits 2 --kv_quantizer oscar --oscar_rotation_dir DIR --force_keep_indices_from DIR --adaptive_pooling "
      "--video_max_pixels 0 --video_total_pixels 19267584 --tar_ratio 0.5 --query_ratio 0.125 --video_list X"),
     {"kv_bits": 2, "kv_quantizer": "oscar", "oscar_rotation_dir": "DIR", "force_keep_indices_from": "DIR"}),
], ids=["fp16-reference", "int4-kivi-g64", "int2-oscar"])
def test_sweep_arguments(arguments, expected):
    # The existing parser requires --dataset; append each exact sweep argument set without loading a model.
    with patch.object(OfflineVideoEval, "_initialize_model", side_effect=AssertionError("unexpected model load")):
        args = build_parser().parse_args(["--dataset", "videomme", *arguments.split()])
    expected = dict(expected, adaptive_pooling=True, video_max_pixels=0, video_total_pixels=19267584,
                    tar_ratio=0.5, query_ratio=0.125, video_list="X")
    for key, value in expected.items():
        assert getattr(args, key) == value
