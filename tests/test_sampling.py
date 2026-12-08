import torch
from vkv.qwen_inference_ovu import sample_next_token, question_seed, build_parser


def test_greedy_default_is_argmax():
    logits = torch.tensor([[0.1, 2.0, 0.5]])
    assert sample_next_token(logits).tolist() == [[1]]


def test_seeded_sampling_reproducible_and_varies():
    logits = torch.zeros(1, 50)
    s = dict(temperature=1.0, top_p=1.0, top_k=0)
    a = [sample_next_token(logits, s, torch.Generator().manual_seed(7)).item() for _ in range(3)]
    b = [sample_next_token(logits, s, torch.Generator().manual_seed(7)).item() for _ in range(3)]
    assert a == b
    draws = {sample_next_token(logits, s, torch.Generator().manual_seed(k)).item() for k in range(20)}
    assert len(draws) > 1


def test_tiny_top_p_keeps_only_top_token():
    logits = torch.tensor([[1.0, 3.0, 2.9]])
    s = dict(temperature=1.0, top_p=0.001, top_k=0)
    assert {sample_next_token(logits, s, torch.Generator().manual_seed(k)).item() for k in range(20)} == {1}


def test_top_k_filters():
    logits = torch.tensor([[5.0, 4.9, -9.0, -9.0]])
    s = dict(temperature=10.0, top_p=1.0, top_k=2)
    assert {sample_next_token(logits, s, torch.Generator().manual_seed(k)).item() for k in range(50)} <= {0, 1}


def test_question_seed_depends_on_seed_and_key():
    assert question_seed(0, "a") == question_seed(0, "a")
    assert question_seed(0, "a") != question_seed(1, "a")
    assert question_seed(0, "a") != question_seed(0, "b")


def test_cli_args():
    a = build_parser().parse_args(["--dataset", "videomme", "--do_sample", "--gen_seed", "2", "--temperature", "0.7", "--top_p", "0.9"])
    assert a.do_sample and a.gen_seed == 2 and a.temperature == 0.7 and a.top_p == 0.9 and a.top_k == 0
