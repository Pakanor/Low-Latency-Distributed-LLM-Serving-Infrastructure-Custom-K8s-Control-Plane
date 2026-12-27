import torch
from transformers import LlamaConfig, LlamaForCausalLM

from app.memory.manager import BlockIndex
from bench import gather_cost as gc

import pytest


@pytest.fixture
def tiny_model():
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=200, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
        attn_implementation="sdpa",
    )
    return LlamaForCausalLM(config).eval()


PARAMS = {"warmup_steps": 1, "decode_steps": 4, "seed": 3}


def case(variant, block_size=16, layout="sequential", batch=1):
    return {"variant": variant, "context": 40, "batch": batch, "block_size": block_size, "layout": layout}


def test_variants_generate_the_same_tokens_and_trace_the_real_path(tiny_model):
    prompt = gc.make_prompt(40, 200, seed=1)
    # hf first: paged permanently switches the attention implementation
    hf = gc.run_pass(tiny_model, prompt, case("hf"), PARAMS, True)
    plain = gc.run_pass(tiny_model, prompt, case("paged"), PARAMS, False)
    paged = gc.run_pass(tiny_model, prompt, case("paged"), PARAMS, True)
    shuffled = gc.run_pass(tiny_model, prompt, case("paged", 8, "shuffled"), PARAMS, True)
    token_copy = gc.run_pass(tiny_model, prompt, case("token_copy", 8, "shuffled"), PARAMS, True)

    for other in (plain, paged, shuffled, token_copy):
        assert other["tokens"] == hf["tokens"]
    assert len(hf["tokens"][0]) == 6
    # 2 layers x (keys, values)
    assert paged["calls_per_step"]["gather"] == 4
    assert paged["calls_per_step"]["scatter"] == 2
    assert paged["calls_per_step"]["sdpa"] == hf["calls_per_step"]["sdpa"] == 2
    for other in (shuffled, token_copy):
        assert other["calls_per_step"]["gather"] == 4
    assert hf["calls_per_step"]["cache_cat"] == 2
    assert plain["calls_per_step"] == {}
    assert paged["adjacent_fraction"] == 1.0
    assert shuffled["adjacent_fraction"] < 1.0


def test_tracer_restores_everything(tiny_model):
    import app.engine.llm_engine as engine_module
    from app.model.paged_attention import PagedStepContext

    before = (
        torch.nn.functional.scaled_dot_product_attention,
        PagedStepContext.attention_mask,
        engine_module.PagedStepContext,
        engine_module.run_paged_forward,
    )
    gc.run_pass(tiny_model, gc.make_prompt(20, 200, 1), case("paged"), PARAMS, True)
    after = (
        torch.nn.functional.scaled_dot_product_attention,
        PagedStepContext.attention_mask,
        engine_module.PagedStepContext,
        engine_module.run_paged_forward,
    )
    assert before == after
    assert "forward" not in vars(tiny_model.lm_head)


def test_judge_tokens():
    assert gc.judge_tokens([1, 2], [1, 2], [0.0, 0.0], [0.0, 0.0])["status"] == "exact"
    assert gc.judge_tokens([1, 3], [1, 2], [1e-5, 1e-5], [0.0, 5e-5])["status"] == "near_tie"
    # clear winner in the reference
    assert gc.judge_tokens([1, 3], [1, 2], [1e-5, 1e-5], [0.0, 0.5])["status"] == "FAIL"
    # tie, but the logits themselves are off
    assert gc.judge_tokens([1, 3], [1, 2], [1e-5, 0.1], [0.0, 5e-5])["status"] == "FAIL"
    assert gc.judge_tokens([1], [1, 2], None, None)["status"] == "FAIL"
    # differences after the divergence come from different prefixes
    assert gc.judge_tokens([3, 9], [2, 2], [1e-5, 7.0], [5e-5, 1.0])["status"] == "near_tie"


def test_prompt_length_leaves_room_for_output():
    assert gc.prompt_length(128, 29) == 128
    assert gc.prompt_length(2048, 29) == 2019


def test_swap_marks_a_pass_unreliable():
    quiet = {"majflt": 0, "vmswap_growth_kb": 0, "pswpin": 10, "pswpout": 0}
    assert not gc.is_unreliable(quiet)
    assert gc.is_unreliable({**quiet, "majflt": 1})
    assert gc.is_unreliable({**quiet, "pswpout": 400})


def test_quick_keeps_explicit_arguments():
    args = gc.parse_args(["--quick", "--contexts", "64"])
    assert args.contexts == [64] and args.reps == 2
    assert gc.parse_args([]).reps == 5


def test_compare_to_reference_sees_real_differences(tiny_model, tmp_path):
    prompt = gc.make_prompt(40, 200, seed=1)

    def pair():
        return [gc.run_pass(tiny_model, prompt, case("hf"), PARAMS, flag) for flag in (False, True)]

    plain, traced = pair()
    gc.compare_to_reference(plain, traced, tmp_path, create=True)
    assert plain["check"]["status"] == traced["check"]["status"] == "exact"

    plain, traced = pair()
    traced["logits"][2] = traced["logits"][2] + 0.5
    traced["tokens"][0][2] = (traced["tokens"][0][2] + 1) % 200
    gc.compare_to_reference(plain, traced, tmp_path, create=False)
    assert traced["check"]["status"] == "FAIL"
    assert abs(traced["check"]["max_logit_diff"] - 0.5) < 1e-3


@pytest.mark.parametrize("variant,layout,expected", [
    ("paged", "sequential", slice),
    ("paged", "shuffled", BlockIndex),
    ("token_copy", "sequential", torch.Tensor),
    ("token_copy", "shuffled", torch.Tensor),
])
def test_variants_read_the_pool_as_described(tiny_model, variant, layout, expected):
    driver = gc.PagedDriver(tiny_model, gc.make_prompt(40, 200, 1), 4, 8, layout,
                            token_copy=variant == "token_copy", seed=3)
    driver.step()
    index = tiny_model.model.layers[0].self_attn.paged_context.gather_index
    assert isinstance(index, expected)
