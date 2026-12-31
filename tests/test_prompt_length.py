import pytest
import torch

from verl.utils.torch_functional import postprocess_data


@pytest.mark.parametrize("side, keep", [("left", slice(-3, None)), ("right", slice(3))])
def test_batched_prompt_window(side, keep):
    tokens = torch.arange(10).reshape(2, 5)
    mask = tokens.ne(0)
    positions = torch.stack([tokens, tokens + 10, tokens + 20], dim=1)
    inputs = tokens, mask, positions
    output = postprocess_data(*inputs, max_length=3, pad_token_id=0, truncation=side)
    for actual, original in zip(output, inputs):
        assert torch.equal(actual, original[..., keep])


def test_short_prompts_in_a_large_batch():
    tokens = torch.arange(8).reshape(4, 2)
    padded, mask, _ = postprocess_data(tokens, torch.ones_like(tokens), tokens, 3, 0)
    assert torch.equal(padded[:, 1:], tokens)
    assert mask.tolist() == [[0, 1, 1]] * 4
