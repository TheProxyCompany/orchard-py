import math

import pytest


def test_batched_decode_after_sliding_window_wrap(client, model):
    if model.template_type != "ergo":
        pytest.skip("Requires the Ergo hybrid attention layout")
    text_model_id = model.checkpoint

    def transcript(reply):
        assert not any(delta.error_message for delta in reply.deltas)
        sampled = [delta for delta in reply.deltas if delta.tokens]
        assert (
            reply.usage.prompt_tokens > 512
            and reply.usage.completion_tokens == len(sampled) == 4
        )
        for delta in sampled:
            assert len(delta.tokens) == 1 and len(delta.top_logprobs) == 3
            assert all(
                math.isfinite(entry["probability"]) for entry in delta.top_logprobs
            )
        return [
            (delta.tokens, delta.top_logprobs, delta.cumulative_logprob)
            for delta in sampled
        ]

    options = {
        "deterministic": True,
        "temperature": 0.0,
        "reasoning": False,
        "prefix_cache": False,
        "max_generated_tokens": 4,
        "top_logprobs": 3,
    }
    for trial in range(3):
        messages = [
            [{"role": "user", "content": f"{trial} {row} " + "7 " * 320}]
            for row in range(8)
        ]
        singles = [
            transcript(client.chat(text_model_id, message, **options))
            for message in messages
        ]
        batch = client.chat(text_model_id, messages, **options)
        assert len(batch) == len(singles)
        for reply, single in zip(batch, singles, strict=True):
            for actual, expected in zip(transcript(reply), single, strict=True):
                assert actual == expected
