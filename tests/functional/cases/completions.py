import httpx
import pytest

from tests.functional.cases._timeout import HTTP_TIMEOUT_S
from tests.functional.cases._token_budget import semantic_token_limit

pytestmark = pytest.mark.asyncio


async def test_non_streaming_text_completion(live_server, text_model_id):
    prompts = ["Say hello in one short sentence.", "Name a planet."]
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_S) as client:

        async def complete(prompt, limit, **options):
            response = await client.post(
                f"{live_server}/v1/completions",
                json={
                    "model": text_model_id,
                    "prompt": prompt,
                    "apply_chat_template": True,
                    "max_completion_tokens": limit,
                    "temperature": 0.0,
                    **options,
                },
            )
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["object"] == "text_completion"
            usage = body["usage"]
            assert usage["input_tokens"] > 0
            assert usage["output_tokens"] > 0
            assert (
                usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
            )
            return body

        first = await complete(prompts[0], semantic_token_limit(text_model_id, 64))
        (choice,) = first["choices"]
        assert choice["text"].strip()
        assert choice["finish_reason"] in ("stop", "length")

        second = await complete(prompts[1], 2)
        batch = await complete(prompts, 2, n=2, best_of=3)
        control = await complete(prompts, 2, n=2)
        assert [choice["index"] for choice in batch["choices"]] == [0, 1, 2, 3]
        assert batch["usage"]["input_tokens"] == (
            first["usage"]["input_tokens"] + second["usage"]["input_tokens"]
        )
        assert 6 <= batch["usage"]["output_tokens"] <= 12
        assert batch["usage"]["output_tokens"] > control["usage"]["output_tokens"]
