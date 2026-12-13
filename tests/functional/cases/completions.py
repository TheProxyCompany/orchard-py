import httpx
import pytest

from tests.functional.cases._timeout import HTTP_TIMEOUT_S
from tests.functional.cases._token_budget import semantic_token_limit

pytestmark = pytest.mark.asyncio


async def test_non_streaming_text_completion(live_server, text_model_id):
    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT_S) as client:
        response = await client.post(
            f"{live_server}/v1/completions",
            json={
                "model": text_model_id,
                "prompt": "Say hello in one short sentence.",
                "apply_chat_template": True,
                "max_completion_tokens": semantic_token_limit(text_model_id, 64),
                "temperature": 0.0,
            },
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["object"] == "text_completion"
    (choice,) = body["choices"]
    assert choice["text"].strip()
    assert choice["finish_reason"] in ("stop", "length")
    usage = body["usage"]
    assert usage["input_tokens"] > 0
    assert usage["output_tokens"] > 0
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"]
