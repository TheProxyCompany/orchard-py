import json
import os
from pathlib import Path

import pytest

from orchard.engine.inference_engine import InferenceEngine
from tests.helpers import drain_stream


@pytest.mark.asyncio
async def test_scripted_ergo_stream():
    path = os.getenv("ORCHARD_ERGO_STREAM_FIXTURE")
    if not path:
        pytest.skip(
            "Set ORCHARD_ERGO_STREAM_FIXTURE to generate_stream_fixture.py output"
        )
    assert Path(path).is_dir()
    tool = {
        "type": "function",
        "name": "echo",
        "description": "Return the given value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    }
    with InferenceEngine(load_models=[path]) as engine:
        client = engine.client()
        stream = await client.aresponses(
            path,
            input="Hello",
            core_tools=[tool],
            reasoning={"effort": "medium"},
            temperature=0,
            stream=True,
            stream_tokens=True,
            deterministic=True,
            max_output_tokens=20,
            prefix_cache=False,
        )
        result = await drain_stream(stream)
        assert result["order"][-2:] == ["response.completed", "done"]
        observed = {key: result[key] for key in ("reasoning", "content", "generated")}
        observed["token_ids"] = result["output_token_ids"]
        observed["calls"] = [
            {"name": call.name, "arguments": json.loads(call.arguments)}
            for call in result["function_calls"]
        ]
        assert observed == json.loads(
            (
                Path(__file__).parent / "golden/data/ergo/scripted_stream.json"
            ).read_text()
        )
