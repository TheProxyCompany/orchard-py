import json

from orchard.formatter import ChatFormatter


def test_released_prompts_and_replayed_tokens():
    formatter = ChatFormatter.from_config(".", {"model_type": "ergo"})
    cases = json.loads((formatter.profile_dir / "tests/chat_format.json").read_text())
    assert len(cases) == 13
    for case in cases:
        messages, tools, thinking = case["messages"], case["tools"], case["thinking"]
        prompt = formatter.apply_template(
            messages,
            tools=tools,
            reasoning=thinking,
            continue_final_message=case["continuation"],
        )
        assert prompt == case["rendered"], case["name"]
        assert (case["hub_ids"] != case["transformers_ids"]) == (tools is not None)
        if not case["continuation"]:
            replay = {
                "role": "agent",
                "generated": "sampled",
                "generated_thinking": thinking,
            }
            continued = formatter.apply_template(
                [*messages, replay], tools=tools, reasoning=not thinking
            )
            assert continued.startswith(prompt + "sampled<ctrl100>"), case["name"]


def test_replayed_reasoning_survives_later_turns():
    formatter = ChatFormatter.from_config(".", {"model_type": "ergo"})
    history = [{"role": "user", "content": "first"}]
    previous = ""
    for thinking, generated in [
        (True, "notes<ctrl2>one"),
        (False, "two"),
        (True, "more<ctrl2>three"),
    ]:
        prompt = formatter.apply_template(history, reasoning=thinking)
        assert prompt.startswith(previous)
        previous = prompt + generated + "<ctrl100>"
        history.extend(
            [
                {
                    "role": "agent",
                    "generated": generated,
                    "generated_thinking": thinking,
                },
                {"role": "user", "content": "next"},
            ]
        )
    assert formatter.apply_template(history, reasoning=False).startswith(previous)
