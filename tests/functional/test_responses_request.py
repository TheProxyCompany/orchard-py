from orchard.server.models.responses.request import (
    InputFunctionCall,
    InputFunctionCallOutput,
    InputMessageItem,
    ResponseRequest,
)


def _call(call_id: str, name: str, arguments: str = "{}") -> InputFunctionCall:
    return InputFunctionCall(call_id=call_id, name=name, arguments=arguments)


def test_parallel_function_calls_share_one_assistant_turn() -> None:
    request = ResponseRequest(
        model="test-model",
        input=[
            InputMessageItem(role="user", content="Compare both."),
            _call("call_1", "maps_search", '{"query": "a"}'),
            _call("call_2", "maps_search", '{"query": "b"}'),
            InputFunctionCallOutput(call_id="call_1", output='{"ok": true}'),
            InputFunctionCallOutput(call_id="call_2", output='{"ok": true}'),
        ],
    )

    messages = request.get_message_items()

    roles = [message.role for message in messages]
    assert roles == ["user", "assistant", "tool", "tool"]

    assistant = messages[1]
    assert assistant.content == ""
    assert assistant.tool_calls is not None
    assert [call.id for call in assistant.tool_calls] == ["call_1", "call_2"]
    assert [call.function.name for call in assistant.tool_calls] == [
        "maps_search",
        "maps_search",
    ]
    assert [call.function.arguments for call in assistant.tool_calls] == [
        '{"query": "a"}',
        '{"query": "b"}',
    ]
    assert [message.tool_call_id for message in messages[2:]] == ["call_1", "call_2"]


def test_separate_turns_stay_separate_assistant_messages() -> None:
    request = ResponseRequest(
        model="test-model",
        input=[
            InputMessageItem(role="user", content="Go."),
            _call("call_1", "first_tool"),
            InputFunctionCallOutput(call_id="call_1", output="one"),
            _call("call_2", "second_tool"),
            InputFunctionCallOutput(call_id="call_2", output="two"),
        ],
    )

    messages = request.get_message_items()

    assistant_messages = [message for message in messages if message.role == "assistant"]
    assert len(assistant_messages) == 2
    assert [call.id for call in assistant_messages[0].tool_calls or []] == ["call_1"]
    assert [call.id for call in assistant_messages[1].tool_calls or []] == ["call_2"]


def test_single_function_call_maps_to_one_assistant_message() -> None:
    request = ResponseRequest(
        model="test-model",
        input=[
            InputMessageItem(role="user", content="hello"),
            _call("call_1", "only_tool"),
            InputFunctionCallOutput(call_id="call_1", output="ok"),
        ],
    )

    messages = request.get_message_items()

    assert [message.role for message in messages] == ["user", "assistant", "tool"]
    tool_calls = messages[1].tool_calls or []
    assert len(tool_calls) == 1
    assert tool_calls[0].id == "call_1"
    assert tool_calls[0].function.name == "only_tool"
