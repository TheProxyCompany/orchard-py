from orchard.formatter.formatter import ChatFormatter


def test_deepseek_v41_transitions():
    formatter = ChatFormatter.from_config('.', {'model_type': 'deepseek_v41_text'})
    turns = [{'role': 'user', 'content': 'abc'}]
    for thinking, suffix in [(True, '<think>'), (False, '</think>')]:
        text = formatter.apply_template(turns, reasoning=thinking, reasoning_effort='xhigh')
        assert text.endswith(f'<｜User｜>abc<｜Assistant｜>{suffix}')
        assert ('Reasoning Effort: 75' in text) == thinking
    assert formatter.apply_template([dict(turns[0], task='query')]).endswith('<｜query｜>')
    turns.append({'role': 'assistant', 'content': 'answer', 'wo_eos': True})
    assert formatter.apply_template(turns).endswith('answer')
