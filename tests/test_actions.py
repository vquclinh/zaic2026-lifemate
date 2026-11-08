from lifemate.agent.actions import canonical_call, parse_action


def test_plain_call():
    a = parse_action('{"name": "sms.send", "arguments": {"content": "hi"}}')
    assert a.kind == "call" and a.name == "sms.send" and a.arguments == {"content": "hi"}


def test_stop_and_empty():
    assert parse_action('{"name": "stop", "arguments": {}}').kind == "stop"
    assert parse_action("   ").kind == "stop"


def test_internal_and_wrappers():
    a = parse_action('<think>x</think><tool_call>{"name": "local.calc", "arguments": {"expression": "1+2"}}</tool_call>')
    assert a.kind == "internal" and a.arguments["expression"] == "1+2"


def test_arguments_as_string_and_invalid():
    assert parse_action('{"name": "a.b", "arguments": "{\\"x\\": 1}"}').arguments == {"x": 1}
    assert parse_action("no json here").kind == "invalid"
    assert parse_action('{"arguments": {}}').kind == "invalid"
    assert parse_action('{"name": "a.b", "arguments": [1]}').kind == "invalid"


def test_braces_inside_strings():
    a = parse_action('text {"name": "notes.create", "arguments": {"content": "a } b {"}} tail')
    assert a.arguments["content"] == "a } b {"


def test_canonical_call_is_order_free():
    assert canonical_call({"name": "x", "arguments": {"a": 1, "b": 2}}) == \
        canonical_call({"name": "x", "arguments": {"b": 2, "a": 1}})
