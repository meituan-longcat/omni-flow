"""Exercise the actual public OpenAI SSE action protocol."""
import json
import pytest
from omni_flow.compute_flow.entry.stream_protocol import StreamProtocolError
from omni_flow.compute_flow.llm.vla.client import parse_action_response_stream

DONE = b'data: [DONE]\n\n'
ACTION = {'actions': [[0.1, 0.2]], 'model': 'smolvla'}


def action(value):
    return ('data: ' + json.dumps({'choices': [{'delta': {'content': [
        {'type': 'action', 'action': value}]}}]}) + '\n\n').encode()


def test_complete_action_stream():
    assert parse_action_response_stream([b': heartbeat', b'\n', action(ACTION), DONE]) == [ACTION]


@pytest.mark.parametrize(('lines', 'match'), [
    ([], 'empty'), ([DONE], 'no action_response'),
    ([action(ACTION)], 'without'),
    ([action(ACTION), DONE, DONE], 'must terminate'),
    ([DONE, action(ACTION)], 'must terminate'),
    ([b'data: {"error": {"message": "decoder failed"}}', DONE], 'decoder failed'),
    ([b'data: []', DONE], 'object'),
    ([b'data: not-json', DONE], 'invalid action_response'),
    ([b'\xff', DONE], 'invalid action_response'),
])
def test_stream_fails_closed(lines, match):
    with pytest.raises(StreamProtocolError, match=match):
        parse_action_response_stream(lines)


@pytest.mark.parametrize('payload', ['not-json', '[]', 'null', '{}'])
def test_invalid_action_object(payload):
    with pytest.raises(StreamProtocolError, match='invalid action_response'):
        parse_action_response_stream([action(payload), DONE])


def test_normalized_actions_rejected():
    with pytest.raises(StreamProtocolError, match='physical, unnormalized'):
        parse_action_response_stream([action(dict(ACTION, normalized=True)), DONE])
