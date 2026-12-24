"""Generated-video Entry stream consumer contract."""

import base64
import io
import json

from .. import video_stream_client
from ..video_stream_client import run_video_request


def test_client_validates_completion_and_persists_ordered_segments(monkeypatch, tmp_path):
    segment = {"type": "segment", "generation_id": "video", "sequence_no": 0,
               "frame_start": 0, "frame_count": 4,
               "data": base64.b64encode(b"segment").decode()}
    completed = {"type": "completed", "generation_id": "video", "frame_count": 4}
    def event(value):
        return {"choices": [{"delta": {"content": [{"type": "omni_event", "name": "video_event", "data": value}]}}]}
    frames = [event(segment), event(completed)]
    calls = []

    def open_response(url, payload, timeout):
        calls.append(payload)
        return io.BytesIO(b"".join(("data: " + json.dumps(frame) + "\n\n").encode() for frame in frames) + b"data: [DONE]\n\n")

    monkeypatch.setattr(video_stream_client, "open_response", open_response)
    run_video_request(url="http://entry/v1/chat/completions", model="lingbot", graph_name="stream", video_request={"prompt": "x"},
                      generation_id="video", session_id="session", output_dir=tmp_path,
                      num_frames=4)
    output = tmp_path / "video"
    assert (output / "000000.mp4").read_bytes() == b"segment"
    assert len((output / "events.jsonl").read_text().splitlines()) == 2
    assert len(calls) == 1 and calls[0]["graph_name"] == "stream"
    assert calls[0]["model"] == "lingbot"


def _event(value):
    return b'data: '+json.dumps({'choices': [{'delta': {'content': [
        {'type': 'omni_event', 'name': 'video_event', 'data': value}]}}]}).encode()+b'\n\n'


def test_native_video_segments_are_written_before_stream_completion(tmp_path, monkeypatch):
    import threading
    from omni_flow.ci.benchmark.test_http_native import endpoint
    class Gate(threading.Event):
        released_by_renderer = False
        def wait(self, timeout=None):
            self.released_by_renderer = super().wait(timeout)
            return self.released_by_renderer
    released = Gate()
    segment = dict(type='segment', generation_id='video', sequence_no=0, frame_start=0,
                   frame_count=2, data=base64.b64encode(b'first-segment').decode())
    second = dict(segment, sequence_no=1, frame_start=2, data=base64.b64encode(b'second-segment').decode())
    completed = dict(type='completed', generation_id='video', frame_count=4)
    body = _event(segment)+_event(second)+_event(completed)+b'data: [DONE]\n\n'
    real_write = type(tmp_path).write_bytes
    def write_segment(path, data):
        value = real_write(path, data)
        if path.name == '000000.mp4': released.set()
        return value
    monkeypatch.setattr(type(tmp_path), 'write_bytes', write_segment)
    with endpoint(body, hold=released) as (url, seen):
        run_video_request(url=url, model='fixture', graph_name='stream', video_request={'prompt': 'x'},
            generation_id='video', session_id='session', output_dir=tmp_path, num_frames=4)
    assert released.released_by_renderer
    output = tmp_path/'video'
    assert (output/'000000.mp4').read_bytes() == b'first-segment'
    assert (output/'000001.mp4').read_bytes() == b'second-segment'
    events = [json.loads(line) for line in (output/'events.jsonl').read_text().splitlines()]
    assert [event['type'] for event in events] == ['segment', 'segment', 'completed']
    assert all('data' not in event for event in events)
    assert seen[0]['metadata'] == {'session_id': 'session'}


import pytest


@pytest.mark.parametrize('failure', ['identity', 'sequence', 'frames', 'no-completed', 'base64', 'no-done'])
def test_native_video_stream_rejects_invalid_segment_or_terminal_contract(tmp_path, failure):
    from omni_flow.ci.benchmark.test_http_native import endpoint
    segment = dict(type='segment', generation_id='video', sequence_no=0, frame_start=0,
                   frame_count=4, data=base64.b64encode(b'segment').decode())
    completed = dict(type='completed', generation_id='video', frame_count=4)
    if failure == 'identity': segment['generation_id'] = 'foreign'
    if failure == 'sequence': segment['sequence_no'] = 1
    if failure == 'frames': completed['frame_count'] = 5
    if failure == 'base64': segment['data'] = '!not-base64'
    body = _event(segment)
    if failure != 'no-completed': body += _event(completed)
    if failure != 'no-done': body += b'data: [DONE]\n\n'
    with endpoint(body) as (url, _):
        with pytest.raises((RuntimeError, ValueError)):
            run_video_request(url=url, model='fixture', graph_name='stream', video_request={},
                generation_id='video', session_id='session', output_dir=tmp_path, num_frames=4)
