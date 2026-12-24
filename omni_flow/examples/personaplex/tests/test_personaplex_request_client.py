from __future__ import annotations

import base64
import json
import wave
from pathlib import Path

import numpy as np
import pytest

from omni_flow.examples.personaplex import request
from omni_flow.examples.personaplex.request import FRAME_SAMPLES, SAMPLE_RATE, print_timing
from omni_flow.ci.benchmark.test_native_websocket import websocket_endpoint

SHARED_AUDIO = Path(__file__).parents[2] / "longcat_next" / "assets"

def _write_pcm16_wav(
    path: Path, *, sample_rate: int, channels: int, frame_count: int
) -> None:
    values = np.linspace(
        -8192,
        8192,
        max(0, frame_count * channels),
        dtype=np.int16,
    )
    with wave.open(str(path), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(values.astype("<i2", copy=False).tobytes())


def test_load_input_decodes_real_ieee_float_asset_as_protocol_pcm():
    pcm = request.load_input(
        SHARED_AUDIO / "aud_qa.wav",
        input_format="wav",
        strict_sample_rate=True,
    )

    assert pcm.dtype == np.float32
    assert pcm.ndim == 1
    assert pcm.flags.c_contiguous
    assert pcm.size == 285_120
    assert np.isfinite(pcm).all()
    assert np.any(pcm != 0)


def test_load_input_downmixes_multichannel_wav(tmp_path):
    path = tmp_path / "stereo.wav"
    _write_pcm16_wav(path, sample_rate=SAMPLE_RATE, channels=2, frame_count=32)

    pcm = request.load_input(path, input_format="wav", strict_sample_rate=True)
    assert pcm.shape == (32,)
    assert pcm.dtype == np.float32
    assert pcm.flags.c_contiguous
    assert np.isfinite(pcm).all()


def test_load_input_strict_rate_rejects_and_default_resamples(tmp_path):
    path = tmp_path / "16khz.wav"
    _write_pcm16_wav(path, sample_rate=16_000, channels=1, frame_count=160)

    with pytest.raises(ValueError, match="must be 24000 Hz; got 16000 Hz"):
        request.load_input(path, input_format="wav", strict_sample_rate=True)

    pcm = request.load_input(path, input_format="wav", strict_sample_rate=False)
    assert pcm.dtype == np.float32
    assert pcm.flags.c_contiguous
    assert pcm.size == 240


def test_load_input_rejects_empty_wav_and_raw_audio(tmp_path):
    wav_path = tmp_path / "empty.wav"
    _write_pcm16_wav(wav_path, sample_rate=SAMPLE_RATE, channels=1, frame_count=0)
    raw_path = tmp_path / "empty.f32le"
    raw_path.touch()

    with pytest.raises(ValueError, match="empty|no audio"):
        request.load_input(wav_path, input_format="wav", strict_sample_rate=True)
    with pytest.raises(ValueError, match="input audio is empty"):
        request.load_input(raw_path, input_format="f32le", strict_sample_rate=True)


def test_print_timing_reports_duplex_milestones_and_rtf(capsys):
    print_timing(
        {
            "request_started": 10.0,
            "connected": 10.01,
            "hello": 10.02,
            "first_text": 10.10,
            "first_audio": 10.20,
            "committed": 11.0,
            "flush_done": 12.5,
            "request_finished": 12.5,
            "frames_done": 12,
            "frames_sent": 11,
        },
        input_seconds=1.0,
    )
    output = capsys.readouterr().err
    assert "first_text=100.0ms" in output
    assert "post_commit_drain=1500.0ms" in output
    assert "rtf=2.50x" in output
    assert "graph_frames=12 input_frames=11" in output


def test_post_flush_grace_is_optional_and_configurable():
    defaults = request.parse_args(["--input", "mock.wav"])
    configured = request.parse_args(
        ["--input", "mock.wav", "--post-flush-grace", "0.75"]
    )

    assert defaults.post_flush_grace == 0.25
    assert configured.post_flush_grace == 0.75


def test_output_text_reference_requires_nonempty_text_contract():
    with pytest.raises(SystemExit):
        request.parse_args(["--input", "mock.wav", "--reference-from-output-text"])

    configured = request.parse_args(
        [
            "--input",
            "mock.wav",
            "--require-text",
            "--reference-from-output-text",
        ]
    )

    assert configured.reference_from_output_text is True
    assert configured.reference is None


def test_native_cli_writes_observed_duplex_metrics_and_audio(tmp_path, websocket_endpoint):
    url,calls=websocket_endpoint
    source=tmp_path/"input.wav"
    _write_pcm16_wav(source,sample_rate=SAMPLE_RATE,channels=1,frame_count=FRAME_SAMPLES*2)
    destination=tmp_path/"reply.wav"
    result_path=tmp_path/"metrics.json"
    assert request.main(["--input",str(source),"--output",str(destination),"--result-json",str(result_path),
        "--url",url,"--tail-seconds","0","--no-pace","--post-flush-grace","0.01","--require-text"])==0
    payload=json.loads(result_path.read_text())
    assert payload["passed"] and payload["error"] is None
    assert payload["timing_identity"]=="rust-client-send-to-drain-v1"
    metrics=payload["metrics"]
    assert metrics["output_audio_frames"]==2
    assert metrics["output_audio_samples"]==FRAME_SAMPLES*2
    assert metrics["text_length_chars"]==10
    assert metrics["e2e_ms"]>=metrics["ttfa_ms"]>=0
    assert payload["audio_timing"]["chunk_count"]==2
    assert destination.is_file() and not list(tmp_path.glob(".metrics.json.*.tmp"))
    assert sum(frame["type"]=="input_audio_buffer.commit" for _,frame in calls)==1


def test_native_offline_audio_intervals_ignore_frame_done(tmp_path):
    from omni_flow.examples.personaplex.native_benchmark import prepare
    source=tmp_path/"input.wav"
    _write_pcm16_wav(source,sample_rate=SAMPLE_RATE,channels=1,frame_count=FRAME_SAMPLES)
    prepared=prepare({"argv":["python","request.py","--input",str(source),"--output",str(tmp_path/"reply.wav"),"--tail-seconds","0"]},1,0,directory=tmp_path/"native")
    def event(at,value):
        return {"observed_ns":100_000_000_000+at*1_000_000,"data_base64":base64.b64encode(json.dumps(value).encode()).decode()}
    def audio(size):
        return dict(type="response.audio.delta",format="pcm_f32le",sample_rate=SAMPLE_RATE,
            audio=base64.b64encode(np.zeros(size,dtype="<f4").tobytes()).decode())
    row=dict(id="0",lane=0,start_ns=100_000_000_000,drained_ns=100_600_000_000,error=None,
        protocol_metadata={"native-input-frames":"1","native-commit-ns":"100550000000"},events=[
            event(100,dict(type="response.text.delta",text="hello")),event(200,audio(0)),event(300,audio(2400)),
            event(350,dict(type="response.frame.done",operation="frame")),event(500,audio(4800)),
            event(550,dict(type="response.frame.done",operation="frame")),event(600,dict(type="response.frame.done",operation="flush"))])
    value=prepared.evaluate(row,tmp_path)
    assert value["metrics"]["ttfa_ms"]==pytest.approx(300)
    assert value["audio_timing"]["audio_request_mean_gap_ms"]==pytest.approx(200)
    assert value["audio_timing"]["playback_stall_total_ms"]==pytest.approx(100)
    assert value["metrics"]["graph_frames_done"]==3
    assert value["audio_timing"]["chunk_count"]==2


@pytest.fixture
def protocol_endpoint():
    import asyncio
    import threading
    from aiohttp import web, WSMsgType
    loop=asyncio.new_event_loop()
    ready=threading.Event()
    port=[]
    calls=[]
    pcm=base64.b64encode(np.zeros(240,dtype="<f4").tobytes()).decode()
    async def handler(incoming):
        ws=web.WebSocketResponse()
        await ws.prepare(incoming)
        mode=incoming.query.get("mode")
        await ws.send_json(dict(type="session.created",sample_rate=SAMPLE_RATE,frame_samples=FRAME_SAMPLES))
        async for message in ws:
            if message.type!=WSMsgType.TEXT: break
            frame=json.loads(message.data)
            calls.append(frame)
            if frame["type"]=="session.update":
                await ws.send_json(dict(type="session.updated"))
            elif frame["type"]=="input_audio_buffer.append":
                if mode=="unknown-before": await ws.send_json(dict(type="response.future.delta"));continue
                if mode=="invalid-operation": await ws.send_json(dict(type="response.frame.done",operation="future"));continue
                if mode!="audio-only": await ws.send_json(dict(type="response.text.delta",text="hello"))
                await ws.send_json(dict(type="response.audio.delta",format="pcm_f32le",sample_rate=SAMPLE_RATE,audio=pcm))
                await ws.send_json(dict(type="response.frame.done",operation="frame"))
            elif frame["type"]=="input_audio_buffer.commit":
                await ws.send_json(dict(type="response.frame.done",operation="flush"))
                if mode=="late-error": await ws.send_json(dict(type="error",message="late graph failure"))
                if mode=="late-unknown": await ws.send_json(dict(type="response.future.done"))
                if mode=="legal-late":
                    await ws.send_json(dict(type="session.updated"))
                    await ws.send_json(dict(type="response.text.delta",text="late"))
                    await ws.send_json(dict(type="response.audio.delta",format="pcm_f32le",sample_rate=SAMPLE_RATE,audio=pcm))
                    await ws.send_json(dict(type="response.frame.done",operation="reset"))
        return ws
    async def setup():
        app=web.Application();app.router.add_get("/realtime",handler)
        runner=web.AppRunner(app);await runner.setup()
        site=web.TCPSite(runner,"127.0.0.1",0);await site.start()
        port.append(site._server.sockets[0].getsockname()[1]);ready.set()
        return runner
    holder=[]
    def serve():
        asyncio.set_event_loop(loop)
        holder.append(loop.run_until_complete(setup()))
        loop.run_forever()
        loop.run_until_complete(holder[0].cleanup());loop.close()
    thread=threading.Thread(target=serve);thread.start();assert ready.wait(5)
    try: yield f"ws://127.0.0.1:{port[0]}/realtime",calls
    finally:
        loop.call_soon_threadsafe(loop.stop);thread.join(5);assert not thread.is_alive()


@pytest.mark.parametrize("mode,passed,error",[
    ("open-after-flush",True,None),("legal-late",True,None),
    ("unknown-before",False,"unexpected duplex event"),
    ("invalid-operation",False,"invalid frame completion operation"),
    ("late-error",False,"late graph failure"),("late-unknown",False,"unexpected duplex event"),
    ("audio-only",False,"missing effective duplex audio/text output"),
])
def test_native_protocol_and_post_flush_validation(tmp_path,protocol_endpoint,mode,passed,error):
    url,calls=protocol_endpoint
    source=tmp_path/"input.wav"
    _write_pcm16_wav(source,sample_rate=SAMPLE_RATE,channels=1,frame_count=FRAME_SAMPLES)
    result_path=tmp_path/"metrics.json"
    output=tmp_path/"reply.wav"
    code=request.main(["--input",str(source),"--output",str(output),"--result-json",str(result_path),
        "--url",url+"?mode="+mode,"--tail-seconds","0","--no-pace","--post-flush-grace","0.03","--require-text"])
    result=json.loads(result_path.read_text())
    assert code==(0 if passed else 1)
    assert result["passed"] is passed
    assert output.exists() is passed
    assert not list(tmp_path.glob(".metrics.json.*.tmp"))
    if error: assert error in result["error"]
    if mode=="legal-late":
        assert result["text"]=="hellolate" and result["metrics"]["output_audio_frames"]==2
