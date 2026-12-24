import asyncio
from concurrent.futures import ThreadPoolExecutor
import uuid

import pytest

from omni_flow.control_flow_rust import (
    compute_observability as obs,
    timeline as tl,
)
from omni_flow.control_flow_rust.timeline.context import set_current_span, reset_current_span


@pytest.fixture
def capture(monkeypatch):
    monkeypatch.setattr(tl.config, "_ENABLED", False)
    before = tl.get_recorder()
    rec = tl.TimelineRecorder("compute")
    tl.set_recorder(rec)
    rec.begin_profile_session("one")
    token = set_current_span(tl.SpanKey("g", "compute", "forward", "a", session_id="s"))
    try:
        yield rec
    finally:
        reset_current_span(token)
        for session in list(rec._sessions):
            rec.end_profile_session(session)
        rec.stop()
        tl.set_recorder(before)


def test_disabled_creates_no_context_wrapper_or_uuid(monkeypatch):
    monkeypatch.setattr(tl.config, "_ENABLED", False)

    def forbidden(*args, **kwargs):
        pytest.fail("disabled observation work")

    monkeypatch.setattr(tl, "get_current_span", forbidden)
    monkeypatch.setattr(tl, "get_recorder", forbidden)
    monkeypatch.setattr(obs.uuid, "uuid4", forbidden)
    fn = lambda: 42
    assert not obs.enabled()
    assert obs.capture() == ()
    assert obs.bind(fn, "off") is fn


def test_existing_worker_gets_context_and_cleans_up_on_error(capture):
    parent = tl.get_current_span()

    def fail():
        assert tl.get_current_span().session_id == "s"
        raise ValueError("business")

    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(tl.get_current_span).result() is None
        with pytest.raises(ValueError, match="business"):
            pool.submit(obs.bind(fail, "encode")).result()
        assert pool.submit(tl.get_current_span).result() is None
    assert tl.get_current_span() == parent
    trace = capture.request_trace("s:g")
    assert len(trace["spans"]) == 1
    assert [e["tag"] for e in trace["spans"][0]["events"]] == [
        "_start",
        "error",
        "_end",
    ]
    assert not capture._active


def test_shared_batch_records_once_with_all_request_links(capture):
    one = obs.capture()
    token = set_current_span(
        tl.SpanKey("g2", "compute", "forward", "b", session_id="s2")
    )
    try:
        two = obs.capture()
    finally:
        reset_current_span(token)
    with ThreadPoolExecutor(1) as pool:
        assert (
            pool.submit(
                obs.bind(lambda: 5, "batch", obs.merge([one, two, one]))
            ).result()
            == 5
        )
    summaries = capture.request_trace_summaries()
    assert len(summaries) == 1 and summaries[0]["session_id"] == "__compute_batch__"
    spans = capture.request_trace(summaries[0]["trace_id"])["spans"]
    assert len(spans) == 1
    attrs = spans[0]["events"][0]["attrs"]
    assert attrs["shared_work"] and len(attrs["request_links"]) == 2


def test_queued_and_running_work_cannot_join_new_capture(capture):
    callback = obs.bind(lambda: tl.get_current_span(), "queued")
    with obs.scope(obs.capture(), "running"):
        capture.end_profile_session("one")
        capture.begin_profile_session("two")
        assert callback() is None
    assert not capture._active
    assert not capture.request_trace_summaries()




def test_audio_scheduler_carries_caller_links(capture):
    from omni_flow.compute_flow.decoder.audio_decoder.scheduler import (
        StreamingMicroBatchScheduler,
    )
    from omni_flow.compute_flow.decoder.audio_decoder.types import StreamKey

    worker = StreamingMicroBatchScheduler(
        lambda items: [tl.get_current_span().session_id for _ in items], max_wait_ms=1
    )
    try:
        result = worker.submit(
            stream_key=StreamKey("s", "r", "g", "decoder", "epoch"),
            batch_key="x",
            payload=1,
        )
        assert result.result(timeout=2) == "s"
    finally:
        worker.close()
    assert (
        capture.request_trace("s:g")["spans"][0]["span_key"]["node"]
        == "compute/audio_decoder/batch"
    )


def test_diffusion_rendezvous_carries_caller_links(capture):
    from omni_flow.compute_flow.diffusion.runtime.rendezvous import (
        BoundedBatchRendezvous,
    )

    worker = BoundedBatchRendezvous(
        lambda items: tuple(tl.get_current_span().session_id for _ in items),
        max_rows=1,
        max_total_tokens=1,
        wait_ms=0,
    )
    try:
        assert (
            worker.submit(row_key="row", compatibility="x", current_tokens=1, value=42)
            == "s"
        )
    finally:
        worker.close()
    assert (
        capture.request_trace("s:g")["spans"][0]["span_key"]["node"]
        == "compute/diffusion/rendezvous"
    )


def test_dynamic_batch_propagates_links_into_encoder_style_executor(capture):
    from omni_flow.control_flow_rust.support.batching import DynamicBatchingManager
    from omni_flow.control_flow_rust.protocol.ids import RequestKey

    async def run():
        with ThreadPoolExecutor(1) as pool:

            async def forward(batch):
                seen = await asyncio.get_running_loop().run_in_executor(
                    pool,
                    obs.bind(lambda: tl.get_current_span().session_id, "encoder_hook"),
                )
                return {key: {"session": seen} for key in batch}

            manager = DynamicBatchingManager(
                "encoder",
                forward,
                max_batch_size=2,
                max_wait_ms=20,
                loop=asyncio.get_running_loop(),
            )
            try:
                one = manager.enqueue_request(
                    RequestKey("s", "g"), None, {}, asyncio.get_running_loop()
                )
                token = set_current_span(
                    tl.SpanKey("g2", "compute", "forward", "b", session_id="s2")
                )
                try:
                    two = manager.enqueue_request(
                        RequestKey("s2", "g2"), None, {}, asyncio.get_running_loop()
                    )
                finally:
                    reset_current_span(token)
                assert await asyncio.wait_for(asyncio.gather(one, two), 2) == [
                    {"session": "__compute_batch__"},
                    {"session": "__compute_batch__"},
                ]
            finally:
                manager.stop()
                await asyncio.sleep(0.02)

    asyncio.run(run())
    spans = [
        span
        for summary in capture.request_trace_summaries()
        for span in capture.request_trace(summary["trace_id"])["spans"]
    ]
    assert {span["span_key"]["node"] for span in spans} == {
        "compute/dynamic_batch/encoder",
        "compute/encoder_hook",
    }
    assert all(len(span["events"][0]["attrs"]["request_links"]) == 2 for span in spans)


def test_vision_pipeline_preserves_context_in_all_three_workers(capture):
    from omni_flow.compute_flow.encoder.vision_encoder.pipeline import (
        VisionPipeline,
        VisionBatchMember,
    )

    async def run():
        pipeline = VisionPipeline("vision", prepare_workers=1, prepare_capacity=1)

        def check(*args):
            assert tl.get_current_span().session_id == "s"
            return 42

        try:
            member = await pipeline.prepare(VisionBatchMember("image", {}, None), check)
            assert (
                await pipeline.forward([member.prepared], check, lambda exc: None) == 42
            )
            assert await pipeline.publish(check) == 42
        finally:
            pipeline.prepare_executor.shutdown(wait=True)
            pipeline.forward_executor.shutdown(wait=True)
            pipeline.publish_executor.shutdown(wait=True)

    asyncio.run(run())
    spans = capture.request_trace("s:g")["spans"]
    assert {span["span_key"]["node"] for span in spans} == {
        "compute/vision_encoder/prepare",
        "compute/vision_encoder/forward",
        "compute/vision_encoder/publish",
    }
