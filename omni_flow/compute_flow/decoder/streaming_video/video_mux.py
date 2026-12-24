"""Graph-native generated-video mux with downstream-complete credit feedback."""

import json
from time import time_ns

from omni_flow.compute_flow.utils.graph_io import (
    parse_json_value, publish_role_outputs_async, request_key_from_meta, resolve_role_inputs_async,
)
from omni_flow.compute_flow.utils.streaming_role import StreamingRoleBase
from omni_flow.compute_flow.utils.stream_worker import StreamCancelled
from omni_flow.utils.native_runtime.calls import invoke_business
from omni_flow.utils.native_runtime.callbacks import close_async_iterator

from .video import VideoSegmentEncoder


class StreamingVideoMuxRole(StreamingRoleBase):
    """Encode decoded RGB frames and acknowledge a committed chunk last."""

    _initialize = StreamingRoleBase._initialize_streaming
    cancel_mux = StreamingRoleBase._cancel_stream

    def __init__(self, name, graph_path, config, **kwargs):
        super().__init__(name=name, graph_path=graph_path, config=config, **kwargs)
        self._initialize()
        self.start()

    async def mux(self, meta, input_params):
        import omni_flow_data_flow_v2_native as native
        key = request_key_from_meta(meta)
        token = self.aborts.begin(key)
        try:
            values = await resolve_role_inputs_async(self, input_params)
            event = parse_json_value(values["frame_metadata"], "frame_metadata")
            async with self.slots:
                def check():
                    if token.requested:
                        raise StreamCancelled("stream cancelled")
                def produce():
                    check()
                    result = dict(event)
                    if result["type"] == "segment":
                        result.update(VideoSegmentEncoder(result["fps"]).encode_rgb(values["video_frames"]))
                    elif values["video_frames"].shape[0] != 0:
                        raise ValueError("control packet must not contain pixels")
                    elapsed_ms = max(0., (time_ns() - result.pop("started_ns")) / 1e6)
                    result["elapsed_ms"] = elapsed_ms
                    if result["type"] == "segment" and result["sequence_no"] == 0:
                        result["first_segment_ms"] = elapsed_ms
                    ack = result.pop("ack_chunk", None)
                    check()
                    yield {"video_event": json.dumps(result)}
                    if ack is not None:
                        check()
                        yield {"decoder_ack": json.dumps({
                            "generation_id": result["generation_id"], "chunk_index": ack,
                        })}

                stream = await invoke_business(native, produce, stream=True)
                try:
                    async for result in stream:
                        yield await publish_role_outputs_async(self, meta, result)
                finally:
                    await close_async_iterator(stream, native=native)
        finally:
            self.aborts.finish(key, token)
