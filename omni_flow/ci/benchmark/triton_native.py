"""Offline Triton protobuf adapter for the shared native load generator.

The Python Triton package is used ONLY as a wire-schema/tensor codec. No gRPC
channel, callback, thread, queue, deadline or stream lifetime is created here.
"""
from __future__ import annotations
import base64
import struct
from omni_flow.compute_flow.entry.stream_protocol import TimedTokenAccumulator


def request_spec(url, model_name, inputs, outputs, request_id, *, send_time_inputs=()):
    from tritonclient.grpc import service_pb2
    request = service_pb2.ModelInferRequest(model_name=model_name, id=request_id)
    raw_indices={}
    for value in inputs:
        request.inputs.append(value._get_tensor())
        raw = value._get_content()
        if raw is not None:
            raw_indices[value.name()]=len(request.raw_input_contents)
            request.raw_input_contents.append(raw)
    for value in outputs:
        request.outputs.append(value._get_tensor())
    raw = request.SerializeToString()
    offsets=[]
    if send_time_inputs:
        positions=_protobuf_bytes_positions(raw,service_pb2.ModelInferRequest.DESCRIPTOR.fields_by_name['raw_input_contents'].number)
        tensors={tensor.name:tensor for tensor in request.inputs}
        for name in send_time_inputs:
            tensor=tensors.get(name)
            if tensor is None or tensor.datatype!='UINT64' or list(tensor.shape)!=[1,1] or name not in raw_indices:
                raise ValueError('send-time input must be one raw UINT64 scalar')
            offset,size=positions[raw_indices[name]]
            if size!=8: raise ValueError('send-time scalar must occupy eight bytes')
            offsets.append(5+offset)

    return dict(url="http://" + url + "/inference.GRPCInferenceService/ModelStreamInfer",
                body=b"\0" + struct.pack(">I", len(raw)) + raw, framing="grpc", terminal="finish",
                terminal_alternatives=["stop", "length"],
                headers={"content-type": "application/grpc", "te": "trailers"},send_time_unix_ms_offsets=offsets)


def _protobuf_bytes_positions(payload,field_number):
    """Locate declared protobuf bytes fields without searching for byte values."""
    index=0
    output=[]
    def varint():
        nonlocal index
        value=0
        for shift in range(0,70,7):
            byte=payload[index];index+=1
            value|=(byte&127)<<shift
            if not byte&128:return value
        raise ValueError('invalid protobuf varint')
    while index<len(payload):
        tag=varint();wire=tag&7
        if wire==0:varint();continue
        if wire==1:size=8
        elif wire==5:size=4
        elif wire==2:size=varint()
        else:raise ValueError('unsupported protobuf wire type')
        if tag>>3==field_number:
            if wire!=2:raise ValueError('expected bytes field')
            output.append((index,size))
        index+=size
    if index!=len(payload):raise ValueError('truncated protobuf payload')
    return output


def token_result(row, *, output_name="output_ids", tokenizer=None, min_tokens=2, require_text=True, require_tpot=True):
    import tritonclient.grpc as grpc
    from tritonclient.grpc import service_pb2
    ids, timing, arrivals = [], TimedTokenAccumulator(), []
    error = row.get("error")
    try:
        for event in row["events"]:
            response = service_pb2.ModelStreamInferResponse.FromString(base64.b64decode(event["data_base64"], validate=True))
            if response.error_message:
                if response.error_message not in ("finish", "stop", "length"):
                    raise ValueError(response.error_message)
                continue
            result = grpc.InferResult(response.infer_response)
            output = result.as_numpy(output_name)
            if output is not None and output.size:
                values = output.reshape(-1).tolist()
                ids.extend(int(value) for value in values)
                timing.record(len(values), event["observed_ns"]/1e9)
                arrivals.append(dict(observed_ns=event["observed_ns"], token_delta=len(values)))
        text = tokenizer.decode(ids, skip_special_tokens=True) if tokenizer is not None and ids else ""
        if len(ids) < min_tokens:
            raise ValueError(f"expected at least {min_tokens} output tokens; got {len(ids)}")
        if require_text and not text.strip():
            raise ValueError("no generated text received")
        if require_tpot and timing.tpot_ms is None:
            raise ValueError("TPOT unavailable: insufficient output token intervals")
    except Exception as failure:
        text = ""
        error = error or f"{type(failure).__name__}: {failure}"
    duration = (row["drained_ns"]-row["start_ns"])/1e6
    return dict(ok=error is None, passed=error is None, error=error or "", text=text,
                token_ids=ids, output_tokens=len(ids), output_events=len(arrivals),
                ttft_ms=(arrivals[0]["observed_ns"]-row["start_ns"])/1e6 if arrivals else None,
                tpot_ms=timing.tpot_ms, e2e_ms=duration, request_duration_ms=duration,
                output_throughput_tokens_s=len(ids)*1000/duration if duration > 0 else None,
                decode_throughput_tokens_s=timing.decode_throughput_tokens_s,
                output_events_timing=arrivals)
