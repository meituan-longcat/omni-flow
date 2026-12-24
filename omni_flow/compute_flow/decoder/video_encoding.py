"""Shared numerical policy for software H.264 encoders."""


def configure_canonical_h264(stream) -> None:
    """Use x264's canonical algorithms without disabling SIMD or changing CRF.

    CPU-dependent x264 algorithms can produce different decoded pixels for
    identical input on the same host.  ``cpu-independent`` selects canonical
    algorithms while retaining acceleration; thread count, rate control,
    preset and latency settings remain owned by the caller.  This is not a
    promise of identical output across different codec versions or settings.
    Call after assigning stream options, before opening/encoding the stream.
    """
    options = dict(stream.options)
    parameters = [
        item for item in options.get("x264-params", "").split(":")
        if item and item.split("=", 1)[0] != "cpu-independent"
    ]
    parameters.append("cpu-independent=1")
    options["x264-params"] = ":".join(parameters)
    stream.options = options
