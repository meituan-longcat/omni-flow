"""Startup-only export of speech policy and deployed native numerical assets."""
import json
from omni_flow.compute_flow.entry.realtime.vad import resolve_server_vad_options, native_compute_factory


def native_compute_service(vad, *, playback=None):
    """Construct the same native asset/service binding for preflight and Entry."""
    provider = native_compute_factory(str(vad.get('provider') or vad.get('strategy') or 'silero'))
    assets = provider.configuration(vad.get('native_assets'))
    from omni_flow.control_flow import native
    return native().RealtimeMediaComputeService(json.dumps(assets), playback=playback)


def speech_assets(entry, config, *, model):
    config = dict(config)
    vad = dict(config.get('vad') or {})
    if vad.get('location', 'server') != 'server':
        raise ValueError('raw media preprocessor requires server VAD')
    video = dict(config.get('video') or {})
    # A custom sampler must supply a native policy, never silently lose its hooks.
    from omni_flow.compute_flow.entry.realtime.video import require_native_sampler
    require_native_sampler(str(video.get('provider') or 'sampled_frames'))
    config['vad_profiles'] = {profile: resolve_server_vad_options(vad, requested_profile=profile)[0]
                              for profile in ('standard', 'noise_resistant')}
    config['model'] = model
    config['sampling_params'] = dict(config.get('sampling_params') or {})
    config['talker_sampling_params'] = dict(config.get('talker_sampling_params') or {})
    config['playback'] = {
        'codec_chunk_frames': max(1, int(config.get('playback_codec_chunk_frames', 5))),
        'alignment_lag_tokens': max(0, int(config.get('playback_alignment_lag_tokens', 2))),
    }
    playback = entry._playback_registry()
    compute = native_compute_service(vad, playback=None if playback is None else playback.native_service())
    return config, {'forward_service': compute.native_service()}
