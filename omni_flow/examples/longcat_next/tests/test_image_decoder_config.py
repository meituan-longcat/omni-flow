import json

from omni_flow.examples.longcat_next.role_impl.image_decoder_role import load_image_decoder_config


def test_decoder_preserves_its_parameters_without_loading_remote_encoder(tmp_path):
    config = {
        "model_type": "omni",
        "auto_map": {"AutoConfig": "missing_remote_module.FullModelConfig"},
        # This is an encoder metadata section, not this decoder's architecture.
        "visual_config": {"hidden_size": 1280, "num_attention_heads": 12},
        "visual_quantizer_config": {
            "codebook_dim": 3584, "codebook_sizes": [16384] * 8,
            "feature_decoder_config": {"hidden_size": 1024},
        },
        "visual_decoder_config": {
            "codebook_dim": 3584,
            "image_decoder_config": {"hidden_size": 1024, "num_attention_heads": 16},
            "transformer_config": {"hidden_size": 2520, "num_attention_heads": 21},
            "vae_config": {"latent_channels": 16},
            "scheduler_config": {"num_train_timesteps": 1000},
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load_image_decoder_config(str(tmp_path))
    assert loaded.visual_quantizer_config.codebook_sizes == [16384] * 8
    assert loaded.visual_quantizer_config.feature_decoder_config.hidden_size == 1024
    decoder = loaded.visual_decoder_config
    assert decoder.image_decoder_config.num_attention_heads == 16
    assert decoder.transformer_config.hidden_size == 2520
    assert decoder.transformer_config.num_attention_heads == 21
    assert decoder.vae_config.latent_channels == 16
    assert decoder.scheduler_config.num_train_timesteps == 1000


def test_encoder_uses_navit_head_count_instead_of_stale_clip_default():
    from omni_flow.examples.longcat_next.encoder.configuration_omni import OmniConfig

    values = {"hidden_size": 1280, "num_heads": 16, "num_attention_heads": 12}
    config = OmniConfig(visual_config=values, video_config=values)
    for section in (config.visual_config, config.video_config):
        assert section.num_heads == section.num_attention_heads == 16
        assert section.hidden_size == 1280
    assert values["num_attention_heads"] == 12


def test_plain_clip_head_count_remains_validated():
    import pytest
    from huggingface_hub.errors import StrictDataclassClassValidationError
    from omni_flow.examples.longcat_next.encoder.configuration_omni import OmniConfig

    config = OmniConfig(visual_config={"hidden_size": 1280, "num_attention_heads": 16})
    assert config.visual_config.num_attention_heads == 16
    with pytest.raises((ValueError, StrictDataclassClassValidationError)):
        OmniConfig(visual_config={"hidden_size": 1280, "num_attention_heads": 12})


def test_navit_legacy_config_runs_packed_images_with_current_transformers():
    import torch
    from transformers import CLIPVisionConfig
    from omni_flow.examples.longcat_next.encoder.navit_vq_model import OmniVisualEncoder

    config = CLIPVisionConfig(
        hidden_size=32, intermediate_size=64, num_attention_heads=4, num_heads=4,
        depth=2, patch_size=2, temporal_patch_size=1, in_channels=3,
        spatial_merge_size=2, merge_size=2, window_size=8, out_hidden_size=32,
        fullatt_block_indexes=[1], hidden_act="silu")
    torch.manual_seed(17)
    model = OmniVisualEncoder(config).to(dtype=torch.bfloat16).eval()
    assert model.config.rope_parameters["rope_theta"] == 10000.0
    assert not hasattr(config, "rope_parameters")
    with torch.inference_mode():
        pixels = torch.randn(32, 12, dtype=torch.bfloat16)
        packed, indices = model(pixels, torch.tensor([[1, 4, 4], [1, 4, 4]]),
                                require_window_index=True)
        individual = torch.cat([model(rows, torch.tensor([[1, 4, 4]]))
                                for rows in pixels.split(16)])
    assert indices.tolist() == list(range(8))
    torch.testing.assert_close(packed, individual, rtol=0, atol=0)


def test_sampler_and_special_tokens_use_local_config(tmp_path, monkeypatch):
    from omni_flow.examples.longcat_next.longcat_next_modules.context import LongcatOOverEmbContext
    from omni_flow.examples.longcat_next.longcat_next_modules.special_token import Singleton, get_spt

    values = {
        "model_type": "omni",
        "auto_map": {"AutoConfig": "missing_remote_module.FullModelConfig"},
        "hidden_size": 3072, "intermediate_size": 8192,
        "audio_offset": 131125, "visual_offset": 150581,
        "multimodal_special_token_list": [131072, 131073],
        "visual_config": {
            "hidden_size": 1280, "num_heads": 16, "num_attention_heads": 12,
            "image_start_token_id": 131106, "image_end_token_id": 131107,
            "image_pad_token_id": 131108, "image_line_token_id": 131109,
        },
        "audio_config": {
            "vq_config": {"codebook_sizes": [8192, 4096]},
            "audio_pad_token_id": 131112, "audiotext_start_token_id": 131113,
            "audiotext_pad_token_id": 131114, "audiogen_start_token_id": 131115,
            "audiogen_end_token_id": 131116,
        },
        "visual_quantizer_config": {"codebook_sizes": [16384], "feature_decoder_config": {}},
    }
    path = tmp_path / "nmm_infer"
    path.mkdir()
    (path / "config.json").write_text(json.dumps(values))
    monkeypatch.setenv("OMNI_FLOW_MODEL_ROOT", str(tmp_path))
    monkeypatch.setattr(Singleton, "_instances", {})
    context = LongcatOOverEmbContext(None, {
        "num_multi_ids": 2, "visual_enable": False, "audio_enable": False, "use_oe": True,
    })
    assert context.audio_codebook_sizes == [8192, 4096]
    assert context.config.audio_offset == 131125
    assert context.config.visual_offset == 150581
    assert get_spt().IMAGE_START_TOKEN_ID == 131106
    assert get_spt().MULTIMODAL_SPECIAL_TOKEN_LIST == [131072, 131073]
