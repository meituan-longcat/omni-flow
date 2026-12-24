"""All shipped model Entry declarations bind the shared native output contract."""
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from omni_flow.compute_flow.entry.output_codec import initialize_output_codecs, graph_result_options
from tokenizers import Tokenizer, models, decoders

REPO_ROOT = Path(__file__).resolve().parents[5]
EXAMPLES = REPO_ROOT / 'omni_flow' / 'examples'
ENTRY_FILES = sorted(p for p in EXAMPLES.rglob('entry.py') if '/tests/' not in str(p)
                     and p.parent.name != 'tools')


DECLARATIONS = []
for filename in ENTRY_FILES:
    module_name = '.'.join(filename.relative_to(REPO_ROOT).with_suffix('').parts)
    module = importlib.import_module(module_name)
    for name, cls in vars(module).items():
        if (
            isinstance(cls, type)
            and cls.__module__ == module_name
            and isinstance(getattr(cls, 'OUTPUT_PROTOCOLS', None), dict)
            and cls.OUTPUT_PROTOCOLS
        ):
            DECLARATIONS.append((str(filename.relative_to(EXAMPLES)), name, dict(cls.OUTPUT_PROTOCOLS)))


def test_all_model_examples_have_explicit_output_declarations():
    declared = {filename.split('/')[0] for filename, _, _ in DECLARATIONS}
    # native_bundle composes extension registrations; it is not a model example.
    expected = {path.name for path in EXAMPLES.iterdir() if path.is_dir() and
                path.name not in {'tools','benchmark','native_bundle','__pycache__'}}
    assert declared == expected


@pytest.mark.parametrize('filename,class_name,declarations', DECLARATIONS,
                         ids=[f'{name}:{cls}' for name, cls, _ in DECLARATIONS])
def test_example_channels_bind_and_decode_with_native_request_ownership(monkeypatch, filename, class_name, declarations):
    import omni_flow.compute_flow.entry.output_codec as adapter
    tokenizer=Tokenizer(models.BPE(vocab={f'<0x{i:02X}>':i for i in range(256)},merges=[],byte_fallback=True))
    tokenizer.decoder=decoders.ByteFallback()
    asset={'tokenizer_json':tokenizer.to_str(),'eos_token_ids':[]}
    monkeypatch.setattr(adapter,'_parser_tokenizer',lambda entry,name:asset)
    monkeypatch.setattr(adapter,'_source_tokenizer',lambda config:asset)
    monkeypatch.setattr('omni_flow.utils.config_utils.resolve_role_config_with_extends',lambda name,config:{})
    configured = {}
    class Plan:
        def __init__(self, name):
            self.name = name
        def configure_result(self, config, native_output=None):
            configured[self.name] = config
    entry=SimpleNamespace(OUTPUT_PROTOCOLS=declarations,config={},global_config={},
        memory_manager=SimpleNamespace(),
        _origin_plans={name:Plan(name) for name in declarations},
        _name_to_gid={name:name for name in declarations})
    initialize_output_codecs(entry)
    for name, spec in declarations.items():
        config = configured[name]
        assert config['decode_text'] is (spec['kind'] == 'tokens')
        assert graph_result_options(entry, name)['decode_text'] == config['decode_text']
        if spec['kind'] != 'tokens':
            assert config['codecs'] == []
            continue
        assert config['codecs']
        for channel in config['codecs']:
            assert channel['tokenizer_json'] == asset['tokenizer_json']
        for key in ('reasoning_tags', 'tool_protocol'):
            if key in spec:
                assert config[key] == spec[key]


def test_explicit_raw_graph_result_does_not_load_tokenizer_assets():
    from types import SimpleNamespace
    from omni_flow.compute_flow.entry.output_codec import bind_output_codecs, graph_result_options
    entry=SimpleNamespace(OUTPUT_PROTOCOLS={'raw': {'kind':'tokens'}},GRAPH_RESULTS={'raw': {'decode_text':True}},
        config={'graph_results':{'raw':{'decode_text':False}}},_name_to_gid={'raw':'g'})
    # No source tokenizer/parser exists: disabled conversion must not require it.
    assert bind_output_codecs(entry)=={'raw':[]}
    assert graph_result_options(entry,'raw')['decode_text'] is False


def test_source_decoder_asset_freezes_effective_decoder_and_added_tokens(monkeypatch):
    """Startup/library adjustments must survive both Entry and LLM exports."""
    from transformers import PreTrainedTokenizerFast
    from omni_flow.compute_flow.entry.output_codec import source_decoder_asset, _source_tokenizer
    import sglang.srt.hf_transformers.tokenizer as source
    raw = Tokenizer(models.BPE(vocab={'▁x': 0, '</s>': 1, '<unk>': 2}, merges=[]))
    raw.decoder = decoders.ByteFallback()
    raw_json = raw.to_str()
    effective = Tokenizer.from_str(raw_json)
    effective.decoder = decoders.Replace('▁', ' ')
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=effective, eos_token='</s>', unk_token='<unk>')
    tokenizer.add_tokens(['<startup-added>'])
    calls = []
    def load(path, **options):
        calls.append((path, options))
        return tokenizer
    monkeypatch.setattr(source, 'get_tokenizer', load)
    config = {'backend_params': {'model_path': '/declared/source', 'tokenizer_mode': 'auto',
                                'trust_remote_code': True, 'revision': 'frozen-revision'}}
    entry_asset = _source_tokenizer(config)
    native_stop_asset = source_decoder_asset(config, required=False)
    assert native_stop_asset == entry_asset
    decoder = Tokenizer.from_str(native_stop_asset['tokenizer_json'])
    assert decoder.decode([0], skip_special_tokens=False) == ' x'
    assert Tokenizer.from_str(raw_json).decode([0], skip_special_tokens=False) == '▁x'
    assert decoder.token_to_id('<startup-added>') == tokenizer.convert_tokens_to_ids('<startup-added>')
    assert native_stop_asset['eos_token_ids'] == [1]
    assert calls == [('/declared/source', {'tokenizer_mode': 'auto', 'trust_remote_code': True,
                                         'revision': 'frozen-revision'})] * 2


def test_optional_decoder_capability_rejects_unsupported_export_without_raw_file_fallback(monkeypatch, caplog):
    from omni_flow.compute_flow.entry.output_codec import source_decoder_asset
    import sglang.srt.hf_transformers.tokenizer as source
    config = {'backend_params': {'model_path': '/declared/source'}}
    monkeypatch.setattr(source, 'get_tokenizer', lambda *args, **kwargs: object())
    assert source_decoder_asset(config, required=False) is None
    assert 'decoder capability unavailable' in caplog.text
    assert 'TypeError' in caplog.text
    with pytest.raises(TypeError, match='cannot.*export'):
        source_decoder_asset(config)
    def unavailable(*args, **kwargs):
        raise OSError('source asset unavailable')
    monkeypatch.setattr(source, 'get_tokenizer', unavailable)
    assert source_decoder_asset(config, required=False) is None
    assert 'source asset unavailable' in caplog.text
    with pytest.raises(OSError, match='source asset unavailable'):
        source_decoder_asset(config)


def test_declared_decoder_only_asset_is_validated_without_loading_encoder(tmp_path, monkeypatch):
    from omni_flow.compute_flow.entry.output_codec import source_decoder_asset
    import sglang.srt.hf_transformers.tokenizer as source
    def unexpected(*args, **kwargs):
        raise AssertionError('decoder-only asset must not load a request encoder')
    monkeypatch.setattr(source, 'get_tokenizer', unexpected)
    tokenizer = Tokenizer(models.WordLevel(vocab={'x': 0, '</s>': 1, '<unk>': 2}, unk_token='<unk>'))
    tokenizer.decoder = decoders.Fuse()
    path = tmp_path / 'decoder.json'
    path.write_text(tokenizer.to_str())
    declared = {'tokenizer_json_path': str(path), 'eos_token_ids': [1]}
    asset = source_decoder_asset({'native_decoder_asset': declared})
    assert Tokenizer.from_str(asset['tokenizer_json']).decode([0, 0]) == 'xx'
    assert asset['eos_token_ids'] == [1]
    for eos in ([999], [True], [1, 1], '1'):
        with pytest.raises(ValueError):
            source_decoder_asset({'native_decoder_asset': {**declared, 'eos_token_ids': eos}})
    with pytest.raises(ValueError):
        source_decoder_asset({'native_decoder_asset': {**declared, 'encoder': True}})
