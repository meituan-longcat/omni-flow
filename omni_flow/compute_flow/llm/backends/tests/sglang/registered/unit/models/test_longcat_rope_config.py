"""Optional Transformers RoPE dictionaries preserve checkpoint theta fallback."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize('parameters,expected', [
    (None, 1000000), ({}, 1000000), ({'rope_type': 'default'}, 1000000),
    ({'rope_theta': 500000}, 500000),
])
def test_decoder_attention_theta_with_optional_rope_dictionary(parameters, expected):
    import sglang
    source = Path(sglang.__file__).parent / 'srt/models/longcat_flash.py'
    tree = ast.parse(source.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'LongcatFlashDecoderLayer')
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    call = next(n for n in ast.walk(init) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name) and n.func.id == 'DeepseekV2AttentionMLA')
    expression = next(k.value for k in call.keywords if k.arg == 'rope_theta')
    compiled = compile(ast.Expression(expression), str(source), 'eval')
    config = SimpleNamespace(rope_theta=1000000, rope_parameters=parameters)
    assert eval(compiled, {'config': config}) == expected
    del config.rope_parameters
    assert eval(compiled, {'config': config}) == 1000000
