from pathlib import Path
import pytest
from omni_flow.deploy.launch.ray_startup_env import ray_auth_environment


def test_coordinator_freezes_default_token_file_for_other_user(tmp_path):
    token = tmp_path/'auth_token'; token.write_text('private-test-token')
    result = ray_auth_environment({}, default_token_path=token)
    assert result == {'RAY_AUTH_MODE': 'token', 'RAY_AUTH_TOKEN_PATH': str(token)}
    assert 'private-test-token' not in repr(result)
    assert ray_auth_environment(result, default_token_path=tmp_path/'other-home') == result


def test_no_default_token_freezes_disabled_mode(tmp_path):
    assert ray_auth_environment({}, default_token_path=tmp_path/'missing') == {'RAY_AUTH_MODE': 'disabled'}


def test_explicit_disabled_does_not_require_or_read_token(tmp_path):
    assert ray_auth_environment({'RAY_AUTH_MODE': 'disabled', 'RAY_AUTH_TOKEN_PATH': str(tmp_path/'missing')}) == {'RAY_AUTH_MODE': 'disabled'}


@pytest.mark.parametrize('kind', ['missing', 'empty', 'directory'])
def test_token_mode_rejects_unusable_file_before_start(tmp_path, kind):
    path=tmp_path/'token'
    if kind=='empty':path.touch()
    if kind=='directory':path.mkdir()
    with pytest.raises((ValueError, FileNotFoundError)):
        ray_auth_environment({'RAY_AUTH_MODE':'token','RAY_AUTH_TOKEN_PATH':str(path)})


def test_inline_token_is_never_exported_as_an_argument(tmp_path):
    with pytest.raises(ValueError, match='token file') as error:
        ray_auth_environment({'RAY_AUTH_TOKEN':'secret-never-in-error'},default_token_path=tmp_path/'missing')
    assert 'secret-never-in-error' not in str(error.value)
