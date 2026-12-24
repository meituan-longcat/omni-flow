"""Process interpreter declarations isolate optional backend dependencies."""
import pytest

from omni_flow.deploy.launch.worker import apply_worker_interpreter


class IsolatedCompute:
    worker_python_env = 'COMPUTE_PYTHON'
    worker_environment = ('COMPUTE_BACKEND',)


def test_declared_component_and_subclasses_select_environment():
    class Child(IsolatedCompute):
        pass

    runtime = {'env_vars': {'CUDA_VISIBLE_DEVICES': '1'}}
    apply_worker_interpreter(Child, runtime, {
        'COMPUTE_PYTHON': '/opt/compute/python', 'COMPUTE_BACKEND': 'alternate',
        'UNRELATED_SECRET': 'must-not-propagate',
    })
    assert runtime == {'py_executable': '/opt/compute/python', 'env_vars': {
        'CUDA_VISIBLE_DEVICES': '1', 'COMPUTE_BACKEND': 'alternate',
    }}


def test_other_components_keep_driver_environment():
    class Other:
        pass

    runtime = {'env_vars': {}}
    apply_worker_interpreter(Other, runtime, {'COMPUTE_PYTHON': '/opt/compute/python'})
    assert runtime == {'env_vars': {}}


def test_role_environment_overrides_driver_declaration():
    runtime = {'env_vars': {
        'COMPUTE_PYTHON': '/opt/role/python', 'COMPUTE_BACKEND': 'role',
    }}
    apply_worker_interpreter(IsolatedCompute, runtime, {
        'COMPUTE_PYTHON': '/opt/driver/python', 'COMPUTE_BACKEND': 'driver',
    })
    assert runtime['py_executable'] == '/opt/role/python'
    assert runtime['env_vars']['COMPUTE_BACKEND'] == 'role'


def test_conflicting_explicit_interpreters_fail_before_launch():
    with pytest.raises(ValueError, match='Conflicting worker interpreter'):
        apply_worker_interpreter(IsolatedCompute, {'py_executable': '/other/python'},
                                 {'COMPUTE_PYTHON': '/opt/compute/python'})


def test_no_declaration_value_preserves_explicit_ray_configuration():
    runtime = {'py_executable': '/explicit/python', 'env_vars': {}}
    apply_worker_interpreter(IsolatedCompute, runtime, {})
    assert runtime['py_executable'] == '/explicit/python'
