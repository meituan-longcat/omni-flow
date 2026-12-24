"""V2 implementation has one package, with no old-path forwarding modules."""
import ast
import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]


def test_v2_python_implementation_is_not_scattered_or_forwarded():
    for relative in ("omni_flow/compute_flow/data_flow_v2.py",
                     "omni_flow/deploy/launch/data_flow_v2.py"):
        assert not (ROOT / relative).exists(), relative
    assert not list((ROOT / "omni_flow/compute_flow/utils").glob("data_flow_v2_*.py"))
    expected = {"forward", "manager", "resources", "sequence", "tmp"}
    client = ROOT / "omni_flow/data_flow/client"
    assert expected <= {path.stem for path in client.iterdir()}
    assert (client / "forward/__init__.py").is_file()
    assert (client / "sequence/__init__.py").is_file()
    assert not (ROOT / "omni_flow/data_flow/compute").exists()
    assert not (ROOT / "omni_flow/data_flow/v2").exists()
    assert (ROOT / "omni_flow/data_flow/client/allocation.py").is_file()
    assert (ROOT / "omni_flow/data_flow/client/diffusion.py").is_file()


def test_call_sites_import_the_canonical_v2_package():
    obsolete = ("omni_flow.compute_flow.data_flow_v2",
                "omni_flow.compute_flow.utils.data_flow_v2_",
                "omni_flow.deploy.launch.data_flow_v2")
    roots = (ROOT / "omni_flow", ROOT / "sglang/python/sglang")
    command = ["rg", "-l", "--glob", "*.py", "--glob", "!**/target/**",
               "--glob", "!**/runs/**", "--glob", "!**/artifacts/**",
               "--glob", "!**/__pycache__/**"]
    for name in obsolete:
        command.extend(["-e", name])
    result = subprocess.run([*command, *(str(root) for root in roots)],
                            capture_output=True, text=True, check=False)
    assert result.returncode in (0, 1), result.stderr
    for source_path in result.stdout.splitlines():
        path = Path(source_path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                     else [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            assert not any(name.startswith(obsolete) for name in names), str(path)


def test_deployment_environment_resolves_shared_client_from_this_checkout(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text("import omni_flow.data_flow.client as client\nprint(client.__file__)\n")
    script = ROOT / "omni_flow/deploy/create_env.sh"
    result = subprocess.run(["bash", "-c", 'source "$1" >/dev/null && "$PYTHON" "$2"',
                             "probe", str(script), str(probe)],
                            cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(tmp_path)},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()).resolve() == ROOT / "omni_flow/data_flow/client/__init__.py"
