import subprocess

import pytest


@pytest.mark.parametrize('stability_exit', [0, 1])
def test_stability_failure_propagates_through_conditional_shell_launch(stability_exit):
    from pathlib import Path
    source = (Path(__file__).resolve().parents[1] / 'run_pd.sh').read_text()
    # Exercise the real readiness loop in the same conditional call context as
    # start(): Bash disables errexit throughout such function invocations.
    body = source.split('  local readiness_rc=1\n', 1)[1].split('\n}\n', 1)[0]
    script = '''set -eo pipefail
PYTHON=/bin/true
run_service_stability_gate() { return "$STABILITY_EXIT"; }
launch_service() {
  local deadline=$((SECONDS + 2))
  local readiness_rc=1
''' + body + '''
}
if ! launch_service; then exit 17; fi
'''
    result = subprocess.run(['bash', '-c', script], capture_output=True, text=True,
        timeout=5, env={'PATH': '/usr/bin:/bin', 'STABILITY_EXIT': str(stability_exit)})
    assert result.returncode == (0 if stability_exit == 0 else 17), result.stderr
    assert ('service stability gate passed' in result.stdout) == (stability_exit == 0)
