"""Check Rust SDK exports against the original source's static public names.

The original modules are parsed as text and never imported. A fresh Rust process
loads the requested extension and rejects every original-runtime import.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
PREFIX = 'omni_flow.control_flow'
sys.path.insert(0, str(ROOT))


def modules_with_exports():
    modules = {}
    for path in sorted((ROOT / 'omni_flow/control_flow').rglob('*.py')):
        relative = path.relative_to(ROOT)
        if 'tests' in relative.parts:
            continue
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                continue
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if not any(isinstance(target, ast.Name) and target.id == '__all__'
                       for target in targets):
                continue
            names = ast.literal_eval(node.value)
            if not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names):
                raise ValueError(f'Public export inventory must contain literal names: {path}')
            parts = list(relative.with_suffix('').parts)
            if parts[-1] == '__init__':
                parts.pop()
            modules['.'.join(parts)] = {'names': list(names)}
    return modules


def child(options):
    requested = json.loads(options.input.read_text())
    import omni_flow.control_flow as package
    name = 'omni_flow.control_flow._native'
    spec = importlib.util.spec_from_file_location(name, str(options.native_library.resolve()))
    extension = importlib.util.module_from_spec(spec)
    sys.modules[name] = extension
    spec.loader.exec_module(extension)
    package._native = extension

    class BlockOld(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == PREFIX or fullname.startswith(PREFIX + '.'):
                raise ImportError('original runtime forbidden: ' + fullname)

    sys.meta_path.insert(0, BlockOld())
    modules = {}
    for original, expected in requested.items():
        name = original.replace(PREFIX, PREFIX + '_rust', 1)
        try:
            module = importlib.import_module(name)
        except BaseException as error:
            modules[name] = {'import_error': f'{type(error).__name__}: {error}'}
            continue
        names = expected['names']
        missing = []
        for symbol in names:
            try:
                getattr(module, symbol)
            except BaseException as error:
                missing.append({'name': symbol, 'error': f'{type(error).__name__}: {error}'})
        modules[name] = {'names': names, 'missing': missing}
    options.output.write_text(json.dumps({
        'modules': modules,
        'original_backend_imports': [name for name in sys.modules
                                    if name == PREFIX or name.startswith(PREFIX + '.')],
    }, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-library', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--input', type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.input:
        child(options)
        return 0
    with tempfile.TemporaryDirectory(prefix='control-flow-public-exports-') as temporary:
        directory = Path(temporary)
        requested = directory / 'requested.json'
        output = directory / 'rust.json'
        requested.write_text(json.dumps(modules_with_exports()))
        result = subprocess.run([
            sys.executable, str(Path(__file__).resolve()),
            '--native-library', str(options.native_library.resolve()),
            '--input', str(requested), '--output', str(output),
        ], cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True, timeout=60)
        if result.returncode:
            print(result.stdout + result.stderr, file=sys.stderr)
            return result.returncode
        rust_data = json.loads(output.read_text())
        if options.output:
            options.output.parent.mkdir(parents=True, exist_ok=True)
            options.output.write_text(json.dumps({'rust': rust_data}, indent=2) + '\n')
        failures = {name: entry for name, entry in rust_data['modules'].items()
                    if entry.get('import_error') or entry.get('missing')}
        total = sum(len(entry.get('names', ())) for entry in rust_data['modules'].values())
        print(f'{len(rust_data["modules"])} modules, {total} exports, '
              f'{len(failures)} modules with unresolved exports')
        if failures:
            print(json.dumps(failures, indent=2))
        forbidden = rust_data['original_backend_imports']
        print(f'Original runtime imports in Rust process: {forbidden}')
        return int(bool(failures or forbidden))


if __name__ == '__main__':
    raise SystemExit(main())
