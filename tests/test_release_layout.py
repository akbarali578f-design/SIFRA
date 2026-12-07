"""Naming and relocation checks; no GPU, key file or dataset access."""
import ast
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sifra.paths import resolve_config


class ReleaseLayoutTests(unittest.TestCase):
    def test_no_old_namespace_imports(self):
        for path in ROOT.rglob('*.py'):
            tree = ast.parse(path.read_text(encoding='utf-8'))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [item.name for item in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or '']
                else:
                    continue
                self.assertFalse(any(m == 'defenses' or m.startswith('defenses.')
                                     for m in modules), str(path))

    def test_configuration_is_independent_of_working_directory(self):
        c = json.loads((ROOT / 'sifra_revision_experiments_20261124/revision_config.json').read_text())
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                resolved = resolve_config(c)
                self.assertEqual(Path(resolved['root']), ROOT)
                self.assertEqual(Path(resolved['secret_file']), ROOT / 'private/sifra.key')
                self.assertEqual(Path(resolved['output']), ROOT / 'results/reproduction/v1')
                self.assertTrue(Path(resolved['victim_dir']).is_absolute())
                self.assertTrue(Path(resolved['raw_transferset']).is_absolute())
            finally:
                os.chdir(previous)

    def test_nested_replay_paths_are_resolved(self):
        value = resolve_config({'root': '.', 'archived': {'7': {'raw': './models/example'}}})
        self.assertEqual(value['archived']['7']['raw'], str(ROOT / 'models/example'))

    def test_replay_secret_has_no_public_default(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                resolve_config({'root': '.', 'secret': '${SIFRA_SECRET}'})
        with patch.dict(os.environ, {'SIFRA_SECRET': 'unit-test-only-key'}):
            self.assertEqual(resolve_config({'root': '.', 'secret': '${SIFRA_SECRET}'})['secret'],
                             'unit-test-only-key')

    def test_archived_endpoints_are_retained(self):
        folder = ROOT / 'results/sifra_revision_20261124/v1'
        summary = json.loads((folder / 'summary.json').read_text())
        self.assertEqual(len(summary['endpoint_results']), 36)
        self.assertEqual(len(list(folder.glob('runs/*/report.json'))), 36)
        self.assertEqual(len(list(folder.glob('runs/*/completed.json'))), 36)

    def test_fingerprint_primitive_is_not_forked_by_relocation(self):
        self.assertEqual((ROOT / 'sifra/victim/sifra_fingerprint_v2.py').read_bytes(),
                         (ROOT / 'sifra_revision_experiments_20261124/sifra_primitives.py').read_bytes())

    def test_no_host_paths_in_active_files(self):
        for path in ROOT.rglob('*'):
            if path.is_file() and path.suffix in {'.py', '.sh', '.sbt', '.json', '.yml', '.txt'}:
                if 'third_party' in path.parts:
                    continue
                text = path.read_text(encoding='utf-8')
                self.assertNotIn('/public/' + 'home/', text, str(path))
                self.assertNotIn('file:' + '///', text, str(path))


if __name__ == '__main__':
    unittest.main()
