"""Integrity failures must not disappear when Python optimization is enabled."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BaselineVerificationTests(unittest.TestCase):
    def test_inventory_mismatch_is_rejected_in_both_python_modes(self):
        manifest = json.loads(
            (ROOT / 'reports/baseline/artifact_manifest.json').read_text(encoding='utf-8')
        )
        manifest['source_count'] += 1
        probe = (
            'import runpy, sys\n'
            'from pathlib import Path\n'
            "verify = runpy.run_path(sys.argv[1])['verify']\n"
            "verify.__globals__['ROOT'] = Path(sys.argv[2])\n"
            'verify()\n'
        )
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'artifact_manifest.json').write_text(
                json.dumps(manifest), encoding='utf-8'
            )
            for flags in ([], ['-O']):
                with self.subTest(flags=flags):
                    result = subprocess.run(
                        [sys.executable, *flags, '-c', probe,
                         str(ROOT / 'experiments/verify_baseline.py'), directory],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('Incomplete historical source inventory', result.stderr)
                    self.assertNotIn('PASS:', result.stdout)


if __name__ == '__main__':
    unittest.main()
