"""The shipped examples must keep running and keep passing their own closed-form checks."""

import subprocess
import sys


def test_material_point_example_passes(repo_root):
    script = repo_root / "examples" / "material_point" / "triaxial_creep_check.py"
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300, check=False
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.count("PASS") == 2
