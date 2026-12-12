"""verification/check_c2_switch.py: exact identities of the C2 switched law
(identities (i) to (vii)) pass, and the old u_c fails L5."""
import subprocess
import sys
from pathlib import Path

VER = Path(__file__).resolve().parent.parent / "verification"


def test_check_c2_switch_passes():
    out = subprocess.run([sys.executable, "-I", "check_c2_switch.py"], cwd=VER,
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert "L1-L7 pass" in out.stdout
    assert "negative control (u_c = (1,1,1,0)): dim V = 2 holds = False" in out.stdout
