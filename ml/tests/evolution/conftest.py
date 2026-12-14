import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evolution"))

from trackb_testutils import isolated_settings, seed_model  # noqa: E402,F401
