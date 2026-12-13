"""Local paths. Run each stage in a separate Python process."""

from pathlib import Path
import os
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent / "core"
CORE_CODE = CORE / "code"
V = Path(os.environ.get("LITEPERT_CORE_OUT", CORE)).expanduser().resolve()
ROOT = Path(os.environ.get("LITEPERT_ROOT", CORE / "inputs")).expanduser().resolve()
W = Path(os.environ.get("LITEPERT_EXTENSION_OUT", HERE / "runs")).expanduser().resolve()
TMP = W / "work"
T = W / "tables"

if not __debug__:
    raise RuntimeError("Keep Python assertions enabled for the protocol checks.")

sys.path.insert(0, str(CORE_CODE))


def prepare_outputs():
    for folder in (T, TMP, W / "evidence", W / "pred"):
        folder.mkdir(parents=True, exist_ok=True)
