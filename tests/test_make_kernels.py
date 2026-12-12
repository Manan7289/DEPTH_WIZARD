"""The Kaggle kernel generator must emit valid Python even when the shell strips quotes (the v4_base failure)."""
import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_unquoted_overrides_compile(tmp_path):
    name = "pytest_tmp_kernel"
    out = ROOT / "kaggle" / "train" / "runs" / name
    try:
        subprocess.run([sys.executable, str(ROOT / "kaggle" / "train" / "make_kernels.py"), name, "model=Base",
                        "extras=naip,urban,world,linz", "strat_sampling=True", "charb_tall_cap=3.0",
                        "--owner", "someone"], check=True, capture_output=True)
        src = (out / "train.py").read_text()
        line = next(ln for ln in src.splitlines() if ln.startswith("CFG.update("))
        call = ast.parse(line).body[0].value
        kw = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
        assert kw == dict(name=name, model="Base", extras="naip,urban,world,linz", strat_sampling=True, charb_tall_cap=3.0)
        ast.parse(src)
        meta = json.loads((out / "kernel-metadata.json").read_text())
        assert meta["id"] == "someone/depthwizard-train-pytest-tmp-kernel"
        assert "someone/depthwizard-linz-prep" in meta["kernel_sources"]
    finally:
        for f in out.glob("*"):
            f.unlink()
        out.rmdir()
