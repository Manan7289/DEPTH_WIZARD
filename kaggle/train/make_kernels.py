"""Write one Kaggle kernel folder per training config:
  python make_kernels.py <name> [key=value ...] [--owner USER] [--self-prep]
--self-prep inlines the GAMUS download/resize step (for accounts that can't mount the prep kernel's output)."""
import ast, json, os, sys

def as_literal(v):
    """Python source for an override value. Shells (PowerShell in particular) strip the inner quotes of
    model='"Base"', which turned into CFG.update(model=Base, extras=naip,urban) and killed the v4_base run with a
    SyntaxError. Anything that is not already a Python literal is now quoted as a string."""
    try:
        ast.literal_eval(v)
        return v
    except (ValueError, SyntaxError):
        return repr(v)

args = sys.argv[1:]
owner = args[args.index("--owner") + 1] if "--owner" in args else "shikkoustic"
self_prep = "--self-prep" in args
args = [a for i, a in enumerate(args) if a != "--self-prep" and a != "--owner" and (i == 0 or args[i - 1] != "--owner")]
name, overrides = args[0], dict(a.split("=", 1) for a in args[1:])
# data kernels live on the same account that runs the training kernel (private outputs can't be shared)
SRC = {"naip": f"{owner}/depthwizard-naip-prep", "urban": f"{owner}/depthwizard-naip-urban", "sat": f"{owner}/depthwizard-sat-prep",
       "world": f"{owner}/depthwizard-world-prep", "linz": f"{owner}/depthwizard-linz-prep",
       "urban2": f"{owner}/depthwizard-naip-urban2", "frcity": f"{owner}/depthwizard-frcity-prep"}
overrides = {k: as_literal(v) for k, v in overrides.items()}
compile("CFG.update(" + ", ".join(f"{k}={v}" for k, v in overrides.items()) + ")", "<cfg>", "exec")  # fail here, not on Kaggle
src = open(os.path.join(os.path.dirname(__file__), "train.py")).read()
if self_prep:
    prep = open(os.path.join(os.path.dirname(__file__), "..", "gamus_prep", "gamus_prep.py")).read()
    prep = prep.replace('OUT, TMP = "earthflow/GAMUS", 512, "/kaggle/working", "/tmp/gamus"', 'OUT, TMP = "earthflow/GAMUS", 512, "/tmp/gamus_prep", "/tmp/gamus"')
    assert "/tmp/gamus_prep" in prep, "prep OUT path not found"
    prep = prep.split("# visual montage")[0]
    prep = "import os\nos.makedirs('/tmp/gamus_prep', exist_ok=True)\n" + prep
    src = "# ---- inlined GAMUS preparation (kaggle/gamus_prep/gamus_prep.py) ----\n" + prep + "\n# ---- training ----\n" + src
line = "CFG.update(" + ", ".join(f"{k}={v}" for k, v in {"name": repr(name), **overrides}.items()) + ")"
d = os.path.join(os.path.dirname(__file__), "runs", name); os.makedirs(d, exist_ok=True)
open(os.path.join(d, "train.py"), "w").write(src.replace("#@CFG@", line))
slug = f"depthwizard-train-{name}".replace("_", "-")
json.dump({"id": f"{owner}/{slug}", "title": slug, "code_file": "train.py", "language": "python", "kernel_type": "script",
           "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ([] if self_prep else [f"{owner}/depthwizard-gamus-prep"])
                             + ([f"{owner}/depthwizard-naip-prep"] if overrides.get("extra_naip") == "True" else [])
                             + [SRC[e] for e in overrides.get("extras", "").strip("'\"").split(",") if e in SRC]
                             + ([f"{owner}/" + overrides["init_from"].strip("'\"")] if overrides.get("init_from") else [])}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
print(d, "|", line)
