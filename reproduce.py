"""Run the final experiments from checked local inputs. No remote services."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
PINS={"validity/plans.json":"4c70058325dd0ad3f18f7c0d76f2c5ee073a1d0e7bdfb367f1c06bd79da3e0f4",
      "predictability/plans.json":"8da0b5c56cb07fd9d7bd3b943436c07cca062dd6d1da29c25128297b9229584d",
      "predictability/continuous.csv":"3522159b70c3315ae06e8c90afb93cd07fcc8ef28d09b6605e6f08768048b347"}
MODULES=("fidelity.study","safe_control.build","safe_control.policy","safe_control.transfer",
         "safe_control.verify","safe_control.audit","safe_control.visual",
         "safe_control.online","safe_control.baselines","safe_control.continuous_source")


def run():
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    for rel,expected in PINS.items():
        if hashlib.sha256((ROOT/"inputs"/rel).read_bytes()).hexdigest()!=expected:
            raise ValueError("Unexpected frozen input "+rel)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONIOENCODING="utf-8")
    out=ROOT/"outputs"
    out.mkdir(exist_ok=True)
    for mod in MODULES:
        print(mod,flush=True)
        subprocess.run([sys.executable,"-B","-m","evals."+mod],check=True,cwd=ROOT,env=env)
    tests=subprocess.run([sys.executable,"-B","-m","pytest","-q"],cwd=ROOT,env=env,
                         text=True,encoding="utf8",stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(tests.stdout)
    (out/"stage10"/"tests.txt").write_text(tests.stdout,encoding="utf8")
    tests.check_returncode()
    paths=[p for d in (out/"stage10",out/"fidelity") for p in d.iterdir() if p.suffix in (".json",".csv",".html")]
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    (out/"computed.json").write_text(json.dumps(hashes,indent=2),encoding="utf8")
    pinned=ROOT/"evidence"/"computed.json"
    if pinned.exists() and json.loads(pinned.read_bytes())!=hashes:
        raise RuntimeError("Regenerated artifacts differ from the recorded run. Inspect outputs/computed.json.")
    ext_paths=[p for d in (out/"online",out/"baselines",out/"continuous_source") if d.exists() for p in d.iterdir() if p.suffix in (".json",".csv")]
    ext_hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ext_paths)}
    (out/"extended_computed.json").write_text(json.dumps(ext_hashes,indent=2),encoding="utf8")
    ext_pinned=ROOT/"evidence"/"extended_computed.json"
    if ext_pinned.exists() and json.loads(ext_pinned.read_bytes())!=ext_hashes:
        raise RuntimeError("Regenerated extended artifacts differ from the recorded run. Inspect outputs/extended_computed.json.")


if __name__=="__main__":
    run()
