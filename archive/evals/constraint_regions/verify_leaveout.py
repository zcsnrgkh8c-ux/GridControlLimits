"""Verify secondary split isolation, validation-only thresholds and frozen predictions."""
import numpy as np

from .audit import recount
from .dataset import FEEDERS, digest, read
from .leaveout import FOLDER, partition, infer
from .network import KINDS
from .train import SEEDS, check_lock


def main():
    if not __debug__:
        raise RuntimeError("Use assertions for numerical replay")
    check_lock()
    manifest = read(FOLDER/"manifest.json")
    assert len(manifest)==len(KINDS)*len(FEEDERS)*len(SEEDS)
    assert all(digest(FOLDER/k)==v for k,v in manifest.items())
    table,report=read(FOLDER/"index.json"),read(FOLDER/"results.json")
    keys=[]
    archive=np.load(FOLDER/"predictions.npz",allow_pickle=False)
    for f in FEEDERS:
        tr,cal,test=partition(f)
        keys.extend([list(p.inp.ident) for p in test])
        rows=[r for r in table if r["key"][0]==f]
        assert len(rows)==len(test)
        selection=slice(rows[0]["start"],rows[-1]["stop"])
        y=np.concatenate([b.allowed for b in test])
        np.testing.assert_array_equal(y,archive["truth"][selection])
        for kind in KINDS:
            fold=report[kind]["folds"][f]
            assert f not in fold["train"] and f not in set(b.inp.ident[0] for b in cal)
            cut,scores=infer(f,kind)
            assert abs(cut-fold["cutoff"])<1e-10
            np.testing.assert_allclose(scores,archive[kind][selection],rtol=0,atol=1e-10)
            mask=scores.min(axis=-1)>=cut
            np.testing.assert_array_equal(mask,archive[kind+"_mask"][selection])
            recount(y,mask,fold["metrics"])
    assert len(keys)==110 and keys==[r["key"] for r in table]
    for kind in KINDS:
        recount(archive["truth"],archive[kind+"_mask"],report[kind]["primary"])
    print("Verified",len(keys),"groups and",len(manifest),"held-out checkpoints")
    archive.close()


if __name__=="__main__":
    main()
