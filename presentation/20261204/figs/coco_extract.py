"""Extract 10-D ERTs (target 1e-8) from the COCO data archive into data/coco_ert10d.json.

Needs `pip install cocopp` (downloads the archived data). Usage: python coco_extract.py data/coco_ert10d.json
"""
import sys, json
import numpy as np
import cocopp
cocopp.genericsettings.verbose = False
out = {}
for name in ["2010/IPOP-CMA-ES_ros_noiseless", "2015/RL-SHADE-10e5_Tanabe", "2009/BIPOP-CMA-ES_hansen_noiseless"]:
    path = cocopp.archives.bbob.get(name)
    dsl = cocopp.load(path)
    res = {}
    for ds in dsl:
        if ds.dim != 10: continue
        ert = float(ds.detERT([1e-8])[0])
        succ = int(np.sum(np.isfinite(ds.detEvals([1e-8])[0])))
        res[int(ds.funcId)] = {"ert": ert, "succ": succ, "n": int(ds.nbRuns()), "maxevals": float(np.max(ds.maxevals))}
    out[name] = res
json.dump(out, open(sys.argv[1], "w"), indent=1)
