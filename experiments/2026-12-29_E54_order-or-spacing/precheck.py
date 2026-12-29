"""E54 · before the GPU runs: does even spacing remove the swing on wording D? CPU, Slurm only."""
import json

import torch
from common import E, OLD, gaps, load_curve, make, positions, swing, trips

N = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
cp, cen, meta = load_curve(OLD)
pairs = json.load(open(next(OLD.glob("path_steering/**/paths/geometric/pairs.json"))))["pairs"][:50]
out = {}
for name in ("E52 D", "a", "b"):
    c = cp if name == "E52 D" else positions(cp[:, 0], name)[:, None]
    M = make(c, cen, meta)
    miss = float((M.decode(c) - cen).norm(dim=1).max())
    s = swing(M, cen, trips(c, pairs))
    out[name] = {"order": [N[i] for i in torch.argsort(c[:, 0]).tolist()], "smallest and largest gap (1 = even)": gaps(c), "swing, mean": float(s.mean()), "swing, largest": float(s.max()), "curve misses an average by at most": miss}
    print(name, json.dumps(out[name]), flush=True)
json.dump(out, open(E / "results_precheck.json", "w"), indent=1)
print("check passed (both below 1.65):", all(out[k]["swing, mean"] < 1.65 for k in "ab"))
