"""E50 check after the review · only questions with the most common text before the name. CPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
src = (HERE / "write.py").read_text()
exec(src[src.index("def shape"):src.index("tok = AutoTokenizer")])  # the same shape() as in step 1
rng = np.random.default_rng(0)
out = {}
for dom, K in (("weekdays", 7), ("months", 12)):
    rows = json.load(open(HERE / f"data/{dom}.json"))
    H = load_file(str(HERE / f"data/{dom}.safetensors"))["h29"].float().numpy()
    w, y, num = (np.array([r[k] for r in rows]) for k in ("wording", "result", "number"))
    txt = np.array([str(r["before"]) for r in rows])
    for k in dict.fromkeys(w.tolist()):
        s = w == k
        t, c = np.unique(txt[s], return_counts=True)
        if len(t) == 1:
            continue
        keep = s & (txt == t[c.argmax()])
        idx = np.flatnonzero(s)
        rnd = []
        for _ in range(200):
            i = rng.choice(idx, keep.sum(), replace=False)
            rnd.append(shape(H[i], y[i], K))
        full = [r for r in rnd if r["order"] is not None]
        r = {"text": t[c.argmax()], "kept, of": [int(keep.sum()), int(s.sum())], "numbers left out": np.bincount(num[s & ~keep], minlength=8)[1:].tolist(), "all": shape(H[s], y[s], K), "same text only": shape(H[keep], y[keep], K),
             "random questions left out: circle and order right": sum(q["circle"] and q["order"] == K for q in full) / 200, "random: median order": float(np.median([q["order"] for q in full])) if full else None}
        out[f"{dom} {k}"] = r
        print(dom, k, json.dumps(r), flush=True)
json.dump(out, open(HERE / "results_same_text.json", "w"), indent=1)
