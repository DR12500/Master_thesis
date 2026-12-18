"""E40 check after the review · start/target months, merged months, long way round. CPU, Slurm only."""
import glob
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
X = HERE.parent
K = 12
one = lambda p: glob.glob(str(X / p))[0]  # noqa: E731
RUNS = {"E25 supervised": one("2026-12-03_E25*/artifacts/months/months"),
        "E38 free curve": one("2026-12-17_E38*/artifacts/months_w1/months"),
        "E40 A less smoothing": one("2026-12-18_E40*/artifacts/A_less_smoothing/months")}
out = {}
for name, root in RUNS.items():
    for mode in ("geometric", "linear"):
        d = glob.glob(f"{root}/path_steering/*/*/*/result")[0] + f"/paths/{mode}"
        P = load_file(f"{d}/pair_distributions.safetensors")["pair_distributions"]
        pairs = [tuple(p) for p in json.load(open(f"{d}/pairs.json"))["pairs"]][:P.shape[0]]
        top = P.mean(2).argmax(-1).numpy()
        start = np.array([t[0] == a for t, (a, b) in zip(top, pairs)])
        target = np.array([t[-1] == b for t, (a, b) in zip(top, pairs)])
        wrong, long_way = [], []
        for t, (a, b) in zip(top, pairs):
            up, down = {(a + i) % K for i in range((b - a) % K + 1)}, {(a - i) % K for i in range((a - b) % K + 1)}
            s = set(t.tolist())
            wrong.append(not (s <= up or s <= down))
            short, other = (up, down) if len(up) <= len(down) else (down, up)
            long_way.append(len(up) != len(down) and len(s & (other - short)) > len(s & (short - other)))
        same = [[a, b] for i, (a, b) in enumerate(pairs) if np.abs(P[i, 0] - P[i, -1]).max() < 1e-4]
        ends = {m: sorted({int(t[0]) for t, (a, b) in zip(top, pairs) if a == m} | {int(t[-1]) for t, (a, b) in zip(top, pairs) if b == m}) for m in range(K)}
        out[f"{name} / {mode}"] = {"pairs": len(pairs), "start_and_target_right": float((start & target).mean()),
                                   "start_right": float(start.mean()), "target_right": float(target.mean()),
                                   "passes_wrong_month": float(np.mean(wrong)), "long_way_round": int(sum(long_way)),
                                   "paths_that_do_not_move": same, "model_says_at_each_month": ends}
        r = out[f"{name} / {mode}"]
        print(name, mode, {k: v for k, v in r.items()}, flush=True)
json.dump(out, open(HERE / "names_check.json", "w"), indent=1)
