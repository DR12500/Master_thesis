"""E39 · Energy per step for E38 vs. E25, and natural probability + order for E31. CPU, Slurm only."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, "/home/dominik.rittner/Master_thesis/causalab")
from causalab.methods.scores import distance_from_behavior_manifold as M  # noqa: E402
from causalab.methods.spline.belief_fit import load_output_manifold  # noqa: E402

HERE = Path(__file__).resolve().parent
X = HERE.parent
one = lambda p: Path(glob.glob(str(X / p))[0])  # noqa: E731
E25 = one("2026-12-03_E25*/artifacts/months/months")
E38 = one("2026-12-17_E38*/artifacts/months_w1/months")
E31 = one("2026-12-15_E31*/artifacts/weekdays/weekdays")
torch.set_num_threads(2)
MON = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def paths(root, mode):
    d = glob.glob(f"{root}/path_steering/*/*/*/result")[0] + f"/paths/{mode}"
    J = json.load(open(f"{d}/pairs.json"))
    P = load_file(f"{d}/pair_distributions.safetensors")["pair_distributions"]
    return [tuple(p) for p in J["pairs"]][:P.shape[0]], P


def per_step(P, ruler):
    q = M._pad_to_simplex(P, ruler.centroids.shape[-1])
    n, k, m, w = q.shape
    with torch.no_grad():
        d = M.hellinger_distance_to_manifold(q.reshape(-1, w), ruler).reshape(n, k, m).cpu()
    return M._hellinger_to_bhattacharyya(d).mean(dim=(0, 2)).numpy()


def walk(P, pairs, K):
    top = P.mean(2).argmax(-1).numpy()
    ends = np.mean([t[0] == a and t[-1] == b for t, (a, b) in zip(top, pairs)])
    wrong = []
    for t, (a, b) in zip(top, pairs):
        up = {(a + i) % K for i in range((b - a) % K + 1)}
        down = {(a - i) % K for i in range((a - b) % K + 1)}
        wrong.append(not (set(t.tolist()) <= up or set(t.tolist()) <= down))
    return float(ends), float(np.mean(wrong)), top


out = {}
ruler, _ = load_output_manifold(str(E25), "spline_s0.0/result")
own, _ = load_output_manifold(str(E38), "spline_s0.0/result")
print("same ruler in E25 and E38, largest difference:", float((ruler.centroids - own.centroids).abs().max()))
for name, root, mode in (("free curve", E38, "geometric"), ("line (E38)", E38, "linear"),
                         ("supervised curve", E25, "geometric"), ("line (E25)", E25, "linear")):
    pairs, P = paths(root, mode)
    e = per_step(P, ruler)
    ends, wrong, top = walk(P, pairs, 12)
    r = {"sum": float(e.sum()), "ends": float(np.r_[e[:3], e[-3:]].mean()), "middle": float(e[15:35].mean()),
         "start_and_target_right": ends, "passes_wrong_month": wrong, "per_step": e.round(4).tolist()}
    out[name] = r
    print(f"{name:17s} sum {r['sum']:.2f} | per step: ends {r['ends']:.4f}, middle {r['middle']:.4f} | "
          f"start+target right {ends:.2f} | passes a wrong month {wrong:.2f}")
    if name == "free curve":
        for (a, b), t in list(zip(pairs, top))[:12]:
            seq = [MON[x] for x, y in zip(t, [None] + list(t[:-1])) if x != y]
            print("    ", MON[a], "->", MON[b], ":", " ".join(seq))

D = load_file(str(E31 / "output_manifold/per_example_output_dists.safetensors"))["dists"]
mass = float(D[:, :7].sum(-1).mean())
pairs, P = paths(E31, "geometric")
ends, wrong, _ = walk(P, pairs, 7)
ck = glob.glob(f"{E31}/activation_manifold/*/*/*/result/manifold_spline/ckpt_final.safetensors")[0]
cp = [v for k, v in load_file(ck).items() if "control_points" in k][0][:, 0].numpy()
o = np.argsort(cp)
d = np.diff(o) % 7
right = int(max((d == 1).sum(), (d == 6).sum()))
out["E31"] = {"natural_probability_on_days": mass, "order_open_line": o.tolist(), "right_neighbours_of_6": right,
              "passes_wrong_day": wrong}
print("E31: natural probability on day names", round(mass, 3), "| order along the curve", o.tolist(), f"| right neighbours {right}/6",
      "| passes a wrong day", round(wrong, 2))
json.dump(out, open(HERE / "results.json", "w"), indent=1)
