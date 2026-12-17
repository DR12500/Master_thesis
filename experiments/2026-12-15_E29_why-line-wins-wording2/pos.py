from analyze import *
for name, g in RUNS.items():
    root = Path(glob.glob(str(X / g))[0]); ps = next(root.glob("path_steering/**/paths"))
    F = load_file(str(ps / "geometric/pair_distributions.safetensors")); J = json.load(open(ps / "geometric/pairs.json")); pos = {}
    for i, (s, t) in enumerate(J["pairs"]):
        pos.setdefault(s, set()).add(round(float(F["pair_grid_points"][i, 0, 0]), 2)); pos.setdefault(t, set()).add(round(float(F["pair_grid_points"][i, -1, 0]), 2))
    print(name, {J["values"][c] if isinstance(J["values"][c], str) else str(J["values"][c]): sorted(v) for c, v in sorted(pos.items())})
