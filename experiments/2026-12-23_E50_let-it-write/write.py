"""E50 step 1 · read the model at the last token before the first name it writes. GPU, Slurm only."""
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
OLD = [HERE.parent / "2026-12-23_E48_other-wordings/data", HERE.parent / "2026-12-23_E51_vote-on-new-wordings/data"]
MODEL = "meta-llama/Llama-3.1-8B"
VALS = {"weekdays": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
        "months": "January February March April May June July August September October November December".split()}


def shape(H, lab, K):
    """causalab's circle check and the order in its plane, as in E36 groups.py."""
    cls = [c for c in range(K) if (lab == c).any()]
    if len(cls) < K:
        return {"names": len(cls), "circle": False, "difference": None, "order": None}
    u, s, _ = np.linalg.svd(H - H.mean(0), full_matrices=False)
    P = u[:, :2] * s[:2]
    C = np.stack([P[lab == c].mean(0) for c in cls])
    ev = C.var(0, ddof=1)
    Q = (C - C.mean(0)) / C.std(0)
    o = np.argsort(np.arctan2(Q[:, 1], Q[:, 0]))
    d = (np.roll(o, -1) - o) % K
    rel = float(abs(ev[0] - ev[1]) / ev.max())
    return {"names": K, "circle": bool(ev.min() >= .1 * ev.sum() and rel < .45), "difference": rel, "order": int(max((d == 1).sum(), (d == K - 1).sum()))}


tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token, tok.padding_side = tok.eos_token, "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
out = {}
for dom, vals in VALS.items():
    K = len(vals)
    cand = torch.tensor([tok.encode(" " + v, add_special_tokens=False)[0] for v in vals], device="cuda")
    rows, old = [], []
    for p in OLD:
        rows += json.load(open(p / f"{dom}.json"))
        old.append(load_file(str(p / f"{dom}.safetensors"))["h29"].float().numpy())
    old = np.concatenate(old)
    H, P = [], []
    for b in range(0, len(rows), 42):
        chunk = rows[b:b + 42]
        enc = tok([r["prompt"] for r in chunk], return_tensors="pt", padding=True).to("cuda")
        n = enc.input_ids.shape[1]
        with torch.no_grad():
            seq = model.generate(**enc, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
            mask = torch.cat([enc.attention_mask, torch.ones_like(seq[:, n:])], 1)
            o = model(input_ids=seq, attention_mask=mask, output_hidden_states=True)
        for j, r in enumerate(chunk):
            hit = torch.isin(seq[j, n:], cand).nonzero()
            at = n - 1 + (hit[0].item() if len(hit) else 0)  # no name in 20 tokens: stay at the last token of the prompt
            p = o.logits[j, at].float().softmax(-1)[cand]
            H.append(o.hidden_states[29][j, at].float().cpu())
            P.append(torch.cat([p, 1 - p.sum(0, keepdim=True)]).cpu())
            r["before"] = tok.decode(seq[j, n:at + 1]) if len(hit) else None
            r["written"] = int((cand == seq[j, at + 1]).nonzero()[0]) if len(hit) else None
    H, P = torch.stack(H), torch.stack(P)
    save_file({"h29": H.half().contiguous(), "probs": P.contiguous()}, str(HERE / f"data/{dom}.safetensors"))
    json.dump([{k: r[k] for k in ("wording", "prompt", "entity", "number", "result", "own", "before", "written")} for r in rows], open(HERE / f"data/{dom}.json", "w"), indent=0)
    H, P = H.numpy(), P.numpy()
    w, y = np.array([r["wording"] for r in rows]), np.array([r["result"] for r in rows])
    wr = np.array([-1 if r["written"] is None else r["written"] for r in rows])
    print(f"\n== {dom}\n{'':4s}{'':10s}has name | right | on names | circle (difference) | order || at ':': circle (difference), order || texts before the name")
    for k in dict.fromkeys(w.tolist()):
        s = w == k
        texts = {}
        for r in rows:
            if r["wording"] == k:
                texts[r["before"]] = texts.get(r["before"], 0) + 1
        new, at_colon, own = shape(H[s], y[s], K), shape(old[s], y[s], K), shape(H[s], wr[s], K)
        q = {"has name": float((wr[s] >= 0).mean()), "right": float((wr[s] == y[s]).mean()), "on names": float(P[s, :K].sum(1).mean()), "before the name": new, "at the colon": at_colon,
             "before the name, own answers": own, "texts": {str(a): c for a, c in sorted(texts.items(), key=lambda x: -x[1])}}
        q["ready to steer"] = q["right"] >= .8 and q["on names"] >= .7 and new["circle"] and new["order"] == K
        out[f"{dom} {k}"] = q
        f = lambda d: f"{'yes' if d['circle'] else 'no '} ({-1 if d['difference'] is None else d['difference']:.2f}) {d['order']}"  # noqa: E731
        print(f"{k:4s}{'READY' if q['ready to steer'] else '':10s}{q['has name']:.2f} | {q['right']:.2f} | {q['on names']:.2f} | {f(new)} || {f(at_colon)} || own answers {f(own)} || {dict(list(q['texts'].items())[:4])}", flush=True)
    json.dump(out, open(HERE / "results_step1.json", "w"), indent=1)
