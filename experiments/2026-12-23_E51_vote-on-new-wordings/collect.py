"""E51 · Six new wordings, weekdays and months, 1 to 7 ahead. Same collection as E48 step 1. GPU, Slurm only."""
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).parent / "data"
MODEL = "meta-llama/Llama-3.1-8B"
NUM = "one two three four five six seven".split()
VALS = {"weekdays": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
        "months": "January February March April May June July August September October November December".split()}
NEW = {"weekdays": {"N1": "If today is {e}, what will the day be in {n} days?", "N2": "Suppose today is {e}. Which day will it be {n} days from now?",
                    "N3": "It is {e} today. What day will it be after {n} days?", "N4": "{n} days from {e}, what day is it?",
                    "N5": "A shop opens on {e} and closes {n} days later. On which day does it close?",
                    "N6": "Tom leaves on {e} and comes back {n} days later. On which day does he come back?"},
       "months": {"N1": "If it is {e} now, what will the month be in {n} months?", "N2": "Suppose it is {e} now. Which month will it be {n} months from now?",
                  "N3": "It is {e} now. What month will it be after {n} months?", "N4": "{n} months from {e}, what month is it?",
                  "N5": "A shop opens in {e} and closes {n} months later. In which month does it close?",
                  "N6": "Tom leaves in {e} and comes back {n} months later. In which month does he come back?"}}


def wordings(dom):
    return {k: f"Q: {v}\nA:" for k, v in NEW[dom].items()}


tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token, tok.padding_side = tok.eos_token, "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
summary = {}
for dom, vals in VALS.items():
    K = len(vals)
    cand = [tok.encode(" " + v, add_special_tokens=False)[0] for v in vals]
    assert len(set(cand)) == K
    rows, H, P = [], [], []
    for key, t in wordings(dom).items():
        part = [dict(wording=key, prompt=t.format(e=e, n=NUM[k - 1]), entity=i, number=k, result=(i + k) % K) for i, e in enumerate(vals) for k in range(1, 8)]
        for b in range(0, len(part), 42):
            chunk = part[b:b + 42]
            enc = tok([r["prompt"] for r in chunk], return_tensors="pt", padding=True).to("cuda")
            with torch.no_grad():
                o = model(**enc, output_hidden_states=True)
                gen = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
            p = o.logits[:, -1].float().softmax(-1)
            H.append(o.hidden_states[29][:, -1].half().cpu())
            P.append(torch.cat([p[:, cand], 1 - p[:, cand].sum(1, keepdim=True)], 1).cpu())
            top = p.topk(5)
            for j, r in enumerate(chunk):
                r["top5"] = [[tok.decode([i]), round(v, 4)] for i, v in zip(top.indices[j].tolist(), top.values[j].tolist())]
                r["first is a name"] = top.indices[j, 0].item() in cand
                r["first is right"] = top.indices[j, 0].item() == cand[r["result"]]
                r["on names"] = float(p[j, cand].sum())
                r["own"] = int(p[j, cand].argmax())
                text = tok.decode(gen[j, enc.input_ids.shape[1]:], skip_special_tokens=True)
                r["writes"] = text
                found = sorted((text.find(v), i) for i, v in enumerate(vals) if v in text)
                r["name in the text"] = found[0][1] if found else None
        rows += part
        m = lambda f: sum(map(f, part)) / len(part)  # noqa: E731
        starts = {}
        for r in part:
            if not r["first is a name"]:
                starts[r["top5"][0][0]] = starts.get(r["top5"][0][0], 0) + 1
        s = {"example": part[1]["prompt"], "n": len(part), "first is a name": m(lambda r: r["first is a name"]), "first is right": m(lambda r: r["first is right"]),
             "on names": m(lambda r: r["on names"]), "right among names": m(lambda r: r["own"] == r["result"]),
             "a name within 12 words": m(lambda r: r["name in the text"] is not None), "first name in the text is right": m(lambda r: r["name in the text"] == r["result"]),
             "other first words": starts, "example answer": part[1]["writes"]}
        summary[f"{dom} {key}"] = s
        print(f"{dom:8s} {key:2s} name {s['first is a name']:.2f} right {s['first is right']:.2f} on names {s['on names']:.2f} right among names {s['right among names']:.2f} "
              f"text: has name {s['a name within 12 words']:.2f} right {s['first name in the text is right']:.2f} | other: {starts} | {part[1]['prompt']!r} -> {part[1]['writes']!r}", flush=True)
    json.dump(rows, open(OUT / f"{dom}.json", "w"), indent=0)
    save_file({"h29": torch.cat(H).contiguous(), "probs": torch.cat(P).contiguous()}, str(OUT / f"{dom}.safetensors"))
json.dump(summary, open(Path(__file__).parent / "results_step1.json", "w"), indent=1)
