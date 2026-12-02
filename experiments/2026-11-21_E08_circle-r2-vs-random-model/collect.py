"""E08 · Collect more prompts per phrasing + several random-init models (GPU job). Discussion: D007_1_1.

Weekdays: 7 days × offsets 1..28 × 4 templates = 784 prompts (196 per template).
Months:  12 months × offsets 1..24 × 4 templates = 1152 prompts (288 per template).
Models: trained Llama-3.1-8B and 5 randomly initialised copies (seeds 0..4) = the null for the loop test.
Saves data/<concept>_<model>.safetensors (key h29, last token) + data/<concept>.json (prompts, labels, trained model's answer).
"""
import gc, json
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
E02 = Path(__file__).parent.parent / "2026-11-20_E02_unlabeled-loops"
src = open(E02 / "collect.py").read(); ns = {}
exec(src[src.index("DAYS = ["):src.index("@torch.no_grad()")], ns)        # constants + make() from E02, no model loading
ones = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
ns["NUM"] = ns["NUM"] + ["fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty"] + [f"twenty-{o}" for o in ones[:8]]
OUT = Path(__file__).parent / "data"; MODEL = "meta-llama/Llama-3.1-8B"; L = 29; SEEDS = range(5)
SETS = {"weekdays": (ns["DAYS"], ns["T_DAYS"], 28), "months": (ns["MONTHS"], ns["T_MONTHS"], 24)}


@torch.no_grad()
def collect(model, tok, rows, values, bs=32, record=False):
    hs = []; cand = [tok.encode(" " + v, add_special_tokens=False)[0] for v in values]
    for i in range(0, len(rows), bs):
        enc = tok([r["prompt"] for r in rows[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True); hs.append(out.hidden_states[L][:, -1].float().cpu())
        if record:
            among = out.logits[:, -1].float()[:, cand].argmax(-1).cpu().tolist()
            for j, r in enumerate(rows[i:i + bs]): r["pred_among_values"] = among[j]
    return {f"h{L}": torch.cat(hs)}


tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token; tok.padding_side = "left"
rows = {c: ns["make"](v, T, n) for c, (v, T, n) in SETS.items()}
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
for c, (v, _, _) in SETS.items():
    save_file(collect(model, tok, rows[c], v, record=True), str(OUT / f"{c}_trained.safetensors"))
    json.dump(rows[c], open(OUT / f"{c}.json", "w"), indent=0)
    print(c, "n", len(rows[c]), "acc", sum(r["pred_among_values"] == r["result"] for r in rows[c]) / len(rows[c]), flush=True)
del model; gc.collect(); torch.cuda.empty_cache()
cfg = AutoConfig.from_pretrained(MODEL)
for s in SEEDS:
    torch.manual_seed(s)
    with torch.device("cuda"):
        rnd = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).eval()
    for c, (v, _, _) in SETS.items():
        save_file(collect(rnd, tok, rows[c], v), str(OUT / f"{c}_random{s}.safetensors"))
    print("random seed", s, "done", flush=True)
    del rnd; gc.collect(); torch.cuda.empty_cache()
