"""E05 · Collect months activations on many layers (GPU job). Discussion: D007_1_2.

Same 528 months prompts as E02 (12 months × 11 offsets × 4 templates), trained Llama-3.1-8B,
last-token hidden states at every 2nd hidden_states index 2..32 plus 29 (= causalab's "layer 28").
Saves data/months_layers.safetensors (keys h<L>) + data/months_layers.json (prompts, labels, model answer).
"""
import json, sys
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer
E02 = Path(__file__).parent.parent / "2026-11-20_E02_unlabeled-loops"
src = open(E02 / "collect.py").read()
ns = {}; exec(src[src.index("DAYS = ["):src.index("@torch.no_grad()")], ns)   # constants + make() from E02, no model loading
OUT = Path(__file__).parent / "data"; MODEL = "meta-llama/Llama-3.1-8B"
LAYERS = sorted(set(range(2, 33, 2)) | {29})


@torch.no_grad()
def collect(model, tok, rows, values, bs=32):
    hs = {L: [] for L in LAYERS}
    cand = [tok.encode(" " + v, add_special_tokens=False)[0] for v in values]
    for i in range(0, len(rows), bs):
        enc = tok([r["prompt"] for r in rows[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        for L in LAYERS: hs[L].append(out.hidden_states[L][:, -1].float().cpu())
        among = out.logits[:, -1].float()[:, cand].argmax(-1).cpu().tolist()
        for j, r in enumerate(rows[i:i + bs]): r["pred_among_values"] = among[j]
    return {f"h{L}": torch.cat(hs[L]) for L in LAYERS}


tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token; tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()
rows = ns["make"](ns["MONTHS"], ns["T_MONTHS"], 11)
acts = collect(model, tok, rows, ns["MONTHS"])
save_file(acts, str(OUT / "months_layers.safetensors")); json.dump(rows, open(OUT / "months_layers.json", "w"), indent=0)
print("n", len(rows), "layers", LAYERS, "acc", sum(r["pred_among_values"] == r["result"] for r in rows) / len(rows), flush=True)
