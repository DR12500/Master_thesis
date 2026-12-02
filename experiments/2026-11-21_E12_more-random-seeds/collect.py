"""E12 · 15 more random-init models (seeds 5..19) on E09's prompts and layers (GPU job). Discussions: D007_2_2, D007_2_3.

Together with E09's seeds 0..4 this gives 20 untrained models as the null for the circle-R² loop test (p = 1/21 < 0.05 if the
trained model beats all 20). Same prompts as E02/E09, hidden_states 2, 4, …, 32 and 29, last token, float16.
Saves data/<concept>_random<s>.safetensors (keys h<L>). The trained model's activations are in E09's data/.
"""
import gc, json
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
E02 = Path(__file__).parent.parent / "2026-11-20_E02_unlabeled-loops"
src = open(E02 / "collect.py").read(); ns = {}
exec(src[src.index("DAYS = ["):src.index("@torch.no_grad()")], ns)        # constants + make() from E02, no model loading
OUT = Path(__file__).parent / "data"; MODEL = "meta-llama/Llama-3.1-8B"; SEEDS = range(5, 20)
LAYERS = sorted(set(range(2, 33, 2)) | {29})
SETS = {"weekdays": (ns["DAYS"], ns["T_DAYS"], 14), "months": (ns["MONTHS"], ns["T_MONTHS"], 11)}


@torch.no_grad()
def collect(model, tok, rows, values, bs=32, record=False):
    hs = {L: [] for L in LAYERS}; cand = [tok.encode(" " + v, add_special_tokens=False)[0] for v in values]
    for i in range(0, len(rows), bs):
        enc = tok([r["prompt"] for r in rows[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        for L in LAYERS: hs[L].append(out.hidden_states[L][:, -1].half().cpu())
        if record:
            among = out.logits[:, -1].float()[:, cand].argmax(-1).cpu().tolist()
            for j, r in enumerate(rows[i:i + bs]): r["pred_among_values"] = among[j]
    return {f"h{L}": torch.cat(hs[L]).contiguous() for L in LAYERS}


tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token; tok.padding_side = "left"
rows = {c: ns["make"](v, T, n) for c, (v, T, n) in SETS.items()}
cfg = AutoConfig.from_pretrained(MODEL)
for s in SEEDS:
    torch.manual_seed(s)
    with torch.device("cuda"):
        rnd = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).eval()
    for c, (v, _, _) in SETS.items():
        save_file(collect(rnd, tok, rows[c], v), str(OUT / f"{c}_random{s}.safetensors"))
    print("random seed", s, "done", flush=True)
    del rnd; gc.collect(); torch.cuda.empty_cache()
