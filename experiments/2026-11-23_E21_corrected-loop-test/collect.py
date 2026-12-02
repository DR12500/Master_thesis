"""E21 · 140 more random-init Llama-3.1-8B models (seeds 20..159), layer 29 only (GPU). Discussion: D007_2_4 (APPLY a + b).

With E09 (seeds 0-4) and E12 (seeds 5-19) this gives 160 untrained models, so the LEARNED side of the loop test can reach
p = 1/161 ≈ 0.006 and be Bonferroni-corrected over the 8 tests. Same prompts as E02/E09/E12 (code taken from E12), last token, float16.
Saves data/<concept>_random<s>.safetensors (key h29).
"""
import gc
from pathlib import Path
import torch
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
E02 = Path(__file__).parent.parent / "2026-11-20_E02_unlabeled-loops"
src = open(E02 / "collect.py").read(); ns = {}
exec(src[src.index("DAYS = ["):src.index("@torch.no_grad()")], ns)        # constants + make() from E02, no model loading
OUT = Path(__file__).parent / "data"; MODEL = "meta-llama/Llama-3.1-8B"; SEEDS = range(20, 160); L = 29
SETS = {"weekdays": (ns["DAYS"], ns["T_DAYS"], 14), "months": (ns["MONTHS"], ns["T_MONTHS"], 11)}


@torch.no_grad()
def collect(model, tok, rows, bs=32):
    hs = []
    for i in range(0, len(rows), bs):
        enc = tok([r["prompt"] for r in rows[i:i + bs]], return_tensors="pt", padding=True).to(model.device)
        hs.append(model(**enc, output_hidden_states=True).hidden_states[L][:, -1].half().cpu())
    return {f"h{L}": torch.cat(hs).contiguous()}


tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token; tok.padding_side = "left"
rows = {c: ns["make"](v, T, n) for c, (v, T, n) in SETS.items()}
cfg = AutoConfig.from_pretrained(MODEL)
for s in SEEDS:
    if all((OUT / f"{c}_random{s}.safetensors").exists() for c in SETS): continue   # resumable
    torch.manual_seed(s)
    with torch.device("cuda"):
        rnd = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).eval()
    for c in SETS:
        save_file(collect(rnd, tok, rows[c]), str(OUT / f"{c}_random{s}.safetensors"))
    print("random seed", s, "done", flush=True)
    del rnd; gc.collect(); torch.cuda.empty_cache()
