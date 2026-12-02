"""E02 · Collect last-token residual activations (GPU job). Discussion: D007.

Datasets (labels are saved for scoring only):
  check49   : the 49 original weekday prompts → compared with the cached causalab features
              to pin down which hidden_states index equals causalab's "layer 28".
  weekdays  : 7 days × 14 offsets × 4 templates = 392 prompts      (trained Llama-3.1-8B)
  months    : 12 months × 11 offsets × 4 templates = 528 prompts   (trained)
  weekdays_random : same 392 prompts, randomly initialized Llama-3.1-8B (RQ2 null)

Saves data/<name>.safetensors with hidden states at indices 28 and 29 (last token),
plus data/<name>.json (prompts, labels, model's top-1 answer).
"""
import json, gc, sys
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

OUT = Path(__file__).parent / "data"; OUT.mkdir(exist_ok=True)
MODEL = "meta-llama/Llama-3.1-8B"
CACHE = Path.home() / "causalab/artifacts/natural_domains_arithmetic/llama31_8b/weekdays/subspace/pca_k64/result"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]
NUM = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
       "eleven", "twelve", "thirteen", "fourteen"]
T_DAYS = ["Q: What day is {n} days after {e}?\nA:",            # causalab's template
          "Q: What day comes {n} days after {e}?\nA:",
          "Q: If today is {e}, what day will it be in {n} days?\nA:",
          "Q: Starting from {e}, count {n} days forward. Which day is it?\nA:"]
T_MONTHS = ["Q: What month is {n} months after {e}?\nA:",      # causalab's template
            "Q: What month comes {n} months after {e}?\nA:",
            "Q: If it is {e} now, what month will it be in {n} months?\nA:",
            "Q: Starting from {e}, count {n} months forward. Which month is it?\nA:"]
LAYERS = [28, 29]


def make(values, templates, n_max):
    rows = []
    for ti, t in enumerate(templates):
        for ei, e in enumerate(values):
            for k in range(1, n_max + 1):
                rows.append(dict(prompt=t.format(n=NUM[k - 1], e=e), template=ti, entity=ei,
                                 number=k, result=(ei + k) % len(values)))
    return rows


@torch.no_grad()
def collect(model, tok, rows, values, bs=32):
    hs = {L: [] for L in LAYERS}
    cand = [tok.encode(" " + v, add_special_tokens=False)[0] for v in values]
    for i in range(0, len(rows), bs):
        batch = [r["prompt"] for r in rows[i:i + bs]]
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        out = model(**enc, output_hidden_states=True)
        for L in LAYERS:
            hs[L].append(out.hidden_states[L][:, -1].float().cpu())   # left padding → last = -1
        logits = out.logits[:, -1].float()
        top = logits.argmax(-1).cpu().tolist()
        among = logits[:, cand].argmax(-1).cpu().tolist()
        for j, r in enumerate(rows[i:i + bs]):
            r["top1_token"] = tok.decode([top[j]]); r["pred_among_values"] = among[j]
    return {f"h{L}": torch.cat(hs[L]) for L in LAYERS}


def save(name, acts, rows):
    save_file(acts, str(OUT / f"{name}.safetensors"))
    json.dump(rows, open(OUT / f"{name}.json", "w"), indent=0)
    acc = sum(r["pred_among_values"] == r["result"] for r in rows) / len(rows)
    print(f"[{name}] n={len(rows)}  acc(among values)={acc:.3f}", flush=True)


tok = AutoTokenizer.from_pretrained(MODEL); tok.pad_token = tok.eos_token; tok.padding_side = "left"

# ---- trained model ---------------------------------------------------------------
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="cuda").eval()

meta = json.load(open(CACHE / "train_dataset.json"))
rows49 = [dict(prompt=m["input"]["raw_input"], entity=DAYS.index(m["input"]["entity"]),
               result=DAYS.index(m["input"]["result"])) for m in meta]
a49 = collect(model, tok, rows49, DAYS)
cached = load_file(str(CACHE / "features/raw_features.safetensors"))["features"].float()
for L in LAYERS:
    cos = torch.nn.functional.cosine_similarity(a49[f"h{L}"], cached, dim=-1)
    print(f"[check49] hidden_states[{L}] vs cached causalab layer-28 features: mean cos = {cos.mean():.4f}", flush=True)
save("check49", a49, rows49)

for name, vals, T, nmax in [("weekdays", DAYS, T_DAYS, 14), ("months", MONTHS, T_MONTHS, 11)]:
    rows = make(vals, T, nmax)
    save(name, collect(model, tok, rows, vals), rows)

del model; gc.collect(); torch.cuda.empty_cache()

# ---- randomly initialized model (same architecture, RQ2 null) ---------------------
torch.manual_seed(0)
cfg = AutoConfig.from_pretrained(MODEL)
with torch.device("cuda"):
    rnd = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).eval()
rows = make(DAYS, T_DAYS, 14)
save("weekdays_random", collect(rnd, tok, rows, DAYS), rows)
print("done", flush=True)
