"""Merge the OBLIQ-IR LoRA adapter into the base weights, producing a standalone
Sentence-Transformers checkpoint that needs neither PEFT nor a separate base download.

    python scripts/merge_lora.py <output_dir> [adapter_dir_or_hub_id]

Defaults to the released adapter DataScience-UIBK/OBLIQ-IR-3B-LoRA."""
import json, shutil, sys
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer
from peft import PeftModel

BASE = "nvidia/llama-nv-embed-reasoning-3b"
ADAPTER = sys.argv[2] if len(sys.argv) > 2 else "DataScience-UIBK/OBLIQ-IR-3B-LoRA"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

print("[1/4] loading base", flush=True)
base = AutoModel.from_pretrained(BASE, trust_remote_code=True, dtype=torch.bfloat16)
print("[2/4] applying adapter", flush=True)
peft_model = PeftModel.from_pretrained(base, ADAPTER, torch_dtype=torch.bfloat16)
print("[3/4] merging", flush=True)
merged = peft_model.merge_and_unload()
print("[4/4] saving to", OUT, flush=True)
merged.save_pretrained(OUT, safe_serialization=True)
AutoTokenizer.from_pretrained(BASE, trust_remote_code=True).save_pretrained(OUT)

# Sentence-Transformers wrapper files, copied from the adapter checkpoint
adapter_dir = Path(ADAPTER)
if not adapter_dir.is_dir():                       # a Hub id -> fetch it locally first
    from huggingface_hub import snapshot_download
    adapter_dir = Path(snapshot_download(ADAPTER))
for f in ("modules.json", "config_sentence_transformers.json", "sentence_bert_config.json"):
    shutil.copy2(adapter_dir / f, OUT / f)
(OUT / "1_Pooling").mkdir(exist_ok=True)
shutil.copy2(adapter_dir / "1_Pooling/config.json", OUT / "1_Pooling/config.json")
# the custom backbone class must travel with the weights
shutil.copy2(adapter_dir / "llama_bidirectional_model.py", OUT / "llama_bidirectional_model.py")
cfg=json.loads((OUT/"config.json").read_text())
print("auto_map in saved config:", cfg.get("auto_map"))
print("MERGE DONE", sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())/1e9, "GB")
