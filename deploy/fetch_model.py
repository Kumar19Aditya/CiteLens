"""Build step: download BGE-M3 and save it as half-precision safetensors."""
import shutil
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file

REVISION = "5617a9f61b028005a4858fdac845db406aefb181"
out = Path(sys.argv[1])
tmp = Path("/tmp/bge")
snapshot_download("BAAI/bge-m3", revision=REVISION, local_dir=tmp, allow_patterns=[
    "config.json", "pytorch_model.bin", "sparse_linear.pt", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "sentencepiece.bpe.model"])
out.mkdir(parents=True, exist_ok=True)
state = torch.load(tmp / "pytorch_model.bin", map_location="cpu", weights_only=True)
save_file({k: (v.half() if v.is_floating_point() else v).clone().contiguous() for k, v in state.items()},
          out / "model.safetensors", metadata={"format": "pt"})
for f in tmp.iterdir():
    if f.is_file() and f.name != "pytorch_model.bin":
        shutil.copy(f, out / f.name)
shutil.rmtree(tmp)
for f in out.iterdir():  # safetensors writes 0600; the app does not run as root
    f.chmod(0o644)
