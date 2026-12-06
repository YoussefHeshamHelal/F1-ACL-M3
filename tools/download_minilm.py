"""Download the all-MiniLM-L6-v2 sentence-embedding model (official ONNX export) into models/minilm/.

The files come from the model's own Hugging Face repository
(https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Keeping them inside the project
makes the intent classifier work offline and gives every run the exact same model.
Run once:  .venv\\Scripts\\python tools\\download_minilm.py
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/"
FILES = ["onnx/model.onnx", "tokenizer.json", "config.json", "tokenizer_config.json",
         "special_tokens_map.json", "sentence_bert_config.json", "modules.json", "1_Pooling/config.json"]
TARGET = Path(__file__).resolve().parent.parent / "models" / "minilm"


def main():
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = TARGET / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"already present: {name}")
        else:
            print(f"downloading {name} ...", flush=True)
            with urllib.request.urlopen(REPO + name, timeout=120) as resp, open(dest, "wb") as out:
                out.write(resp.read())
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()[:16]
        print(f"  {name}: {dest.stat().st_size:,} bytes, sha256 {digest}")
    print("MINILM_DOWNLOAD_OK")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # report clearly in the setup log
        print(f"MINILM_DOWNLOAD_FAILED: {type(error).__name__}: {error}")
        sys.exit(1)
