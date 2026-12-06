"""Sentence embeddings with all-MiniLM-L6-v2 (the embedding model used in Lab 7).

The model's official ONNX export is run with onnxruntime, so no PyTorch install is needed.
Pooling follows the model's own sentence-transformers configuration: mean of the token
embeddings over the attention mask, then L2 normalisation, inputs truncated at 256 word pieces.
With normalised vectors, cosine similarity is a dot product.
"""
import json
from pathlib import Path

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "minilm"


class MiniLMEmbedder:
    def __init__(self, model_dir=MODEL_DIR):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        model_dir = Path(model_dir)
        if not (model_dir / "onnx" / "model.onnx").exists():
            raise FileNotFoundError(f"MiniLM model not found in {model_dir}. Run tools/download_minilm.py first.")
        max_len = json.loads((model_dir / "sentence_bert_config.json").read_text()).get("max_seq_length", 256)
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=max_len)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1          # deterministic results
        self.session = ort.InferenceSession(str(model_dir / "onnx" / "model.onnx"), options,
                                            providers=["CPUExecutionProvider"])
        self.input_names = [i.name for i in self.session.get_inputs()]

    def encode(self, sentences, batch_size=64):
        out = []
        for start in range(0, len(sentences), batch_size):
            batch = self.tokenizer.encode_batch(list(sentences[start:start + batch_size]))
            ids = np.array([e.ids for e in batch], dtype=np.int64)
            mask = np.array([e.attention_mask for e in batch], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self.input_names:
                feeds["token_type_ids"] = np.array([e.type_ids for e in batch], dtype=np.int64)
            hidden = self.session.run(None, feeds)[0]                      # (batch, tokens, 384)
            m = mask[..., None].astype(np.float32)
            pooled = (hidden * m).sum(axis=1) / np.clip(m.sum(axis=1), 1e-9, None)
            pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
            out.append(pooled.astype(np.float32))
        return np.vstack(out) if out else np.zeros((0, 384), np.float32)
