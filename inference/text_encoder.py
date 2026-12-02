"""EmbeddingGemma 2 text encoder on ONNX Runtime (no PyTorch): symptom text -> 768-d L2-normalised embedding.

Model folder: built by build_text_encoder.py (8-bit, English + Urdu vocabulary). The official ONNX text graph also has
image/video/audio feature inputs for interleaved use; text-only calls pass them empty.
"""
import json
import os

import numpy as np


class TextEncoder:
    def __init__(self, model_dir, threads=None):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        meta_path = os.path.join(model_dir, "meta.json")
        self.meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else {}
        self.prompt = self.meta.get("prompt", "task: classification | query: ")
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(os.path.join(model_dir, "model_quantized.onnx"), so,
                                         providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.sess.get_inputs()}

    def encode(self, texts, max_len=256):
        encs = self.tok.encode_batch([self.prompt + t for t in texts])
        n = min(max_len, max(len(e.ids) for e in encs))
        ids = np.zeros((len(encs), n), np.int64)
        mask = np.zeros((len(encs), n), np.int64)
        for i, e in enumerate(encs):
            k = min(n, len(e.ids))
            ids[i, :k], mask[i, :k] = e.ids[:k], 1
        feed = {"input_ids": ids, "attention_mask": mask}
        for name in ("image_features", "video_features", "audio_features"):
            if name in self.inputs:
                feed[name] = np.zeros((0, 512), np.float32)
        emb = self.sess.run(["sentence_embedding"], feed)[0].astype(np.float32)
        return emb / np.linalg.norm(emb, axis=1, keepdims=True)
