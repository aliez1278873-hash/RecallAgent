"""Pinned multilingual encoder and offline context accounting."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from langchain_core.embeddings import Embeddings
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2@e8f8c211226b894fcb81acc59f3b34ba3efd5f42:quint8_avx2:mean:128:384"


class MiniLM(Embeddings):
    """Local CPU embeddings compatible with LangGraph IndexConfig."""

    name = MODEL

    def __init__(self):
        """Load only local artifacts."""
        folder = ROOT / ".local/minilm"
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_length=128)
        self.tok.enable_padding(pad_id=1, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 3
        self.model = ort.InferenceSession(
            str(folder / "model_quint8_avx2.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def embed_documents(self, texts):
        """Mean-pool non-padding tokens and normalize each vector."""
        result = []
        for i in range(0, len(texts), 24):
            batch = self.tok.encode_batch(texts[i : i + 24])
            ids = np.array([x.ids for x in batch], dtype=np.int64)
            mask = np.array([x.attention_mask for x in batch], dtype=np.int64)
            hidden = self.model.run(
                None,
                dict(
                    input_ids=ids,
                    attention_mask=mask,
                    token_type_ids=np.zeros_like(ids),
                ),
            )[0]
            pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
            result.extend(
                (pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist()
            )
        return result

    def embed_query(self, text):
        """Encode queries in the same space as documents."""
        return self.embed_documents([text])[0]


@lru_cache(maxsize=1)
def tokenizer():
    """Verify and load the local cl100k vocabulary."""
    import tiktoken

    cache = ROOT / ".local/minilm"
    path = (
        cache
        / hashlib.sha1(
            b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
        ).hexdigest()
    )
    if (
        not path.exists()
        or hashlib.sha256(path.read_bytes()).hexdigest()
        != "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
    ):
        raise RuntimeError("Run phase2/prepare.ps1")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    return tiktoken.get_encoding("cl100k_base")


def tokens(s):
    """Count memory block tokens without interpreting special strings."""
    return len(tokenizer().encode_ordinary(s))
