"""Turn every clause into a vector: python -m mfrules.build_index"""
import numpy as np

from .local_models import embedder
from .search import document_prompt, load_chunks

if __name__ == "__main__":
    chunks = load_chunks("data/index/chunks.jsonl")
    vectors = np.array(embedder()([document_prompt(c) for c in chunks], False), dtype="float32")
    np.save("data/index/vectors.npy", vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    print("saved", vectors.shape)
