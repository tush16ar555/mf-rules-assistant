"""Copy the index, the scores and the tested answers into site/data for the web page."""
import json
from pathlib import Path

import numpy as np

from .answer import MIN_SCORE, SYSTEM
from .search import load_chunks

OUT = Path("site/data")


def read(name):
    path = Path("results") / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks("data/index/chunks.jsonl")
    vectors = np.load("data/index/vectors.npy")
    # One byte per value instead of four: 1 MB to download, and the ranking barely moves.
    np.round(vectors * 127).astype("int8").tofile(OUT / "vectors.bin")
    data = {"system": SYSTEM, "minScore": MIN_SCORE, "size": int(vectors.shape[1]), "chunks": chunks}
    (OUT / "rules.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    scores = {name: read(f"{name}.json") for name in ("search_test", "answers_test", "no_search_test")}
    (OUT / "scores.json").write_text(json.dumps(scores, ensure_ascii=False), encoding="utf-8")
    print("wrote", ", ".join(f"{p.name} {p.stat().st_size // 1024} KB" for p in sorted(OUT.iterdir())))


if __name__ == "__main__":
    main()
