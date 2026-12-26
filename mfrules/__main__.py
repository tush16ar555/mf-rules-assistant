"""Ask one question from the command line: python -m mfrules "How soon must I be paid?" """
import sys

from .answer import answer
from .local_models import chatter, embedder
from .search import Searcher

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('usage: python -m mfrules "your question"')
    result = answer(sys.argv[1], Searcher.load("data/index", embedder()), chatter())
    print(result["answer"], "\n")
    for n, s in enumerate(result["sources"], start=1):
        print(f"[{n}] {s['document']}, {s['label']}, page {s['page']}")
