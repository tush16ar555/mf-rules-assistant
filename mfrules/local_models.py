"""Run the models on a laptop CPU with llama.cpp. The live page runs the same model files in the browser."""
import os
import re

from llama_cpp import Llama

from .search import query_prompt


def embedder(path=None):
    """EmbeddingGemma expects a different opening for questions and for documents."""
    # All batch sizes must cover the longest text, because it is read in one go.
    model = Llama(
        path or os.environ.get("EMBED_MODEL", "models/search.gguf"), embedding=True, n_ctx=2048, n_batch=2048, n_ubatch=2048, verbose=False
    )

    def embed(texts, is_query):
        return [model.embed(query_prompt(t) if is_query else t, truncate=True) for t in texts]

    return embed


def chatter(path=None, max_tokens=220):
    model = Llama(path or os.environ.get("CHAT_MODEL", "models/answer.gguf"), n_ctx=8192, verbose=False)

    def chat(messages):
        reply = model.create_chat_completion(messages, temperature=0.0, max_tokens=max_tokens)
        return re.sub(r"<think>.*?</think>", "", reply["choices"][0]["message"]["content"], flags=re.S).strip()

    return chat
