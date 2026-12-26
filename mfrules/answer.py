"""Turn the retrieved clauses into a short answer that names its sources."""
import re

NOT_FOUND = "I could not find this in the rules I have."
# Other ways the model says the same thing, such as "the provided sources do not contain information".
REFUSAL = re.compile(
    r"i could not find this in the rules|(sources|rules) (provided )?do(es)? not (contain|mention|provide|include|specify)",
    re.I,
)
# On the practice questions, the best clause scored 0.587 or more whenever the rules held the answer.
# Below this the question is about something else, so the language model is not asked at all.
MIN_SCORE = 0.585

SYSTEM = f"""You answer questions about India's mutual fund rules using only the numbered sources given.
- Use only facts stated in the sources. Never add outside knowledge.
- The sources come from a search and may be about something else. Check that they answer this exact question.
- Copy numbers, time limits and percentages exactly.
- After each fact, cite its source number in square brackets, like [2].
- Answer in one to three short sentences.
- If the sources do not contain the answer, reply with only this sentence and nothing else: {NOT_FOUND}
- If they do contain it, never write that sentence."""


def build_messages(question, sources):
    blocks = [
        f"[{n}] {s['document']}, {s['label']}: {s['heading']}\n{s['text']}"
        for n, s in enumerate(sources, start=1)
    ]
    user = "Sources:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def cited_numbers(text):
    """Every source number in the answer, in order: "[1]" and "[1, 3]" both count."""
    found = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for number in group.split(","):
            if int(number) not in found:
                found.append(int(number))
    return found


UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
WORDS = {w: n for n, w in enumerate(UNITS)} | {w: 20 + 10 * n for n, w in enumerate(TENS)}


def numbers_in(text):
    """Numbers as plain strings. The rules often spell them out: "seventy-five" becomes "75"."""
    found = {str(float(n.replace(",", ""))) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    pair = rf"\b({'|'.join(TENS)})[- ]({'|'.join(UNITS[1:10])})\b"
    lower = text.lower()
    found |= {str(float(WORDS[ten] + WORDS[unit])) for ten, unit in re.findall(pair, lower)}
    rest = re.sub(pair, " ", lower)
    found |= {str(float(WORDS[w])) for w in re.findall(r"[a-z]+", rest) if w in WORDS}
    return {n.removesuffix(".0") for n in found}


def check(text, sources):
    """Checks that need no second model: are citations real, and do numbers appear in them?"""
    refused = bool(REFUSAL.search(text))
    cited = cited_numbers(text)
    valid = [n for n in cited if 1 <= n <= len(sources)]
    # "one" is mostly an ordinary word ("one fund house"), so 1 is never reported.
    body = re.sub(r"\[[\d,\s]+\]", " ", text)
    support = " ".join(
        " ".join(sources[n - 1][k] for k in ("document", "label", "heading", "text")) for n in valid
    )
    return {
        "refused": refused,
        "cited": valid,
        "invalid_citations": [n for n in cited if n not in valid],
        "unsupported_numbers": [] if refused else sorted(numbers_in(body) - numbers_in(support) - {"1"}, key=float),
    }


def answer(question, searcher, chat, method="semantic", top=5):
    sources = searcher.search(question, method=method, top=top)
    close_enough = searcher.best_score(question) >= MIN_SCORE
    text = chat(build_messages(question, sources)).strip() if close_enough else NOT_FOUND
    return {"question": question, "answer": text, "sources": sources, "asked_model": close_enough, **check(text, sources)}
