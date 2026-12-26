# Mutual fund rules assistant

Ask a question about India's mutual fund rules in everyday words. The assistant finds the matching SEBI clauses, writes an answer from them, names the clause and page, and says so when the rules hold no answer.

**[Open the live demo](https://tush16ar555.github.io/mf-rules-assistant/)**

It is a retrieval-augmented generation (RAG) project that runs on free, open models. The web page has no server: both models run in the visitor's browser.

## Results

Measured on 53 questions kept apart from tuning: 43 that the rules answer and 10 that they do not.

| | Score |
|---|---|
| Right facts | 41 of 43 (95%) |
| Right facts and the right clause cited | 39 of 43 (91%) |
| Same model with no search, right facts | 9 of 43 (21%) |
| Questions outside the rules, correctly declined | 9 of 10 |
| Answers containing a number that is not in the cited text | 5 of 53 (9%) |

| Search | Right clause first | Right clause in top 5 |
|---|---|---|
| **By meaning (embeddings), used here** | 74% | 98% |
| By words (BM25) | 61% | 79% |
| Both, merged by rank | 67% | 86% |

How to read these numbers:

- Marking is automatic. It looks for the key fact with a pattern and compares the cited clause with the expected one.
- Read one by one, two answers marked right also add a wrong detail: one calls the extra brokerage part of the base expense ratio, and one adds exit load to the total expense ratio.
- Claude, an AI assistant, wrote the questions and the expected clauses. No finance professional has checked them.
- Before any answer was generated, the test search results were viewed and some equally valid clauses were added to the expected lists.
- After the test, the number reader was fixed to read "thirty-five" as 35 only. No answer was regenerated and no test score changed.
- With 43 questions, one answer moves the score by about 2 points.

Every answer is in `results/answers_test.json`, including the wrong ones.

## How it works

1. **Split by clause** (`ingest.py`). Two SEBI PDFs are cut at their own clause numbers into 1,340 pieces. Tables keep their rows and columns.
2. **Search by meaning** (`search.py`). EmbeddingGemma 300M turns each piece and the question into vectors. FAISS returns the five nearest.
3. **Decline early** (`answer.py`). If the nearest clause is not close enough (cosine below 0.585), the language model is never asked.
4. **Answer from the clauses** (`answer.py`). Qwen3.5 2B must cite its sources or say it found nothing.
5. **Check the answer** (`answer.py`). Plain code confirms that each citation exists and each number appears in the cited text.

Embedding models were compared on 30 separate development questions. EmbeddingGemma found the right clause in the top five for 93%, Qwen3-Embedding 0.6B for 90% and BM25 for 57%. Merging the word search in made results worse, so it is not used.

## Run it

```sh
pip install -r requirements.txt
./get_files.sh                      # two PDFs and two models, about 1.6 GB
python -m mfrules "What is the penalty if my redemption is paid late?"
```

Rebuild and test:

```sh
python -m mfrules.ingest            # PDFs to clauses
python -m mfrules.build_index       # clauses to vectors
python -m mfrules.evaluate search
python -m mfrules.evaluate answers
python -m mfrules.evaluate no-search
python -m mfrules.build_site        # data for the web page
python -m pytest                    # one test file needs Node
python -m http.server -d site       # then open http://localhost:8000
```

## Limits

- It covers the Master Circular for Mutual Funds (20 March 2026) and the SEBI (Mutual Funds) Regulations, 2026 (as amended to 10 October 2026). Forms, annexures and later circulars are not included.
- The language model is small. It can mix up two rules that sit in one clause, and the number check does not catch a wrong statement that contains no number.
- The web page downloads 330 MB to search and 1.3 GB more to write an answer. Without a GPU, one answer took about a minute on a 4-core machine.
- This is a portfolio project. It is not legal or investment advice and has no connection with SEBI.

## Sources and licences

- Rules: [Master Circular](https://www.sebi.gov.in/sebi_data/attachdocs/mar-2026/1774024028162.pdf) and [Regulations](https://www.sebi.gov.in/sebi_data/attachdocs/oct-2026/1792659909505.pdf), published by SEBI.
- Models, downloaded and not included here: EmbeddingGemma (Gemma Terms of Use) and Qwen3.5 2B (Apache 2.0).
- Browser runtime: [wllama](https://github.com/ngxson/wllama), licence in `site/vendor/LICENCE`.
