# Cranfield IR

A small, complete information-retrieval system built on the classic
**Cranfield** test collection:

- an **inverted index** that stores term frequencies,
- a **Boolean query engine** with `AND`, `OR`, `NOT` and parentheses,
- a **vector-space ranker** with three TF-IDF weightings and cosine similarity,
- an **evaluator** for MAP, precision@k and graded nDCG,
- **tests**, a command-line interface, and reproducible results.

The evaluation was cross-checked against TREC's reference implementation
(`pytrec_eval`) and matches it to four decimal places on all three schemes.

This is a 2026 rebuild of a 2020 Information Retrieval course project. The
original submission is preserved unchanged in
[`legacy/2020-coursework`](legacy/2020-coursework); see
[what changed](#what-changed-since-2020).

## Results

1,400 documents, 225 queries, 225 judged queries, run depth 1,000.

| Scheme | MAP | P@10 | nDCG@10 | nDCG@20 |
| --- | --- | --- | --- | --- |
| **A** (log tf, `log(N/df)`) | **0.2937** | **0.2329** | **0.3238** | **0.3701** |
| B (normalised tf, `log((N-df)/df)`) | 0.2883 | 0.2244 | 0.3165 | 0.3661 |
| C (augmented tf, `log(N/df)`) | 0.2675 | 0.2156 | 0.2969 | 0.3366 |

Scheme A — plain log term frequency with the classic inverse document
frequency — is the strongest of the three, which is the usual result for
short queries on this collection. Raw output is in
[`results/`](results); every number was reproduced by `pytrec_eval`.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python run.py index
python run.py boolean "boundary AND layer AND NOT destalling"
python run.py rank "similarity laws aeroelastic models heated high speed aircraft" --scheme A -k 5
python run.py evaluate

python -m pytest -q
```

Example:

```
$ python run.py rank "similarity laws aeroelastic models heated high speed aircraft" -k 3
  1. 184      0.3064
  2. 12       0.2620
  3. 875      0.2537
```

Document 184 is the top-graded judgment for that query — a good sign the
pipeline is doing something sensible.

## Method

**Analysis.** Text is lowercased, split into alphanumeric tokens, stop words
are removed, and tokens are Porter-stemmed, so `models` and `model` match.

**Index.** For every term the index stores `{doc_id: term_frequency}` plus
per-document length, max-tf and average-tf. Ranking is therefore a single pass
over postings — the index is never re-read.

**Boolean retrieval.** The query is parsed with a recursive-descent parser
(`NOT` binds tighter than `AND`, which binds tighter than `OR`) and evaluated
with posting-list set operations.

**Ranking.** Query and document terms are weighted, both vectors are
L2-normalised, and documents are scored by cosine similarity:

| Scheme | Term-frequency weight | IDF |
| --- | --- | --- |
| A | `1 + log(tf)` | `log(N / df)` |
| B | `(1 + log tf) / (1 + log avg_tf)` | `max(0, log((N - df) / df))` |
| C | `0.5 + 0.5 · tf / max_tf` | `log(N / df)` |

**Evaluation.** A retrieved document is relevant only if its qrel grade is
positive; unjudged documents count as non-relevant.

- **AP** = mean of precision at each relevant retrieved document ÷ number of
  relevant documents in the qrels.
- **nDCG@k** uses linear graded gains (`gain = grade`), `log2(rank + 1)`
  discounting, and an ideal ordering taken from the qrels. This is TREC's
  `ndcg_cut` convention.

## Project layout

```
run.py                 command-line interface
ir/tokenize.py         tokenisation, stop words, Porter stemming
ir/data.py             loading documents, queries and qrels
ir/index.py            inverted index with term frequencies
ir/boolean.py          Boolean query parser and evaluator
ir/vsm.py              TF-IDF weighting and cosine ranking
ir/evaluate.py         MAP, P@k, nDCG@k
tests/test_ir.py       14 unit tests
data/cranfield/        the test collection (documents, queries, qrels)
results/               summary, per-query metrics, ranked runs
legacy/2020-coursework original 2020 submission, preserved
```

## Data

The **Cranfield** collection (Cyril Cleverdon, Cranfield Institute of
Technology, 1960s) is included so the experiments run without a download.
It is third-party material and is not covered by this repository's license;
see [`data/cranfield/README.md`](data/cranfield/README.md) for attribution.

## What changed since 2020

The original coursework worked, but had correctness and engineering problems
that this rebuild fixes:

| 2020 | 2026 |
| --- | --- |
| Index discarded term frequencies (`set(tokens)`) | Index stores TF; ranking reads postings only |
| AND-only query engine | Full Boolean: `AND`, `OR`, `NOT`, parentheses |
| Only the query vector was normalised | Both vectors L2-normalised (true cosine) |
| AP summed precision at every rank ÷ cutoff | Correct AP: precision at relevant hits ÷ #relevant |
| Evaluator had no gold standard in the repo | Graded qrels included; metrics reproducible |
| No tests, no CLI, no setup instructions | 14 tests, CLI, README |
| Duplicate files, committed ZIP, dead scripts | Clean package structure |
| Corpus and qrels missing | Self-contained Cranfield collection |

## License

MIT — see [LICENSE](LICENSE). © 2020–2026 Chandan Ritvik.
The Cranfield collection is third-party and excluded from the license.
