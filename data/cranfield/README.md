# Cranfield collection

Small, classic information-retrieval test collection used by this project.

- **Documents:** 1,400 abstracts of aerodynamics papers
- **Queries:** 225 natural-language queries
- **Relevance judgments:** 1,837 graded judgments (grades 1–4; a few `-1`
  entries are treated as non-relevant)

## Files

| File | Format |
|---|---|
| `docs.jsonl` | one JSON object per line: `{"doc_id", "title", "text"}` |
| `queries.jsonl` | one JSON object per line: `{"query_id", "text"}` |
| `qrels.tsv` | tab-separated `query_id`, `doc_id`, `relevance` |

## Source and attribution

The collection was created by **Cyril W. Cleverdon** at the Cranfield
Institute of Technology in the 1960s and is one of the founding test
collections of information retrieval.

These files were exported from the [ir_datasets](https://ir-datasets.com/cranfield)
version of the collection, which distributes the original
`cran.tar.gz` archive from the University of Glasgow
(`ir.dcs.gla.ac.uk`). They are included here so the experiments are
reproducible without a download step.

The collection is third-party material and is not covered by this
repository's MIT license. Please attribute Cleverdon and the original
distribution if you reuse it.
