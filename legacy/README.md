# Original 2020 coursework

This folder preserves the project as it was submitted in July 2020 for the
Information Retrieval course — kept for provenance, not for reuse.

`Part 1` is a Boolean retrieval system (parser, indexer, AND-merge query
engine) and `Part 2` is a TF-IDF ranker with an evaluator. It is **superseded
by the implementation at the repository root**, which was rebuilt in 2026 to:

- store term frequencies in the index instead of re-reading the corpus;
- support full Boolean queries (AND / OR / NOT and parentheses);
- L2-normalise document vectors (the 2020 ranker normalised only queries);
- compute Average Precision correctly;
- run end-to-end on an included, licensed test collection;
- add tests and a command-line interface.

Known issues in this legacy code, for reference:

- `Part 2/Assignment2_01_evaluator.py` sums precision at every rank and divides
  by the cutoff, which is not Average Precision.
- Document weights are not normalised, so scores favour long documents.
- `Part 1/Assignment1_01_bool.py` only performs AND (intersection) merges.
- A query with no matching terms can print the previous query's results.
- The corpus and the graded qrels are missing, so nothing here is reproducible.
