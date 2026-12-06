"""Text analysis: tokenisation, stop-word removal and stemming."""

from __future__ import annotations

import re

from nltk.stem import PorterStemmer

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A compact English stop-word list. Kept in source so the project has no
# corpus-download step at runtime.
STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are aren't as at be
    because been before being below between both but by can cannot could
    couldn't did didn't do does doesn't doing don't down during each few for
    from further had hadn't has hasn't have haven't having he he'd he'll he's
    her here here's hers herself him himself his how how's i i'd i'll i'm
    i've if in into is isn't it it's its itself let's me more most mustn't my
    myself no nor not of off on once only or other ought our ours ourselves
    out over own same shan't she she'd she'll she's should shouldn't so some
    such than that that's the their theirs them themselves then there there's
    these they they'd they'll they're they've this those through to too under
    until up very was wasn't we we'd we'll we're we've were weren't what
    what's when when's where where's which while who who's whom why why's
    with won't would wouldn't you you'd you'll you're you've your yours
    yourself yourselves
    """.split()
)

_stemmer = PorterStemmer()


def tokenize(text: str, *, stem: bool = True, remove_stopwords: bool = True) -> list[str]:
    """Turn raw text into lowercase index terms.

    ``stem=True`` applies the Porter stemmer so that ``models`` and ``model``
    match. ``remove_stopwords=True`` drops the words in :data:`STOPWORDS`.
    """
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [token for token in tokens if token not in STOPWORDS]
    if stem:
        tokens = [_stemmer.stem(token) for token in tokens]
    return tokens
