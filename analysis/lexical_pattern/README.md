# Lexical Pattern Analysis

This module compares word usage in explicit-reasoning (ER) traces whose final
answers are correct versus incorrect. It:

1. lowercases and tokenizes the input and reasoning trace;
2. applies WordNet lemmatization when the NLTK resource is available;
3. removes stopwords and tokens copied from the corresponding input;
4. calculates normalized term frequencies;
5. ranks terms using informative log-odds with a Dirichlet prior.

Positive z-scores indicate enrichment in ER-correct traces; negative scores
indicate enrichment in ER-incorrect traces. The included example is synthetic.

## Run

```bash
python -m analysis.lexical_pattern.run \
  --input analysis/lexical_pattern/examples/traces.csv \
  --output-dir analysis/lexical_pattern/output \
  --min-count 1
```

The core workflow writes a CSV term table and a static frequency plot.

## Scattertext

Interactive exploration uses
[jasonkessler/scattertext](https://github.com/jasonkessler/scattertext).
Scattertext is optional because its supported Python versions may differ from
the inference runtime. Install it in a compatible analysis environment, then
add `--scattertext-html` to generate `scattertext.html`.

```bash
pip install scattertext
python -m analysis.lexical_pattern.run \
  --input analysis/lexical_pattern/examples/traces.csv \
  --scattertext-html
```
