"""Lexical analysis of correct versus incorrect reasoning traces."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import regex
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


REQUIRED_COLUMNS = {"id", "correct", "input_text", "reasoning_trace"}
TOKEN_PATTERN = regex.compile(
    r"[0-9]+(?:\.[0-9]+)?"
    r"|\p{L}+(?:[-'][\p{L}]+)*",
    flags=regex.IGNORECASE,
)
DEFAULT_STOPWORDS = set(ENGLISH_STOP_WORDS)
LEMMATIZER = WordNetLemmatizer()


def _coerce_correct(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "correct"}:
        return True
    if normalized in {"0", "false", "no", "incorrect"}:
        return False
    raise ValueError(f"Cannot parse correctness value: {value!r}")


def tokenize(text: str, lemmatize: bool = True) -> list[str]:
    """Lowercase, tokenize, and optionally WordNet-lemmatize text."""
    tokens = [token.lower() for token in TOKEN_PATTERN.findall(str(text or ""))]
    if not lemmatize:
        return tokens
    try:
        return [LEMMATIZER.lemmatize(token) for token in tokens]
    except LookupError:
        return tokens


def prepare_lexical_documents(
    traces: pd.DataFrame,
    stopwords: set[str] | None = None,
    lemmatize: bool = True,
) -> pd.DataFrame:
    """Remove copied input tokens and create correct/incorrect trace corpora."""
    missing = sorted(REQUIRED_COLUMNS - set(traces.columns))
    if missing:
        raise ValueError(f"Trace table is missing columns: {missing}")
    stopword_set = DEFAULT_STOPWORDS if stopwords is None else set(stopwords)

    rows = []
    for record in traces.to_dict(orient="records"):
        input_tokens = set(tokenize(record["input_text"], lemmatize=lemmatize))
        reasoning_tokens = tokenize(
            record["reasoning_trace"],
            lemmatize=lemmatize,
        )
        filtered = [
            token
            for token in reasoning_tokens
            if token not in input_tokens and token not in stopword_set
        ]
        row = dict(record)
        row["correct"] = _coerce_correct(record["correct"])
        row["category"] = "correct" if row["correct"] else "incorrect"
        row["cleaned_trace"] = " ".join(filtered)
        row["n_tokens"] = len(filtered)
        rows.append(row)
    return pd.DataFrame(rows)


def informative_log_odds(
    documents: pd.DataFrame,
    text_column: str = "cleaned_trace",
    category_column: str = "category",
    prior_strength: float = 1000.0,
    min_count: int = 1,
) -> pd.DataFrame:
    """Calculate informative log-odds z-scores with a Dirichlet prior."""
    if prior_strength <= 0:
        raise ValueError("prior_strength must be > 0.")
    if min_count < 1:
        raise ValueError("min_count must be >= 1.")
    required = {text_column, category_column}
    missing = sorted(required - set(documents.columns))
    if missing:
        raise ValueError(f"Document table is missing columns: {missing}")

    category_values = set(documents[category_column])
    if not {"correct", "incorrect"}.issubset(category_values):
        raise ValueError("Both correct and incorrect documents are required.")
    counts = {}
    for category in ("correct", "incorrect"):
        counter = Counter()
        for text in documents.loc[
            documents[category_column].eq(category),
            text_column,
        ]:
            counter.update(str(text).split())
        counts[category] = counter

    total_correct = sum(counts["correct"].values())
    total_incorrect = sum(counts["incorrect"].values())
    total_all = total_correct + total_incorrect
    if total_correct == 0 or total_incorrect == 0:
        raise ValueError("Both corpora must contain at least one retained token.")

    vocabulary = sorted(set(counts["correct"]) | set(counts["incorrect"]))
    rows = []
    epsilon = np.finfo(float).eps
    for term in vocabulary:
        correct_count = counts["correct"][term]
        incorrect_count = counts["incorrect"][term]
        background_count = correct_count + incorrect_count
        if background_count < min_count:
            continue
        alpha_w = prior_strength * background_count / total_all
        correct_term = correct_count + alpha_w
        incorrect_term = incorrect_count + alpha_w
        correct_other = max(
            total_correct + prior_strength - correct_term,
            epsilon,
        )
        incorrect_other = max(
            total_incorrect + prior_strength - incorrect_term,
            epsilon,
        )
        log_odds = np.log(correct_term / correct_other) - np.log(
            incorrect_term / incorrect_other
        )
        variance = 1 / correct_term + 1 / incorrect_term
        z_score = log_odds / np.sqrt(variance)
        rows.append(
            {
                "term": term,
                "correct_count": correct_count,
                "incorrect_count": incorrect_count,
                "correct_per_10k": correct_count / total_correct * 10000,
                "incorrect_per_10k": incorrect_count / total_incorrect * 10000,
                "log_odds": float(log_odds),
                "z_score": float(z_score),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "z_score",
        ascending=False,
    ).reset_index(drop=True)


def plot_term_frequencies(
    term_statistics: pd.DataFrame,
    output_path: str | Path,
    annotate_terms: int = 8,
) -> Path:
    """Create a static frequency scatter plot colored by log-odds z-score."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.2, 5.3))
    scatter = axis.scatter(
        np.log1p(term_statistics["incorrect_per_10k"]),
        np.log1p(term_statistics["correct_per_10k"]),
        c=term_statistics["z_score"],
        cmap="RdBu",
        s=24,
        alpha=0.8,
    )
    limit = max(axis.get_xlim()[1], axis.get_ylim()[1])
    axis.plot([0, limit], [0, limit], color="#777777", linestyle="--", linewidth=1)
    top = term_statistics.reindex(
        term_statistics["z_score"].abs().sort_values(ascending=False).index
    ).head(annotate_terms)
    for _, row in top.iterrows():
        axis.annotate(
            row["term"],
            (
                np.log1p(row["incorrect_per_10k"]),
                np.log1p(row["correct_per_10k"]),
            ),
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=8,
        )
    axis.set_xlabel("log(incorrect frequency per 10k + 1)")
    axis.set_ylabel("log(correct frequency per 10k + 1)")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    figure.colorbar(scatter, ax=axis, label="Informative log-odds z-score")
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    return output_path


def generate_scattertext_html(
    documents: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Generate an optional interactive Scattertext explorer."""
    try:
        import scattertext as st
    except ImportError as exc:
        raise RuntimeError(
            "Scattertext is optional. Install it before requesting HTML output."
        ) from exc

    corpus = (
        st.CorpusFromPandas(
            documents,
            category_col="category",
            text_col="cleaned_trace",
            nlp=st.whitespace_nlp_with_sentences,
        )
        .build()
        .get_unigram_corpus()
    )
    html = st.produce_scattertext_explorer(
        corpus,
        category="correct",
        category_name="ER correct",
        not_category_name="ER incorrect",
        metadata=documents["id"].astype(str),
        width_in_pixels=1000,
        minimum_term_frequency=1,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
