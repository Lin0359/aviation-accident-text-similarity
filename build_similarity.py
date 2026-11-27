"""Rank historical aircraft-accident records by narrative text similarity.

This exploratory retrieval baseline does not infer accident causes or risk.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_INPUT = "Airplane_Crashes_and_Fatalities_Since_1908.csv"
TEXT_COLUMNS = ("Summary", "Operator", "AC Type", "Route")
OUTPUT_COLUMNS = ("Date", "Operator", "Location", "Flight #", "AC Type", "Route", "Fatalities", "Aboard", "Ground", "Summary")
QUERIES = {
    "hudson_ditching": {"label": "US Airways Flight 1549 — Hudson River ditching", "date": "2009-01-15", "operator": "US Airways"},
    "mh17": {"label": "Malaysia Airlines Flight 17", "date": "2014-07-17", "operator": "Malaysia"},
    "lion_air_610": {"label": "Lion Air Flight 610", "date": "2018-10-29", "operator": "Lion"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT), help="Input accident CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for generated files")
    parser.add_argument("--top-n", type=int, default=10, help="Matches per case (default: 10)")
    parser.add_argument("--min-df", type=int, default=2, help="Minimum TF-IDF document frequency (default: 2)")
    args = parser.parse_args()
    if args.top_n < 1 or args.min_df < 1:
        parser.error("--top-n and --min-df must be positive integers")
    return args


def load_data(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {path}")
    frame = pd.read_csv(path, low_memory=False)
    missing = {"Date", "Operator", "Summary"} - set(frame.columns)
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(sorted(missing)))
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    for column in TEXT_COLUMNS:
        if column not in frame:
            frame[column] = ""
        frame[column] = frame[column].fillna("").astype(str).str.strip()
    frame["_text"] = frame.loc[:, TEXT_COLUMNS].agg(" ".join, axis=1).str.replace(r"\s+", " ", regex=True).str.strip()
    return frame.loc[frame["_text"].ne("")].copy()


def json_value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    if hasattr(value, "item"):
        return value.item()
    return value


def save_outputs(case_key: str, case: dict[str, str], query_row: pd.Series,
                 matches: list[dict[str, Any]], output_dir: Path) -> None:
    payload = {
        "query": {"case": case["label"], "date": case["date"],
                  "operator": str(query_row["Operator"]),
                  "interpretation": "Text similarity is exploratory and does not establish shared cause."},
        "matches": matches,
    }
    (output_dir / f"{case_key}_matches.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(matches).to_csv(output_dir / f"{case_key}_matches.csv", index=False, encoding="utf-8-sig")

    rows = list(reversed(matches))
    labels = [f"{row.get('date') or 'Unknown date'} · {row.get('operator') or 'Unknown operator'}" for row in rows]
    scores = [row["similarity"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, max(4, 0.42 * len(labels) + 1.5)))
    ax.barh(labels, scores, color="#2563eb")
    ax.set_title(f"Textually similar records — {case['label']}", loc="left", fontsize=13)
    ax.set_xlabel("Cosine similarity (TF-IDF)")
    ax.set_xlim(0, max(0.05, max(scores, default=0) * 1.18))
    ax.grid(axis="x", alpha=0.2)
    ax.set_axisbelow(True)
    fig.text(0.01, 0.01, "Exploratory text retrieval only; similarity does not imply shared cause.", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_dir / f"{case_key}_similarity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    frame = load_data(args.input)
    if frame.empty:
        raise ValueError("No non-empty narrative records were found in the CSV.")
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=args.min_df)
    try:
        matrix = vectorizer.fit_transform(frame["_text"])
    except ValueError as exc:
        raise ValueError("Could not build TF-IDF features; check the text or reduce --min-df.") from exc
    args.output_dir.mkdir(parents=True, exist_ok=True)
    created = 0
    for case_key, case in QUERIES.items():
        seed = frame.loc[
            frame["Date"].eq(pd.Timestamp(case["date"]))
            & frame["Operator"].str.contains(case["operator"], case=False, na=False, regex=False)
        ]
        if seed.empty:
            print(f"Skipping {case_key}: no seed record for {case['date']} / {case['operator']}.")
            continue
        seed_index = seed.index[0]
        query_position = frame.index.get_loc(seed_index)
        scores = cosine_similarity(matrix[query_position], matrix).ravel()
        ranked = [pos for pos in scores.argsort()[::-1] if frame.index[pos] != seed_index][:args.top_n]
        matches: list[dict[str, Any]] = []
        for rank, pos in enumerate(ranked, start=1):
            row = frame.iloc[pos]
            item: dict[str, Any] = {"rank": rank, "similarity": round(float(scores[pos]), 6)}
            for column in OUTPUT_COLUMNS:
                if column in row.index:
                    value = row[column]
                    item[column.lower().replace(" ", "_").replace("#", "number")] = (
                        value.strftime("%Y-%m-%d") if column == "Date" and pd.notna(value) else json_value(value)
                    )
            matches.append(item)
        if not matches:
            print(f"Skipping {case_key}: no other records to compare.")
            continue
        save_outputs(case_key, case, frame.loc[seed_index], matches, args.output_dir)
        created += 1
        print(f"Saved {case_key}: {len(matches)} matches (JSON, CSV, PNG).")
    print(f"Finished: outputs for {created} of {len(QUERIES)} cases are in {args.output_dir}.")


if __name__ == "__main__":
    main()
