"""
Module 6 Week A — Integration: Entity Analysis Pipeline

Build a corpus-level entity analysis pipeline that preprocesses
climate articles (with language-aware handling), extracts entities,
computes statistics, and produces visualizations.

Run: python entity_analysis.py
"""

import unicodedata

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import spacy


def load_corpus(filepath="data/climate_articles.csv"):
    """Load the climate articles dataset.

    Args:
        filepath: Path to the CSV file.

    Returns:
        DataFrame with columns: id, text, source, language, category.
    """
    return pd.read_csv(filepath)


def preprocess_corpus(df):
    """Add a language-aware `processed_text` column to the corpus.

    For every row, apply Unicode NFC normalization to `text` so that
    visually identical characters (composed vs. decomposed diacritics)
    compare equal downstream. The processed form preserves
    capitalization and punctuation — those are signals NER depends on.

    For Arabic rows (`language == 'ar'`), do not attempt English NLP
    processing: either pass the NFC-normalized text through unchanged
    or store an empty string. Either choice must not crash the
    pipeline.

    Args:
        df: DataFrame returned by load_corpus.

    Returns:
        Copy of df with a new `processed_text` column. The original
        `text` column is left intact so NER can still consume it.
    """
    corpus = df.copy()

    def normalize_row(row):
        text = row["text"]

        if pd.isna(text):
            normalized_text = ""
        else:
            normalized_text = unicodedata.normalize("NFC", str(text))

        if row["language"] == "en":
            return normalized_text

        if row["language"] == "ar":
            return normalized_text

        return ""

    corpus["processed_text"] = corpus.apply(normalize_row, axis=1)

    return corpus



raw = load_corpus("data/climate_articles.csv")
corpus = preprocess_corpus(raw)

# print(corpus.head())
# print(corpus.columns)
# print(corpus["language"].value_counts())
# print(corpus[["text", "processed_text"]].head())


def run_ner_pipeline(df, nlp):
    """Run spaCy NER on the English rows of a preprocessed corpus.

    Args:
        df: DataFrame with columns id, text, language, processed_text.
        nlp: A loaded spaCy Language object (e.g., en_core_web_sm).

    Returns:
        DataFrame with columns: text_id, entity_text, entity_label,
        start_char, end_char.
    """
    entity_rows = []

    english_df = df[df["language"] == "en"].copy()

    texts = english_df["text"].fillna("").tolist()
    text_ids = english_df["id"].tolist()

    for text_id, doc in zip(text_ids, nlp.pipe(texts, batch_size=32)):
        for ent in doc.ents:
            entity_rows.append({
                "text_id": text_id,
                "entity_text": ent.text,
                "entity_label": ent.label_,
                "start_char": ent.start_char,
                "end_char": ent.end_char
            })

    return pd.DataFrame(
        entity_rows,
        columns=["text_id", "entity_text", "entity_label", "start_char", "end_char"]
    )

# nlp = spacy.load("en_core_web_sm")
# entities = run_ner_pipeline(corpus, nlp)
# print(entities.head(20))
# print(entities["entity_label"].value_counts())
# print(entities.shape)


def aggregate_entity_stats(entity_df, articles_df):
    """Compute frequency, co-occurrence, and per-category statistics.

    Args:
        entity_df: DataFrame with columns text_id, entity_text,
                   entity_label.
        articles_df: The source corpus DataFrame (with columns id,
                     category, ...). Used to join category onto
                     each entity for per-category aggregation.

    Returns:
        Dictionary with keys:
          'top_entities': DataFrame of top 20 entities by frequency
                          (columns: entity_text, entity_label, count)
          'label_counts': dict of entity_label -> total count
          'co_occurrence': DataFrame of entity pairs appearing in the
                           same text (columns: entity_a, entity_b,
                           co_count). Cap at top 50 pairs by co_count
                           (or filter to co_count >= 2) so the result
                           stays readable on the full corpus.
          'per_category': DataFrame of entity-label counts broken out
                          by article category (columns: category,
                          entity_label, count)
    """
    from itertools import combinations
    from collections import Counter

    expected_top_columns = ["entity_text", "entity_label", "count"]
    expected_co_columns = ["entity_a", "entity_b", "co_count"]
    expected_category_columns = ["category", "entity_label", "count"]

    if entity_df.empty:
        return {
            "top_entities": pd.DataFrame(columns=expected_top_columns),
            "label_counts": {},
            "co_occurrence": pd.DataFrame(columns=expected_co_columns),
            "per_category": pd.DataFrame(columns=expected_category_columns),
        }

    # 1. Top 20 most frequent entities
    top_entities = (
        entity_df
        .groupby(["entity_text", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )

    # 2. Total count per entity label
    label_counts = entity_df["entity_label"].value_counts().to_dict()

    # 3. Co-occurrence pairs per text
    pair_counter = Counter()

    for text_id, group in entity_df.groupby("text_id"):
        unique_entities = (
            group["entity_text"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        unique_entities = sorted(set(entity for entity in unique_entities if entity))

        for entity_a, entity_b in combinations(unique_entities, 2):
            pair_counter[(entity_a, entity_b)] += 1

    co_occurrence = pd.DataFrame(
        [
            {
                "entity_a": entity_a,
                "entity_b": entity_b,
                "co_count": count,
            }
            for (entity_a, entity_b), count in pair_counter.items()
        ],
        columns=expected_co_columns,
    )

    if not co_occurrence.empty:
        co_occurrence = (
            co_occurrence
            .sort_values("co_count", ascending=False)
            .head(50)
            .reset_index(drop=True)
        )

    # 4. Per-category entity-label counts
    entity_with_category = entity_df.merge(
        articles_df[["id", "category"]],
        left_on="text_id",
        right_on="id",
        how="left",
    )

    per_category = (
        entity_with_category
        .groupby(["category", "entity_label"])
        .size()
        .reset_index(name="count")
        .sort_values(["category", "count"], ascending=[True, False])
        .reset_index(drop=True)
    )

    # Keep only the required columns
    per_category = per_category[expected_category_columns]

    stats = {
        "top_entities": top_entities,
        "label_counts": label_counts,
        "co_occurrence": co_occurrence,
        "per_category": per_category,
    }

    print("\nEntity statistics summary")
    print(f"Total entities: {len(entity_df)}")
    print(f"Unique entities: {entity_df['entity_text'].nunique()}")
    print(f"Entity labels: {label_counts}")
    print("\nTop 5 entities:")
    print(top_entities.head())
    print("\nTop 5 co-occurring pairs:")
    print(co_occurrence.head())

    return stats


def visualize_entity_distribution(stats, output_path="entity_distribution.png"):
    """Create a bar chart of the top 20 entities by frequency.

    Args:
        stats: Dictionary from aggregate_entity_stats (must contain
               'top_entities' DataFrame).
        output_path: File path to save the chart.
    """
    top_entities = stats.get("top_entities")

    if top_entities is None or top_entities.empty:
        print("No top entities available to visualize.")
        return

    plot_df = top_entities.copy()

    plot_df["display_label"] = (
        plot_df["entity_text"].astype(str)
        + " ("
        + plot_df["entity_label"].astype(str)
        + ")"
    )

    plot_df = plot_df.sort_values("count", ascending=True)

    labels = plot_df["entity_label"].unique()
    color_map = {
        label: plt.cm.tab20(index % 20)
        for index, label in enumerate(labels)
    }

    colors = plot_df["entity_label"].map(color_map)

    plt.figure(figsize=(12, 8))
    plt.barh(plot_df["display_label"], plot_df["count"], color=colors)

    plt.xlabel("Frequency")
    plt.ylabel("Entity")
    plt.title("Top 20 Most Frequent Named Entities")

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="s",
            color="w",
            label=label,
            markerfacecolor=color,
            markersize=10,
        )
        for label, color in color_map.items()
    ]

    plt.legend(
        handles=legend_handles,
        title="Entity Type",
        loc="lower right"
    )

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()


def generate_report(stats, co_occurrence):
    """Generate a text summary of entity analysis findings.

    Args:
        stats: Dictionary from aggregate_entity_stats.
        co_occurrence: Co-occurrence DataFrame from stats.

    Returns:
        String containing a structured report with: entity counts
        per type, top 5 most frequent entities, top 3 co-occurring
        pairs, and a brief summary.
    """
    label_counts = stats.get("label_counts", {})
    top_entities = stats.get("top_entities", pd.DataFrame())
    per_category = stats.get("per_category", pd.DataFrame())

    if co_occurrence is None:
        co_occurrence = pd.DataFrame(columns=["entity_a", "entity_b", "co_count"])

    report_lines = []

    report_lines.append("# Entity Analysis Report")
    report_lines.append("")

    report_lines.append("## 1. Entity Counts by Type")
    if label_counts:
        for label, count in label_counts.items():
            report_lines.append(f"- {label}: {count}")
    else:
        report_lines.append("- No entity label counts available.")

    report_lines.append("")

    report_lines.append("## 2. Top 5 Most Frequent Entities")
    if not top_entities.empty:
        for _, row in top_entities.head(5).iterrows():
            report_lines.append(
                f"- {row['entity_text']} ({row['entity_label']}): {row['count']}"
            )
    else:
        report_lines.append("- No top entities available.")

    report_lines.append("")

    report_lines.append("## 3. Top 3 Co-occurring Entity Pairs")
    if not co_occurrence.empty:
        for _, row in co_occurrence.head(3).iterrows():
            report_lines.append(
                f"- {row['entity_a']} + {row['entity_b']}: {row['co_count']}"
            )
    else:
        report_lines.append("- No co-occurring entity pairs available.")

    report_lines.append("")

    report_lines.append("## 4. Per-Category Snapshot")
    if not per_category.empty:
        for category, group in per_category.groupby("category"):
            top_labels = group.sort_values("count", ascending=False).head(3)
            label_summary = ", ".join(
                f"{row['entity_label']}={row['count']}"
                for _, row in top_labels.iterrows()
            )
            report_lines.append(f"- {category}: {label_summary}")
    else:
        report_lines.append("- No per-category statistics available.")

    report_lines.append("")

    report_lines.append("## 5. Summary")
    report_lines.append(
        "The entity analysis shows that the climate corpus is strongly centered on "
        "dates, organizations, locations, numeric quantities, and percentages. "
        "Frequent DATE entities suggest that the articles emphasize climate timelines, "
        "targets, and reporting years such as 2030 and 2023. Frequent ORG and GPE "
        "entities show that climate discourse in this corpus is connected to institutions, "
        "countries, cities, and regions. The co-occurrence patterns help reveal which "
        "entities are discussed together inside the same articles, making it easier to "
        "identify relationships between climate actors, places, and policy targets."
    )

    return "\n".join(report_lines)



if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm")

    # Load and preprocess the corpus
    raw = load_corpus()
    if raw is not None:
        corpus = preprocess_corpus(raw)
        if corpus is not None:
            print(f"Corpus: {len(corpus)} articles")
            print(f"Languages: {corpus['language'].value_counts().to_dict()}")
            print(f"Categories: {corpus['category'].value_counts().to_dict()}")

            # Run NER on English rows
            entities = run_ner_pipeline(corpus, nlp)
            if entities is not None:
                print(f"\nExtracted {len(entities)} entities")

                # Aggregate statistics
                stats = aggregate_entity_stats(entities, corpus)
                if stats is not None:
                    print(f"\nLabel counts: {stats['label_counts']}")
                    print(f"\nTop 5 entities:")
                    print(stats["top_entities"].head())
                    print(f"\nPer-category counts (head):")
                    print(stats["per_category"].head())

                    # Visualize
                    visualize_entity_distribution(stats)
                    print("\nVisualization saved to entity_distribution.png")

                    # Generate report
                    report = generate_report(stats, stats.get("co_occurrence"))
                    if report is not None:
                        print(f"\n{'='*50}")
                        print(report)
