import argparse
from pathlib import Path

import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Palta-Education_Data"
LABELED_FILES = (
    "Data_Structure.csv",
    "Introduction_to_Computers_and_Research.csv",
)
IRRELEVANT_FILE = "Irrelevant_Questions.csv"


def load_questions():
    frames = []
    for filename in LABELED_FILES:
        path = DATA_DIR / filename
        frame = pd.read_csv(path, encoding="utf-8-sig")
        if "Questions" not in frame.columns:
            raise ValueError(f"{path} does not contain a Questions column")
        frame["Source"] = path.stem
        frames.append(frame[["Questions", "Source"]])

    irrelevant_path = DATA_DIR / IRRELEVANT_FILE
    irrelevant = pd.read_csv(irrelevant_path, encoding="latin1")
    if "Questions" not in irrelevant.columns:
        raise ValueError(f"{irrelevant_path} does not contain a Questions column")
    irrelevant["Source"] = irrelevant_path.stem
    frames.append(irrelevant[["Questions", "Source"]])

    dataset = pd.concat(frames, ignore_index=True)
    dataset["Question"] = (
        dataset["Questions"]
        .fillna("")
        .astype(str)
        .str.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    dataset = dataset.loc[dataset["Question"].ne("")].reset_index(drop=True)
    return dataset[["Question", "Source"]]


def main():
    parser = argparse.ArgumentParser(
        description="Score cosine alignment between education topic labels and questions."
    )
    parser.add_argument(
        "run_dir",
        nargs="?",
        default=str(ROOT / "education" / "outlier_15"),
        help="BERTopic output folder (defaults to education/outlier_15).",
    )
    parser.add_argument(
        "--output-dir",
        help="Output folder (defaults to <run_dir>_sim).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="CPU encoding batch size.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    run_dir = Path(args.run_dir)
    if not run_dir.is_absolute():
        run_dir = ROOT / run_dir
    output_dir = Path(args.output_dir) if args.output_dir else run_dir.with_name(f"{run_dir.name}_sim")
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    document_info_path = run_dir / "llama_content_document_info.tsv"
    if not document_info_path.is_file():
        raise FileNotFoundError(f"Document info TSV not found: {document_info_path}")
    document_info = pd.read_csv(document_info_path, sep="\t")
    required_columns = {"Topic", "CustomName"}
    missing_columns = required_columns.difference(document_info.columns)
    if missing_columns:
        raise ValueError(
            f"{document_info_path} is missing columns: {sorted(missing_columns)}"
        )

    dataset = load_questions()
    if len(dataset) != len(document_info):
        raise ValueError(
            f"Question/document count mismatch: {len(dataset)} questions from CSVs, "
            f"{len(document_info)} rows in {document_info_path}"
        )

    labels = document_info["CustomName"].fillna("").astype(str).str.strip()
    if labels.eq("").any():
        raise ValueError(
            f"Found {int(labels.eq('').sum())} documents without a CustomName topic label"
        )
    questions = dataset["Question"].tolist()
    if any(not question for question in questions):
        raise ValueError("Found an empty question after preprocessing")

    topic_labels = (
        document_info[["Topic", "CustomName"]]
        .drop_duplicates()
        .sort_values("Topic")
        .reset_index(drop=True)
    )
    labels_by_topic = document_info.groupby("Topic")["CustomName"].nunique()
    if labels_by_topic.gt(1).any():
        raise ValueError("A BERTopic topic is associated with multiple CustomName labels")

    model_path = ROOT / "sentence-transformers" / "all-MiniLM-L6-v2"
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local sentence-transformer model not found: {model_path}")
    model = SentenceTransformer(
        str(model_path),
        device="cpu",
        cache_folder=str(ROOT / "models"),
    )

    topic_texts = topic_labels["CustomName"].tolist()
    print(f"Encoding {len(topic_texts)} unique topic labels on CPU...")
    topic_embeddings = model.encode(
        topic_texts,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        device="cpu",
    )
    print(f"Encoding {len(questions)} questions on CPU...")
    question_embeddings = model.encode(
        questions,
        batch_size=args.batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        device="cpu",
    )

    embedding_by_topic = dict(zip(topic_labels["Topic"], topic_embeddings))
    per_document_topic_embeddings = [
        embedding_by_topic[topic] for topic in document_info["Topic"]
    ]
    scores = (question_embeddings * per_document_topic_embeddings).sum(axis=1)

    detailed = document_info.copy()
    detailed.insert(0, "Question", questions)
    detailed.insert(1, "Question_Source", dataset["Source"].tolist())
    detailed["Question_Alignment_Score"] = scores
    detailed.to_csv(output_dir / "detailed_evaluation.tsv", sep="\t", index=False)

    detailed["Is_Labeled"] = (
        detailed["Gold_Topic"].fillna("").astype(str).str.strip().ne("")
        if "Gold_Topic" in detailed.columns
        else False
    )
    topic_report = (
        detailed.groupby("Topic", sort=True)
        .agg(
            TopicName=("CustomName", "first"),
            Question_Alignment_Score=("Question_Alignment_Score", "mean"),
            Alignment_Median=("Question_Alignment_Score", "median"),
            Doc_Count=("Question_Alignment_Score", "size"),
            Labeled_Doc_Count=("Is_Labeled", "sum"),
        )
        .reset_index()
    )
    topic_report.to_csv(output_dir / "topic_report.tsv", sep="\t", index=False)

    print(f"Mean question-label alignment: {scores.mean():.4f}")
    print(f"Per-topic report saved to {output_dir / 'topic_report.tsv'}")
    print(f"Per-question scores saved to {output_dir / 'detailed_evaluation.tsv'}")


if __name__ == "__main__":
    main()
