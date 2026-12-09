import argparse
from pathlib import Path

import pandas as pd
from bertopic import BERTopic
from bertopic.representation import TextGeneration
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
import transformers
from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    normalized_mutual_info_score,
    v_measure_score,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "Palta-Education_Data"
LABELED_FILES = (
    "Data_Structure.csv",
    "Introduction_to_Computers_and_Research.csv",
)
IRRELEVANT_FILE = "Irrelevant_Questions.csv"
GOLD_TOPIC_ALIASES = {
    "data": "Data",
    "presenation": "Presentation",
}


def load_education_data():
    frames = []
    for filename in LABELED_FILES:
        path = DATA_DIR / filename
        frame = pd.read_csv(path, encoding="utf-8-sig")
        required = {"Topic", "Score", "Questions"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        frame = frame.rename(columns={"Topic": "Gold_Topic"})
        frame["Source"] = path.stem
        frames.append(frame[["Questions", "Gold_Topic", "Score", "Source"]])

    irrelevant_path = DATA_DIR / IRRELEVANT_FILE
    irrelevant = pd.read_csv(irrelevant_path, encoding="latin1")
    if not {"Score", "Questions"}.issubset(irrelevant.columns):
        raise ValueError(f"{irrelevant_path} must contain Score and Questions columns")
    irrelevant["Gold_Topic"] = ""
    irrelevant["Source"] = irrelevant_path.stem
    frames.append(irrelevant[["Questions", "Gold_Topic", "Score", "Source"]])

    dataset = pd.concat(frames, ignore_index=True)
    dataset["Questions"] = (
        dataset["Questions"]
        .fillna("")
        .astype(str)
        .str.replace(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
    dataset["Gold_Topic"] = dataset["Gold_Topic"].fillna("").astype(str).str.strip()
    canonical_topics = dataset["Gold_Topic"].str.casefold().map(GOLD_TOPIC_ALIASES)
    dataset["Gold_Topic"] = canonical_topics.fillna(dataset["Gold_Topic"])
    dataset = dataset.loc[dataset["Questions"].ne("")].reset_index(drop=True)
    if dataset.empty:
        raise ValueError(f"No non-empty questions found in {DATA_DIR}")
    return dataset


def write_cluster_metrics(document_info, output_dir, nr_topics):
    labeled = document_info.loc[document_info["Gold_Topic"].ne("")].copy()
    if labeled.empty:
        raise ValueError("No manually labeled questions are available for evaluation")

    contingency = pd.crosstab(labeled["Topic"], labeled["Gold_Topic"])
    purity = contingency.max(axis=1).sum() / contingency.values.sum()
    topic_distribution = pd.crosstab(
        labeled["Topic"].astype(str) + " - " + labeled["CustomName"].astype(str),
        labeled["Gold_Topic"],
        normalize="index",
    )
    metrics = {
        "NMI": normalized_mutual_info_score(labeled["Gold_Topic"], labeled["Topic"]),
        "ARI": adjusted_rand_score(labeled["Gold_Topic"], labeled["Topic"]),
        "Homogeneity": homogeneity_score(labeled["Gold_Topic"], labeled["Topic"]),
        "Completeness": completeness_score(labeled["Gold_Topic"], labeled["Topic"]),
        "V-measure": v_measure_score(labeled["Gold_Topic"], labeled["Topic"]),
        "Purity": purity,
    }

    with (output_dir / "evaluation_metrics.txt").open("w", encoding="utf-8") as output:
        output.write(f"Documents modeled: {len(document_info)}\n")
        output.write(f"Labeled documents evaluated: {len(labeled)}\n")
        output.write(f"Distinct gold topics: {labeled['Gold_Topic'].nunique()}\n")
        output.write(f"Requested BERTopic topic count: {nr_topics}\n")
        output.write(f"BERTopic clusters (excluding outlier topic -1): "
                     f"{labeled.loc[labeled['Topic'] != -1, 'Topic'].nunique()}\n")
        for name, value in metrics.items():
            output.write(f"{name}: {value}\n")
        output.write("\nGold-topic distribution within each BERTopic cluster:\n")
        output.write(topic_distribution.round(3).to_string())
        output.write("\n")

    return metrics


def main():
    parser = argparse.ArgumentParser(
        description="Run fixed-topic BERTopic on the Palta education questions."
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        help="Directory for topic outputs and visualizations.",
    )
    parser.add_argument(
        "--nr-topics",
        type=int,
        required=True,
        help="Target number of topics.",
    )
    args = parser.parse_args()
    if args.nr_topics < 1:
        parser.error("--nr-topics must be a positive integer")

    output_dir = Path(
        args.output_dir
        if args.output_dir
        else ROOT / "education" / f"outlier_{args.nr_topics}"
    )
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_education_data()
    docs = dataset["Questions"].tolist()
    labeled_count = dataset["Gold_Topic"].ne("").sum()
    print(
        f"Loaded {len(docs)} questions "
        f"({labeled_count} labeled, {len(docs) - labeled_count} unlabeled)."
    )

    vectorizer_model = CountVectorizer(stop_words="english")
    model_id = str(ROOT / "llama2" / "Llama-2-7b-chat-hf")
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, local_files_only=True
    )
    model_llama = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, device_map="auto", local_files_only=True
    )
    model_llama.eval()
    generator = transformers.pipeline(
        model=model_llama,
        tokenizer=tokenizer,
        task="text-generation",
        temperature=0.1,
        max_new_tokens=100,
        repetition_penalty=1.1,
    )

    prompt = """
<s>[INST] <<SYS>>
You are a helpful, respectful and honest assistant for labeling topics.
<</SYS>>
[INST]
I have a topic that contains the following keywords: 'stack, LIFO, push, pop, data structure'.

Based on the information about the topic above, create a short label. Return only the label.
[/INST] Stack operations and LIFO behavior
[INST]
I have a topic that contains the following keywords: '[KEYWORDS]'.

Based on the information about the topic above, create a short label. Return only the label.
[/INST]
"""
    representation_model = {
        "Llama2": TextGeneration(generator, prompt=prompt),
    }

    sentence_model = SentenceTransformer(
        "all-MiniLM-L6-v2", cache_folder=str(ROOT / "models")
    )
    embeddings = sentence_model.encode(docs, show_progress_bar=True)

    topic_model = BERTopic(
        embedding_model=sentence_model,
        vectorizer_model=vectorizer_model,
        representation_model=representation_model,
        nr_topics=args.nr_topics,
        top_n_words=60,
        verbose=True,
    )
    topics, _ = topic_model.fit_transform(docs, embeddings)
    reduced_topics = topic_model.reduce_outliers(
        docs, topics, strategy="c-tf-idf", threshold=0.1
    )
    topic_model.update_topics(
        docs,
        topics=reduced_topics,
        vectorizer_model=vectorizer_model,
        top_n_words=60,
    )

    topic_info = topic_model.get_topic_info()
    labels = [item[0] for item in topic_info["Llama2"]]
    topic_model.set_topic_labels(labels)
    topic_info = topic_model.get_topic_info()
    document_info = topic_model.get_document_info(docs)
    document_info = pd.concat(
        [
            document_info.reset_index(drop=True),
            dataset[["Gold_Topic", "Score", "Source"]].reset_index(drop=True),
        ],
        axis=1,
    )
    topic_info = topic_info.drop(
        columns=["Representative_Docs"], errors="ignore"
    )
    document_info = document_info.drop(
        columns=["Representative_Docs", "Document"], errors="ignore"
    )

    topic_info.to_csv(output_dir / "llama_content_topic_info.tsv", sep="\t", index=False)
    document_info.to_csv(
        output_dir / "llama_content_document_info.tsv", sep="\t", index=False
    )
    metrics = write_cluster_metrics(document_info, output_dir, args.nr_topics)
    print(f"Saved topic and document information to {output_dir}")
    print(f"Evaluation metrics: {metrics}")

    topic_model.visualize_documents(docs).write_html(
        output_dir / "documents_visualization.html"
    )
    topic_model.visualize_hierarchy().write_html(
        output_dir / "topic_hierarchy.html"
    )
    topic_model.visualize_barchart().write_html(
        output_dir / "topics_barchart.html"
    )
    print(f"Saved visualizations to {output_dir}")


if __name__ == "__main__":
    main()
