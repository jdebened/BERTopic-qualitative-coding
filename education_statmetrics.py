import argparse
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
METRICS = (
    "NMI",
    "ARI",
    "Homogeneity",
    "Completeness",
    "V-measure",
    "Purity",
)
REPORT_FIELDS = {
    "Documents modeled": ("Documents_Modeled", int),
    "Labeled documents evaluated": ("Labeled_Documents_Evaluated", int),
    "Distinct gold topics": ("Distinct_Gold_Topics", int),
    "BERTopic clusters (excluding outlier topic -1)": ("BERTopic_Clusters", int),
}


def read_metrics(report_path):
    values = {}
    with report_path.open(encoding="utf-8") as report:
        for line in report:
            line = line.strip()
            if line.startswith("Gold-topic distribution"):
                break
            if ":" not in line:
                continue
            name, value = line.split(":", 1)
            name = name.strip()
            value = value.strip()
            if name in REPORT_FIELDS:
                column, converter = REPORT_FIELDS[name]
                values[column] = converter(value)
            elif name in METRICS:
                values[name] = float(value)
            elif name == "Requested BERTopic topic count":
                values["Requested_Topics"] = value

    required = {
        "Documents_Modeled",
        "Labeled_Documents_Evaluated",
        "Distinct_Gold_Topics",
        "BERTopic_Clusters",
        *METRICS,
    }
    missing = required.difference(values)
    if missing:
        raise ValueError(
            f"{report_path} is missing metric fields: {sorted(missing)}"
        )
    return values


def main():
    parser = argparse.ArgumentParser(
        description="Summarize education BERTopic metrics across completed runs."
    )
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=str(ROOT / "education"),
        help="Directory containing outlier_* run folders.",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = ROOT / results_dir

    reports = list(results_dir.glob("outlier_*/evaluation_metrics.txt"))
    if not reports:
        raise FileNotFoundError(
            f"No evaluation_metrics.txt files found under {results_dir}/outlier_*"
        )

    rows = []
    for report_path in reports:
        run_name = report_path.parent.name[len("outlier_") :]
        metrics = read_metrics(report_path)
        metrics["Run"] = run_name
        metrics.setdefault("Requested_Topics", run_name)
        rows.append(metrics)

    def run_sort_key(row):
        run = row["Run"].strip()
        if run.isdigit():
            return (0, int(run))
        if run == "variable":
            return (2, "")
        return (1, run.casefold())

    rows.sort(key=run_sort_key)
    summary = pd.DataFrame(rows)
    columns = [
        "Run",
        "Requested_Topics",
        "Documents_Modeled",
        "Labeled_Documents_Evaluated",
        "Distinct_Gold_Topics",
        "BERTopic_Clusters",
        *METRICS,
    ]
    output_path = results_dir / "evaluation_summary.tsv"
    summary[columns].to_csv(output_path, sep="\t", index=False)
    print(f"Saved metrics summary to {output_path}")
    print(summary[columns].to_string(index=False))


if __name__ == "__main__":
    main()
