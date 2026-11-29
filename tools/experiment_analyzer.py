
import argparse
import csv
import json
from pathlib import Path
from typing import Any


WORKSPACE_DIR = Path("/workspace")
EXPERIMENTS_DIR = WORKSPACE_DIR / "experiments"


def load_experiments(experiments_dir: Path):
    """各実験フォルダのresult.jsonを読み込む。"""
    experiments = []

    if not experiments_dir.exists():
        print(f"Experiment directory not found: {experiments_dir}")
        return experiments

    for result_path in sorted(
        experiments_dir.glob("experiment_*/result.json")
    ):
        try:
            with result_path.open("r", encoding="utf-8") as f:
                result = json.load(f)

            result["_directory"] = str(result_path.parent)
            experiments.append(result)

        except (json.JSONDecodeError, OSError) as e:
            print(f"[WARNING] Failed to load {result_path}: {e}")

    return experiments


def flatten_dict(data: dict, prefix: str = "") -> dict:
    """ネストした辞書をCSV向けにフラット化する。"""
    flattened = {}

    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            flattened.update(flatten_dict(value, name))
        elif isinstance(value, (list, tuple)):
            flattened[name] = json.dumps(value, ensure_ascii=False)
        else:
            flattened[name] = value

    return flattened


def create_records(experiments: list) -> list:
    """実験データを比較しやすいレコード形式に変換する。"""
    records = []

    for exp in experiments:
        hyperparameters = exp.get("hyperparameters", {})
        metrics = exp.get("metrics", {})

        record = {
            "experiment_id": exp.get("experiment_id"),
            "status": exp.get("status"),
            "duration_seconds": exp.get("duration_seconds"),
            "return_code": exp.get("return_code"),
        }

        record.update(
            flatten_dict(hyperparameters, "hp")
        )
        record.update(
            flatten_dict(metrics, "metric")
        )

        records.append(record)

    return records


def find_metric(record: dict, keyword: str):
    """指定キーワードを含む数値指標を探す。"""
    for key, value in record.items():
        if keyword.lower() not in key.lower():
            continue

        if isinstance(value, (int, float)):
            return float(value)

    return None


def get_best_experiment(records: list, metric: str, mode: str):
    """指定指標で最良の実験を取得する。"""
    candidates = []

    for record in records:
        if record.get("status") != "completed":
            continue

        value = find_metric(record, metric)

        if value is not None:
            candidates.append((value, record))

    if not candidates:
        return None

    if mode == "max":
        return max(candidates, key=lambda x: x[0])[1]

    return min(candidates, key=lambda x: x[0])[1]


def export_csv(records: list, output_path: Path):
    """全実験結果をCSVに出力する。"""
    if not records:
        print("[WARNING] No experiment records to export.")
        return

    columns = sorted({
        key
        for record in records
        for key in record.keys()
    })

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=columns,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"CSV exported: {output_path}")


def print_experiment_table(records: list):
    """実験結果の概要を表示する。"""
    if not records:
        print("No experiments found.")
        return

    print()
    print("=" * 100)
    print("EXPERIMENT HISTORY")
    print("=" * 100)

    for record in records:
        print(f"\nExperiment: {record.get('experiment_id')}")
        print(f"  Status:   {record.get('status')}")
        print(f"  Duration: {record.get('duration_seconds')} sec")

        print("  Hyperparameters:")
        for key, value in record.items():
            if key.startswith("hp."):
                print(f"    {key[3:]}: {value}")

        print("  Metrics:")
        for key, value in record.items():
            if key.startswith("metric."):
                print(f"    {key[7:]}: {value}")

    print()
    print("=" * 100)


def print_best_result(records: list):
    """mAP最大とValidation Loss最小の実験を表示する。"""
    best_map = get_best_experiment(
        records,
        metric="map",
        mode="max"
    )

    best_loss = get_best_experiment(
        records,
        metric="val_loss",
        mode="min"
    )

    print("\n" + "=" * 100)
    print("BEST EXPERIMENTS")
    print("=" * 100)

    if best_map:
        print("\n[Best mAP]")
        print(f"  Experiment: {best_map.get('experiment_id')}")
        print(f"  mAP:        {find_metric(best_map, 'map')}")

    else:
        print("\n[Best mAP] No valid result found.")

    if best_loss:
        print("\n[Best Validation Loss]")
        print(f"  Experiment: {best_loss.get('experiment_id')}")
        print(f"  val_loss:   {find_metric(best_loss, 'val_loss')}")

    else:
        print("\n[Best Validation Loss] No valid result found.")

    print("=" * 100)


def save_summary(records: list, output_path: Path):
    """分析結果をJSONで保存する。"""
    summary = {
        "num_experiments": len(records),
        "num_completed": sum(
            1 for r in records if r.get("status") == "completed"
        ),
        "num_failed": sum(
            1 for r in records if r.get("status") != "completed"
        ),
        "best_map": get_best_experiment(
            records, "map", "max"
        ),
        "best_val_loss": get_best_experiment(
            records, "val_loss", "min"
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(
            summary,
            f,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print(f"Summary exported: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Analyze MMPretrain experiments"
    )

    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=EXPERIMENTS_DIR
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WORKSPACE_DIR / "analysis"
    )

    args = parser.parse_args()

    experiments = load_experiments(args.experiments_dir)
    records = create_records(experiments)

    print(f"Loaded experiments: {len(experiments)}")

    print_experiment_table(records)
    print_best_result(records)

    export_csv(
        records,
        args.output_dir / "experiment_history.csv"
    )

    save_summary(
        records,
        args.output_dir / "experiment_summary.json"
    )


if __name__ == "__main__":
    main()