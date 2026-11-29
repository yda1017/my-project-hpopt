import argparse
import shutil
from datetime import datetime
from pathlib import Path

from llm_optimizer import load_config


WORKSPACE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = WORKSPACE_DIR / "configs" / "hpo_config.yaml"


def archive_experiments(config, dry_run=False):
    """実験結果と分析結果を日時付きディレクトリにアーカイブする。"""

    experiments_dir = Path(config["experiment"]["experiments_dir"])
    analysis_dir = Path(config["experiment"]["output_dir"])

    targets = {
        "experiments": experiments_dir,
        "analysis": analysis_dir,
    }

    existing_targets = {
        name: path
        for name, path in targets.items()
        if path.exists()
    }

    if not existing_targets:
        print("[ARCHIVE] No experiment data to archive.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    archive_root = WORKSPACE_DIR / "archive"
    archive_dir = archive_root / timestamp

    print("[ARCHIVE] The following directories will be archived:")

    for name, source in existing_targets.items():
        print(f"  {source} -> {archive_dir / name}")

    if dry_run:
        print("[ARCHIVE] Dry-run mode. No files were changed.")
        return

    archive_root.mkdir(parents=True, exist_ok=True)
    archive_dir.mkdir(exist_ok=False)

    try:
        for name, source in existing_targets.items():
            destination = archive_dir / name
            shutil.move(str(source), str(destination))
            print(f"[ARCHIVE] Archived: {source}")

    except Exception:
        print(
            "[ARCHIVE] ERROR: Archive was interrupted. "
            f"Check the partially created directory: {archive_dir}"
        )
        raise

    print(f"[ARCHIVE] Completed: {archive_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Archive HPO experiment results."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Path to HPO YAML configuration.",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show archive targets without moving files.",
    )

    args = parser.parse_args()

    config = load_config(str(args.config))

    archive_experiments(
        config,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
