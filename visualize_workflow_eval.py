from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from workflow_evals.visualization import WINDOW_OPTIONS, write_html_report  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build an interactive workflow reliability visualization from summary.csv files."
    )
    parser.add_argument(
        "--summary-csv",
        action="append",
        required=True,
        type=Path,
        help="Path to a workflow eval summary.csv. Repeat to combine sweeps.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="HTML output path. Defaults to a timestamped /private/tmp report.",
    )
    parser.add_argument(
        "--window-depths",
        type=int,
        default=9,
        choices=WINDOW_OPTIONS,
        help="Centered rolling window size in depth points.",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        help="Only include summary rows at or below this executed depth.",
    )
    parser.add_argument(
        "--title",
        default="Sequential Workflow Reliability vs Executed Steps",
    )
    args = parser.parse_args()

    missing = [path for path in args.summary_csv if not path.exists()]
    if missing:
        raise SystemExit(f"Missing summary CSV: {', '.join(str(path) for path in missing)}")

    output = args.output or Path("/private/tmp") / (
        "workflow_reliability_"
        f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.html"
    )
    write_html_report(
        summary_csvs=args.summary_csv,
        output_path=output,
        window_depths=args.window_depths,
        title=args.title,
        max_depth=args.max_depth,
    )
    print(f"Wrote workflow reliability report to {output}")


if __name__ == "__main__":
    main()
