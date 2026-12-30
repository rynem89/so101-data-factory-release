#!/usr/bin/env python3
"""Validate all benchmark result records under results/*.json and optionally render summary table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bimanual_so101.evaluation.results_schema import (
    load_and_validate_all_results,
    render_headline_markdown_table,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--markdown", action="store_true", help="Print headline Markdown table instead of JSON.")
    args = parser.parse_args(argv)

    report = load_and_validate_all_results(args.results_dir)
    if args.markdown:
        print(render_headline_markdown_table(report["records"]))
    else:
        print(
            json.dumps(
                {
                    "valid": report["valid"],
                    "file_count": report["file_count"],
                    "errors": report["errors"],
                    "record_ids": [r["record_id"] for r in report["records"]],
                },
                indent=2,
            )
        )
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
