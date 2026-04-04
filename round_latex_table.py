#!/usr/bin/env python3
"""Round numeric values in LaTeX table cells to a fixed number of decimals.

The script only edits columns after the first `&` on LaTeX table rows, so the
method-name column is preserved.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


FLOAT_RE = re.compile(r"(?<![\w.])[+-]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][+-]?\d+)?")


def format_number(match: re.Match[str], digits: int) -> str:
    value = float(match.group(0))
    rounded = round(value, digits)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:.{digits}f}"


def round_cell(cell: str, digits: int) -> str:
    return FLOAT_RE.sub(lambda m: format_number(m, digits), cell)


def process_latex(text: str, digits: int) -> str:
    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []

    for line in lines:
        stripped = line.rstrip()
        if "&" in line and stripped.endswith(r"\\"):
            parts = line.split("&")
            if len(parts) > 1:
                first_col = parts[0]
                other_cols = [round_cell(part, digits) for part in parts[1:]]
                line = "&".join([first_col, *other_cols])
        out_lines.append(line)

    return "".join(out_lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Round numeric values in LaTeX table cells."
    )
    parser.add_argument(
        "input",
        nargs="?",
        help="Input .tex file. If omitted, read from stdin.",
    )
    parser.add_argument(
        "-o",
        "--output",
        help="Output path. If omitted, write to stdout.",
    )
    parser.add_argument(
        "-d",
        "--digits",
        type=int,
        default=2,
        help="Decimal places to keep (default: 2).",
    )
    parser.add_argument(
        "-i",
        "--inplace",
        action="store_true",
        help="Rewrite the input file in place.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.digits < 0:
        raise ValueError("--digits must be >= 0")

    if args.inplace and not args.input:
        raise ValueError("--inplace requires an input file path")
    if args.inplace and args.output:
        raise ValueError("Use either --inplace or --output, not both")

    if args.input:
        text = Path(args.input).read_text(encoding="utf-8")
    else:
        text = sys.stdin.read()

    formatted = process_latex(text, args.digits)

    if args.inplace:
        Path(args.input).write_text(formatted, encoding="utf-8")
    elif args.output:
        Path(args.output).write_text(formatted, encoding="utf-8")
    else:
        sys.stdout.write(formatted)


if __name__ == "__main__":
    main()
