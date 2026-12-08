"""Helpers shared by the command-line evaluation scripts."""
from pathlib import Path

import numpy as np

SUPPORTED_EXTENSIONS = {".wav", ".flac"}


def find_clips(folder):
    """All WAV/FLAC files under folder, sorted."""

    return sorted(
        p for p in Path(folder).rglob("*")
        if p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def safe_name(text):
    """Turn a codec label such as 'MP3 (64k)' into a folder name."""

    cleaned = "".join(
        c if c.isalnum() or c in "-_." else "_" for c in str(text)
    )

    return cleaned.strip("_") or "codec"


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and np.isfinite(value)
    )


def summarize(rows):
    """Per-codec mean and median of every numeric column.

    Only rows with Status == 'ok' are used. Returns a list of flat dicts.
    """

    groups = {}

    for row in rows:
        if row.get("Status") == "ok":
            groups.setdefault(row["Codec"], []).append(row)

    summary = []

    for codec, items in groups.items():
        columns = list(dict.fromkeys(k for r in items for k in r))

        for statistic, fn in (("mean", np.mean), ("median", np.median)):
            out = {
                "Codec": codec,
                "Family": items[0].get("Family", ""),
                "Statistic": statistic,
                "Clips": len(items),
            }

            for column in columns:
                values = [r[column] for r in items if _is_number(r.get(column))]

                if values:
                    out[column] = float(fn(values))

            summary.append(out)

    return summary


def print_table(rows, columns):
    """Print dict rows as an aligned text table.

    columns: list of (header, key, format_spec). Missing values show '-'.
    """

    cells = [[header for header, _, _ in columns]]

    for row in rows:
        line = []

        for _, key, spec in columns:
            value = row.get(key)

            if value is None:
                line.append("-")
            elif _is_number(value):
                line.append(format(value, spec))
            else:
                line.append(str(value))

        cells.append(line)

    widths = [max(len(c[i]) for c in cells) for i in range(len(columns))]

    for n, line in enumerate(cells):
        print("  ".join(c.ljust(w) for c, w in zip(line, widths)))

        if n == 0:
            print("  ".join("-" * w for w in widths))