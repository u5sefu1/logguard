"""
logguard: Zero-config log anomaly detector.

Point it at any log file. It finds anomalous lines using TF-IDF + Isolation Forest,
clusters them into groups, and prints a ranked report.
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# Log formats
# ---------------------------------------------------------------------------

FORMATS: dict[str, re.Pattern] = {
    "nginx": re.compile(
        r'(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<time>[^\]]+)\]\s+'
        r'"(?P<method>\S+)?\s*(?P<path>\S+)?\s*(?P<proto>[^"]+)?"\s+'
        r'(?P<status>\d{3})\s+(?P<size>\S+)'
    ),
    "python": re.compile(
        r'(?P<time>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}[,.]?\d*)\s+'
        r'(?P<level>DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+'
        r'(?P<logger>\S+)\s+-\s+(?P<message>.+)'
    ),
    "syslog": re.compile(
        r'(?P<time>\w{3}\s+\d+\s+\d{2}:\d{2}:\d{2})\s+'
        r'(?P<host>\S+)\s+(?P<process>[^:]+):\s+(?P<message>.+)'
    ),
    "generic": re.compile(r'(?P<message>.+)'),
}

# Tokens we strip before vectorisation (timestamps, IPs, numbers, hashes)
_NOISE = re.compile(
    r'\b(?:\d{1,3}\.){3}\d{1,3}\b'     # IPv4
    r'|\b[0-9a-f]{8,}\b'               # hex hashes / UUIDs
    r'|\b\d{4}[-/]\d{2}[-/]\d{2}\b'   # dates
    r'|\b\d{2}:\d{2}(:\d{2})?\b'      # times
    r'|\b\d+\b'                        # bare numbers
    r'|"[^"]{0,120}"'                  # quoted strings
    r"|'[^']{0,120}'"
)


@dataclass
class LogEntry:
    lineno: int
    raw: str
    message: str
    level: str = ""
    extra: dict = field(default_factory=dict)


def _parse_line(lineno: int, line: str, fmt: re.Pattern) -> LogEntry:
    m = fmt.match(line.strip())
    if not m:
        return LogEntry(lineno=lineno, raw=line, message=line.strip())
    groups = m.groupdict()
    message = groups.get("message") or line.strip()
    level = groups.get("level", "").upper()
    extra = {k: v for k, v in groups.items() if k not in ("message", "level")}
    return LogEntry(lineno=lineno, raw=line, message=message, level=level, extra=extra)


def parse_file(path: str, fmt_name: str = "auto") -> list[LogEntry]:
    text = Path(path).read_text(errors="replace")
    lines = text.splitlines()

    if fmt_name == "auto":
        fmt_name = _detect_format(lines[:200])

    pattern = FORMATS.get(fmt_name, FORMATS["generic"])
    entries = [_parse_line(i + 1, ln, pattern) for i, ln in enumerate(lines) if ln.strip()]
    return entries


def _detect_format(sample: list[str]) -> str:
    """Guess log format from first N lines."""
    blob = "\n".join(sample)
    if re.search(r'"\s*(GET|POST|PUT|DELETE|PATCH|HEAD)', blob):
        return "nginx"
    if re.search(r'\b(DEBUG|INFO|WARNING|ERROR|CRITICAL)\b', blob):
        return "python"
    if re.search(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d', blob):
        return "syslog"
    return "generic"


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------

def _normalise_message(msg: str) -> str:
    return _NOISE.sub(" N ", msg).lower()


def _template(msg: str) -> str:
    """Convert a log message to a pattern template by collapsing variable tokens.

    Two lines are considered the 'same' if they match the same template.
    Templates are the basis of anomaly detection: lines whose template
    appears very rarely are anomalies.
    """
    s = msg.lower()
    s = re.sub(r'\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b', '<IP>', s)
    s = re.sub(r'[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}', '<UUID>', s)
    s = re.sub(r'\b[0-9a-f]{16,}\b', '<HEX>', s)
    s = re.sub(r'\b\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?Z?\b', '<TS>', s)
    s = re.sub(r'\b\d{4}[-/]\d{2}[-/]\d{2}\b', '<DATE>', s)
    s = re.sub(r'\b\d{2}:\d{2}(?::\d{2})?\b', '<TIME>', s)
    s = re.sub(r'"[^"]{0,200}"', '<STR>', s)
    s = re.sub(r"'[^']{0,200}'", '<STR>', s)
    s = re.sub(r'\b\w*\d+\w*\b', '<N>', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def detect_anomalies(
    entries: list[LogEntry],
    contamination: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (scores, labels) where:
      labels: -1 = anomaly, 1 = normal
      scores: raw anomaly score (lower = more anomalous)

    Strategy: hybrid of template frequency + TF-IDF embedding.

    1. Each message is reduced to a structural template (volatile tokens replaced).
    2. Templates are counted. Rare templates are strong anomaly signals.
    3. TF-IDF + SVD embedding captures semantic distance from the majority.
    4. Both signals are combined into a final score.
    """
    from collections import Counter

    messages = [_normalise_message(e.message) for e in entries]
    templates = [_template(e.message) for e in entries]

    # --- Signal 1: template rarity score ---
    template_counts = Counter(templates)
    n = len(entries)
    # Rarity: -log(freq/total). Rare template → high rarity.
    rarity = np.array([-np.log(template_counts[t] / n + 1e-9) for t in templates])
    rarity_norm = (rarity - rarity.min()) / (rarity.max() - rarity.min() + 1e-9)

    # --- Signal 2: TF-IDF + SVD embedding ---
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=1, max_features=8000, sublinear_tf=True
    )
    X = vectorizer.fit_transform(messages)
    n_components = min(50, X.shape[1] - 1, X.shape[0] - 1)
    X_svd = TruncatedSVD(n_components=n_components, random_state=42).fit_transform(X)

    clf = IsolationForest(n_estimators=300, contamination=contamination,
                          random_state=42, n_jobs=-1)
    clf.fit(X_svd)
    if_scores = clf.decision_function(X_svd)
    if_norm = (if_scores.max() - if_scores) / (if_scores.max() - if_scores.min() + 1e-9)

    # --- Combined score: high means more anomalous ---
    combined = 0.65 * rarity_norm + 0.35 * if_norm

    # Determine threshold at (1 - contamination) percentile
    threshold = np.percentile(combined, (1 - contamination) * 100)
    labels = np.where(combined >= threshold, -1, 1)

    # Return scores inverted so that lower = more normal (matches sklearn convention)
    scores = -combined
    return scores, labels


def cluster_anomalies(
    entries: list[LogEntry],
    indices: list[int],
    scores: np.ndarray,
) -> dict[int, list[int]]:
    """Cluster anomalous entries by message similarity (DBSCAN)."""
    if len(indices) < 2:
        return {0: indices}

    messages = [_normalise_message(entries[i].message) for i in indices]
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=2000)
    try:
        X = vec.fit_transform(messages)
    except ValueError:
        return {0: indices}

    db = DBSCAN(eps=0.5, min_samples=2, metric="cosine")
    cluster_labels = db.fit_predict(X)

    groups: dict[int, list[int]] = {}
    for local_i, cl in enumerate(cluster_labels):
        groups.setdefault(int(cl), []).append(indices[local_i])

    return groups


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

_SEVERITY_COLOR = {
    "ERROR": "\033[91m",
    "CRITICAL": "\033[95m",
    "WARNING": "\033[93m",
    "": "\033[0m",
}
_RESET = "\033[0m"
_BOLD = "\033[1m"


def _severity_tag(level: str) -> str:
    color = _SEVERITY_COLOR.get(level, "\033[0m")
    return f"{color}[{level or 'LOG'}]{_RESET}" if level else "[LOG]"


def print_report(
    entries: list[LogEntry],
    scores: np.ndarray,
    labels: np.ndarray,
    top_n: int = 30,
    no_color: bool = False,
    output_file: Optional[str] = None,
) -> None:
    anomaly_idx = [i for i, l in enumerate(labels) if l == -1]
    if not anomaly_idx:
        print("No anomalies detected.")
        return

    ranked = sorted(anomaly_idx, key=lambda i: scores[i])
    clusters = cluster_anomalies(entries, ranked, scores)

    lines: list[str] = []
    lines.append(f"\nlogguard — Anomaly Report")
    lines.append(f"{'─' * 60}")
    lines.append(f"  Total log lines  : {len(entries)}")
    lines.append(f"  Anomalies found  : {len(anomaly_idx)}")
    lines.append(f"  Anomaly clusters : {len([k for k in clusters if k != -1]) + (1 if -1 in clusters else 0)}")
    lines.append("")

    shown = 0
    cluster_order = sorted(clusters.keys(), key=lambda k: min(scores[i] for i in clusters[k]))

    for cid in cluster_order:
        if shown >= top_n:
            break
        members = clusters[cid]
        label = "Cluster" if cid >= 0 else "Isolated"
        lines.append(f"  {_BOLD}{label} {'#' + str(cid + 1) if cid >= 0 else ''} — {len(members)} line(s){_RESET}")

        # Show the most anomalous representative first
        rep_members = sorted(members, key=lambda i: scores[i])
        printed = 0
        for i in rep_members:
            if shown >= top_n:
                break
            e = entries[i]
            score_bar = "▓" * max(1, int((1 - (scores[i] - scores.min()) / (scores.max() - scores.min() + 1e-9)) * 12))
            level_tag = _severity_tag(e.level) if not no_color else f"[{e.level or 'LOG'}]"
            msg = textwrap.shorten(e.message, width=120, placeholder="...")
            lines.append(f"    L{e.lineno:<6} {score_bar:<12} {level_tag} {msg}")
            shown += 1
            printed += 1

        remaining = len(members) - printed
        if remaining > 0:
            lines.append(f"    ... and {remaining} more similar lines")
        lines.append("")

    output = "\n".join(lines)
    if output_file:
        Path(output_file).write_text(output)
        print(f"Report written to '{output_file}'")
    else:
        print(output)


def export_csv(
    entries: list[LogEntry],
    scores: np.ndarray,
    labels: np.ndarray,
    path: str,
) -> None:
    rows = []
    for i, e in enumerate(entries):
        rows.append({
            "lineno": e.lineno,
            "anomaly": labels[i] == -1,
            "score": round(float(scores[i]), 6),
            "level": e.level,
            "message": e.message,
        })
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Full results exported to '{path}'")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="logguard",
        description="Zero-config log anomaly detector powered by TF-IDF + Isolation Forest.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python logguard.py scan app.log
  python logguard.py scan /var/log/nginx/access.log --format nginx --contamination 0.02
  python logguard.py scan error.log --top 50 --csv results.csv
  python logguard.py scan combined.log --no-color --output report.txt
        """,
    )

    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan", help="Scan a log file for anomalies")
    s.add_argument("file", help="Path to log file")
    s.add_argument(
        "--format",
        choices=["auto", "nginx", "python", "syslog", "generic"],
        default="auto",
        help="Log format (default: auto-detect)",
    )
    s.add_argument(
        "--contamination",
        type=float,
        default=0.05,
        metavar="FLOAT",
        help="Expected fraction of anomalies, 0.01–0.5 (default: 0.05)",
    )
    s.add_argument("--top", type=int, default=40, help="Max anomalies to display (default: 40)")
    s.add_argument("--csv", default=None, metavar="FILE.csv", help="Export full scored results to CSV")
    s.add_argument("--output", default=None, metavar="FILE.txt", help="Save report to text file")
    s.add_argument("--no-color", action="store_true", help="Disable ANSI color codes")

    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    if args.cmd == "scan":
        if not Path(args.file).exists():
            sys.exit(f"File not found: {args.file}")

        print(f"Parsing '{args.file}'...")
        entries = parse_file(args.file, fmt_name=args.format)
        if len(entries) < 10:
            sys.exit("Too few log lines to perform anomaly detection (need at least 10).")

        print(f"  {len(entries)} entries parsed. Running anomaly detection...")
        scores, labels = detect_anomalies(entries, contamination=args.contamination)

        print_report(
            entries, scores, labels,
            top_n=args.top,
            no_color=args.no_color,
            output_file=args.output,
        )

        if args.csv:
            export_csv(entries, scores, labels, args.csv)


if __name__ == "__main__":
    main()
