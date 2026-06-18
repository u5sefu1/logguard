# logguard

A zero-configuration log anomaly detector. Point it at any log file and it finds lines that deviate from the normal pattern — no rules, no thresholds to define, no prior knowledge of what "normal" looks like.

Works with nginx access logs, Python application logs, syslog, and arbitrary text logs.

## How it works

1. Every log line is normalised: timestamps, IP addresses, numbers, and hex strings are replaced with a placeholder so the model focuses on structure and vocabulary, not volatile values.
2. Lines are vectorised with TF-IDF (unigrams + bigrams) to produce a sparse representation of each line's textual pattern.
3. Isolation Forest isolates anomalous lines — entries whose patterns are rare across the file are scored as anomalies.
4. DBSCAN clusters similar anomalies together so the report groups related issues rather than listing hundreds of identical lines separately.

No training data required. The model learns "normal" from the file itself.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# Scan any log file — format is auto-detected
python logguard.py scan app.log

# Nginx access log with a tighter anomaly threshold
python logguard.py scan /var/log/nginx/access.log --format nginx --contamination 0.02

# Export full scored results to CSV for further analysis
python logguard.py scan error.log --csv results.csv

# Save report to a file (no color codes)
python logguard.py scan combined.log --no-color --output report.txt

# Generate a sample log to try the tool immediately
python generate_sample_log.py
python logguard.py scan sample_app.log
```

## Example Output

```
logguard — Anomaly Report
────────────────────────────────────────────────────────────
  Total log lines  : 915
  Anomalies found  : 46
  Anomaly clusters : 4

  Cluster #1 — 3 line(s)
    L0437   ▓▓▓▓▓▓▓▓▓▓▓▓  [ERROR] CRITICAL: Database connection pool exhausted — all 50 connections in use
    L0612   ▓▓▓▓▓▓▓▓▓▓▓   [ERROR] Redis connection refused after 5 retries — falling back to DB
    L0801   ▓▓▓▓▓▓▓▓▓▓    [ERROR] Disk write failed: /var/data/uploads — no space left on device

  Cluster #2 — 2 line(s)
    L0238   ▓▓▓▓▓▓▓▓▓▓▓▓  [ERROR] Repeated login failure for user admin from IP 185.220.101.47 (attempt 247)
    L0519   ▓▓▓▓▓▓▓▓▓▓    [ERROR] Authentication token forged or tampered — request rejected
```

## Supported Log Formats

| Format    | Description                                          |
|-----------|------------------------------------------------------|
| `auto`    | Detect format from file content (default)            |
| `nginx`   | Nginx combined access log                            |
| `python`  | Python `logging` module output                       |
| `syslog`  | Standard Unix syslog format                          |
| `generic` | Any text file — treats the entire line as the message|

## CLI Reference

```
python logguard.py scan <file> [options]

Options:
  --format        Log format: auto, nginx, python, syslog, generic (default: auto)
  --contamination Expected fraction of anomalies, e.g. 0.02 for 2% (default: 0.05)
  --top           Maximum number of anomalous lines to display (default: 40)
  --csv FILE      Export all lines with anomaly scores to CSV
  --output FILE   Write report to a text file instead of stdout
  --no-color      Disable ANSI color codes in output
```

## Tuning

- **`--contamination`** controls sensitivity. Lower values (e.g. `0.01`) flag only the most extreme outliers. Higher values (e.g. `0.15`) cast a wider net. A good starting point for production logs is `0.02`–`0.05`.
- For very large log files (>100k lines), consider splitting by time window or using `--format` explicitly to skip auto-detection.

## License

MIT
