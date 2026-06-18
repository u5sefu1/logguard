"""
Generates a realistic synthetic application log for testing logguard.
Contains normal INFO/DEBUG lines and a handful of injected anomalies.
"""

import random
import sys
from datetime import datetime, timedelta

RNG = random.Random(42)

NORMAL_MESSAGES = [
    "User {uid} logged in successfully",
    "GET /api/v1/users/{uid} 200 45ms",
    "POST /api/v1/orders 201 112ms",
    "GET /api/v1/products?page={n} 200 38ms",
    "Cache hit for key user:session:{uid}",
    "Database query executed in {n}ms: SELECT * FROM users",
    "Scheduled job 'cleanup_sessions' completed in {n}ms",
    "Email notification sent to user {uid}",
    "Request processed: method=GET path=/health status=200",
    "Token refreshed for user {uid}",
    "Webhook delivered to endpoint /callback status=200",
    "File uploaded: size={n}KB user={uid}",
    "Pagination: page={n} per_page=20 total=842",
    "Rate limit check passed for IP 192.168.1.{n}",
    "Search query indexed: {n} documents",
]

ANOMALY_MESSAGES = [
    "CRITICAL: Database connection pool exhausted — all 50 connections in use",
    "Segmentation fault (core dumped) in worker process 7823",
    "ERROR: Redis connection refused after 5 retries — falling back to DB",
    "Authentication token forged or tampered — request rejected for IP 10.0.99.1",
    "Memory usage exceeded threshold: 98.4% — OOM killer may activate",
    "Repeated login failure for user admin from IP 185.220.101.47 (attempt 247)",
    "SSL certificate will expire in 2 days — renewal required immediately",
    "Disk write failed: /var/data/uploads — no space left on device",
    "Unexpected exception in payment processor: NullReferenceException at checkout.py:341",
    "Config file /etc/app/secrets.yaml modified by unknown process",
]


def generate(n_normal: int = 900, n_anomaly: int = 15, out: str = "sample_app.log") -> None:
    entries = []
    base_time = datetime(2024, 6, 1, 8, 0, 0)

    for i in range(n_normal):
        dt = base_time + timedelta(seconds=i * RNG.randint(1, 8))
        level = RNG.choice(["INFO"] * 14 + ["DEBUG"] * 4 + ["WARNING"])
        msg = RNG.choice(NORMAL_MESSAGES).format(uid=RNG.randint(1000, 9999), n=RNG.randint(1, 500))
        entries.append((dt, level, "app.core", msg))

    for msg in RNG.sample(ANOMALY_MESSAGES, min(n_anomaly, len(ANOMALY_MESSAGES))):
        pos = RNG.randint(0, n_normal - 1)
        dt = base_time + timedelta(seconds=pos * RNG.randint(1, 8) + RNG.randint(0, 3))
        entries.append((dt, "ERROR", "app.core", msg))

    entries.sort(key=lambda x: x[0])

    with open(out, "w") as f:
        for dt, level, logger, msg in entries:
            f.write(f"{dt.strftime('%Y-%m-%d %H:%M:%S')} {level:<8} {logger} - {msg}\n")

    print(f"Generated {len(entries)} log lines ({n_anomaly} anomalies injected) -> '{out}'")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "sample_app.log"
    generate(out=out)
