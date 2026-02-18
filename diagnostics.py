import os
import time
import json
from datetime import datetime

LOG_DIR = os.path.join(os.path.dirname(__file__), "bench_logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = os.path.join(LOG_DIR, "server_metrics.log")

def log_batch_metrics(batch_size: int, num_emails: int, elapsed_s: float, extra: dict | None = None) -> None:
    """Append a JSON line with batch metrics to the diagnostics log."""
    entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "batch_size": batch_size,
        "num_emails": num_emails,
        "elapsed_s": elapsed_s,
        "emails_per_sec": (num_emails / elapsed_s) if elapsed_s > 0 else None,
    }
    if extra:
        entry.update(extra)

    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception:
        # Fail silently to avoid impacting request handling
        pass
