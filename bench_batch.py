import os
import time
import json
import csv
import argparse
from datetime import datetime

from ai_service import start_ai, stop_ai, generate_batch_response


LOG_DIR = os.path.join(os.path.dirname(__file__), "bench_logs")
os.makedirs(LOG_DIR, exist_ok=True)


def load_emails_from_jsonl(path: str, limit: int | None = None) -> list[str]:
    emails = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                j = json.loads(line)
                inp = None
                # handle either {'input': '...'} or a raw string
                if isinstance(j, dict) and "input" in j:
                    inp = j.get("input")
                elif isinstance(j, dict) and "email" in j:
                    inp = j.get("email")
                else:
                    # fallback: try to stringify
                    inp = str(j)

                if inp and isinstance(inp, str) and inp.strip():
                    emails.append(inp)
            except Exception:
                # If it's not a JSON object, treat the whole line as the email text
                if line:
                    emails.append(line)

            if limit and len(emails) >= limit:
                break

    return emails


def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def run_benchmark(data_file: str, batch_sizes: list[int], limit: int | None, max_new_tokens: int, temperature: float):
    emails = load_emails_from_jsonl(data_file, limit=limit)
    total_emails_available = len(emails)
    if total_emails_available == 0:
        print("No emails found in", data_file)
        return

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(LOG_DIR, f"bench_{timestamp}.csv")

    start_ai()

    with open(csv_path, "w", newline='', encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["batch_size", "batch_index", "num_emails", "batch_time_s", "emails_processed", "cumulative_emails", "cumulative_time_s", "emails_per_sec"]) 
        writer.writeheader()

        for batch_size in batch_sizes:
            print(f"\nTesting batch_size={batch_size} over {total_emails_available} emails")
            cumulative_emails = 0
            cumulative_time = 0.0
            batch_index = 0
            failed = False

            for chunk in chunk_list(emails, batch_size):
                batch_index += 1
                num = len(chunk)
                t0 = time.time()
                try:
                    results = generate_batch_response(emails=chunk, max_new_tokens=max_new_tokens, temperature=temperature)
                except Exception as e:
                    msg = str(e).lower()
                    print(f"Error at batch_size {batch_size}, batch {batch_index}: {e}")
                    # If OOM, stop this batch size and mark failure
                    if "out of memory" in msg or "cuda" in msg:
                        print("Detected OOM or CUDA error — stopping this batch size test.")
                        failed = True
                        break
                    else:
                        # for other errors, continue but log
                        failed = True
                        break

                elapsed = time.time() - t0
                cumulative_emails += num
                cumulative_time += elapsed

                writer.writerow({
                    "batch_size": batch_size,
                    "batch_index": batch_index,
                    "num_emails": num,
                    "batch_time_s": f"{elapsed:.4f}",
                    "emails_processed": num,
                    "cumulative_emails": cumulative_emails,
                    "cumulative_time_s": f"{cumulative_time:.4f}",
                    "emails_per_sec": f"{(cumulative_emails / cumulative_time) if cumulative_time>0 else 0:.4f}",
                })

                print(f" batch {batch_index}: processed={num} time={elapsed:.2f}s cumulative_emails={cumulative_emails} eps={(cumulative_emails/cumulative_time):.2f}")

            if cumulative_time > 0:
                eps = cumulative_emails / cumulative_time
            else:
                eps = 0.0

            print(f"Summary batch_size={batch_size}: total_emails={cumulative_emails} total_time={cumulative_time:.2f}s emails/sec={eps:.2f} failed={failed}")

    stop_ai()
    print(f"Benchmark completed. CSV log at: {csv_path}")


def parse_sizes(s: str) -> list[int]:
    parts = [p.strip() for p in s.split(",") if p.strip()]
    out = []
    for p in parts:
        try:
            out.append(int(p))
        except Exception:
            pass
    return sorted(set(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark batch sizes for generate_batch_response using data.jsonl")
    parser.add_argument("--file", default="data.jsonl", help="Path to data.jsonl")
    parser.add_argument("--batch-sizes", default="1,2,4,8,16", help="Comma-separated batch sizes to test")
    parser.add_argument("--limit", type=int, default=400, help="Limit number of emails to use from file (default 400)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)

    args = parser.parse_args()
    sizes = parse_sizes(args.batch_sizes)
    run_benchmark(data_file=args.file, batch_sizes=sizes, limit=args.limit, max_new_tokens=args.max_new_tokens, temperature=args.temperature)
