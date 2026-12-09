"""Size the canonicalise process inside the Hugging Face Jobs container."""
from __future__ import annotations

import os
import re
import sys

import duckdb


def _memory_bytes(value: str) -> int | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([KMGTP]?)(I?B)?", value.strip().upper())
    if not match:
        return None
    base = 1024 if match[3] == "IB" else 1000
    exponent = ["", "K", "M", "G", "T", "P"].index(match[2])
    return int(float(match[1]) * base ** exponent)


def resource_settings(env: dict[str, str], available_threads: int) -> dict[str, str]:
    """Use the job allocation, respecting smaller runtime affinity and explicit overrides."""
    cpus = min(available_threads, int(env.get("CPU_CORES") or available_threads))
    if cpus < 1:
        raise ValueError("CPU allocation must be positive")

    # Jobs supplies MEMORY as e.g. 124.0G. Keep headroom for the parent,
    # Arrow batches and independent validator processes outside DuckDB.
    total = _memory_bytes(env.get("MEMORY", ""))
    workers = max(1, cpus - 1)
    settings = {"CANONICALISE_DUCKDB_THREADS": str(cpus)}
    if total is not None:
        if total <= 0:
            raise ValueError("Memory allocation must be positive")
        default_limit = f"{max(1, total * 3 // 4 // 1_000_000)}MB"
        limit = env.get("CANONICALISE_MEMORY_LIMIT") or default_limit
        settings["CANONICALISE_MEMORY_LIMIT"] = limit
        database = _memory_bytes(limit)
        # Budget one GB from the non-DuckDB allocation per validator, and
        # one GB for the parent. Explicit limits can reduce this headroom.
        headroom = total - database if database is not None else 0
        workers = min(workers, max(1, headroom // 1_000_000_000 - 1))
    else:
        # Older containers may omit MEMORY. Keep DuckDB's native memory
        # limit and avoid fanning out processes against unknown RAM.
        workers = 1
    settings["EEE_VALIDATION_WORKERS"] = str(workers)
    for key in ("CANONICALISE_DUCKDB_THREADS", "CANONICALISE_MEMORY_LIMIT", "EEE_VALIDATION_WORKERS"):
        if env.get(key):
            settings[key] = env[key]
    return settings


def main() -> int:
    from eval_card_backend.cli import main as backend_main

    with duckdb.connect() as con:
        threads = con.execute("SELECT current_setting('threads')").fetchone()[0]
    if hasattr(os, "sched_getaffinity"):
        threads = min(threads, len(os.sched_getaffinity(0)))
    settings = resource_settings(dict(os.environ), threads)
    os.environ.update(settings)
    print("[hf-job] canonicalise resources "
          f"(CPU_CORES={os.getenv('CPU_CORES')}, MEMORY={os.getenv('MEMORY')}): "
          + " ".join(f"{key}={value}" for key, value in settings.items()), flush=True)
    return backend_main(["canonicalise", *sys.argv[1:]])


if __name__ == "__main__":
    raise SystemExit(main())
