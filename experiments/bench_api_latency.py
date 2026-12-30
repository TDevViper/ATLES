"""Measure /solve latency (p50/p95 ms) and RSS on frozen models across 20 TRAIN maps."""

from __future__ import annotations

import json
import time

import numpy as np
import psutil
from fastapi.testclient import TestClient

from atlas.api import create_app


def main() -> None:
    app = create_app()
    endpoints = sorted(
        f"{','.join(sorted(r.methods))} {r.path}"
        for r in app.routes
        if hasattr(r, "methods") and hasattr(r, "path")
    )
    with TestClient(app) as client:
        health = client.get("/health").json()
        maps = client.get("/sample_maps").json()["maps"]
        # Cycle across sample maps (all train/demo_generated) to collect 20 /solve timings.
        timings_ms: list[float] = []
        # 1 warm-up call
        m0 = maps[0]
        client.post(
            "/solve",
            json={
                "map_id": m0["map_id"],
                "grid": m0["grid"],
                "start": m0["start"],
                "goal": m0["goal"],
                "hazards": m0["hazards"],
                "task_confirmed": True,
                "allow_abstained_continue": True,
            },
        )
        for i in range(20):
            m = maps[i % len(maps)]
            t0 = time.perf_counter()
            r = client.post(
                "/solve",
                json={
                    "map_id": m["map_id"],
                    "grid": m["grid"],
                    "start": m["start"],
                    "goal": m["goal"],
                    "hazards": m["hazards"],
                    "task_confirmed": True,
                    "allow_abstained_continue": True,
                },
            )
            assert r.status_code == 200, r.text
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

        rss_gb = psutil.Process().memory_info().rss / (1024**3)
        report = {
            "endpoints": endpoints,
            "n_calls": len(timings_ms),
            "p50_ms": round(float(np.percentile(timings_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(timings_ms, 95)), 2),
            "min_ms": round(float(np.min(timings_ms)), 2),
            "max_ms": round(float(np.max(timings_ms)), 2),
            "rss_gb": round(rss_gb, 4),
            "checkpoints_verified": health["checkpoints_verified"],
        }
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
