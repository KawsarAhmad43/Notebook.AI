"""
Production Async FastAPI Serving Pattern with Latency Percentiles & PSI Drift.

Run (when fastapi + uvicorn are installed):
    uvicorn fastapi_serving_app:app --host 0.0.0.0 --port 8000

Endpoints:
- POST /predict : Runs inference (or semantic cache hit), records latency & feature value.
- GET  /stream  : Async Server-Sent Events (SSE) token streaming demo.
- GET  /metrics : Returns P50/P95/P99 latency and live PSI drift status.
"""

import asyncio
import time
from typing import AsyncGenerator

from serving_ops_engine import LatencyTracker, compute_psi

try:
    from fastapi import FastAPI
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False


# Baseline training feature distribution (e.g., normalized query length / score)
BASELINE_FEATURE = [i / 100.0 for i in range(100)]
LIVE_FEATURE_WINDOW: list[float] = []
LATENCY_TRACKER = LatencyTracker()


if FASTAPI_AVAILABLE:
    app = FastAPI(title="MLOps Production Serving API", version="1.0.0")

    class PredictRequest(BaseModel):
        feature_val: float
        prompt: str = "hello"

    @app.post("/predict")
    async def predict(req: PredictRequest) -> dict[str, object]:
        t0 = time.perf_counter()
        # Simulate async model inference
        await asyncio.sleep(0.005)
        score = round(1.0 / (1.0 + pow(2.71828, -req.feature_val)), 4)

        LIVE_FEATURE_WINDOW.append(req.feature_val)
        if len(LIVE_FEATURE_WINDOW) > 1000:
            LIVE_FEATURE_WINDOW.pop(0)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        LATENCY_TRACKER.record(elapsed_ms)
        return {"score": score, "latency_ms": round(elapsed_ms, 2)}

    async def _token_generator(prompt: str) -> AsyncGenerator[str, None]:
        for tok in ["Thinking", "about", prompt, "...", "done."]:
            await asyncio.sleep(0.02)
            yield f"data: {tok}\n\n"

    @app.get("/stream")
    async def stream(prompt: str = "AI") -> StreamingResponse:
        return StreamingResponse(_token_generator(prompt), media_type="text/event-stream")

    @app.get("/metrics")
    async def metrics() -> dict[str, object]:
        psi = (
            compute_psi(BASELINE_FEATURE, LIVE_FEATURE_WINDOW, num_bins=5)
            if len(LIVE_FEATURE_WINDOW) >= 20
            else 0.0
        )
        drift_status = "RED" if psi >= 0.25 else ("YELLOW" if psi >= 0.10 else "GREEN")
        return {
            "latency": LATENCY_TRACKER.summary(),
            "live_samples": len(LIVE_FEATURE_WINDOW),
            "psi": psi,
            "drift_status": drift_status,
        }


if __name__ == "__main__":
    if not FASTAPI_AVAILABLE:
        print("FastAPI/Pydantic not installed. Run `pip install fastapi uvicorn` to launch.")
        print("You can run serving_ops_engine.py without external dependencies.")
    else:
        print("Run with: uvicorn fastapi_serving_app:app --reload")
