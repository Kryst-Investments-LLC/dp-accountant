"""FastAPI app exposing the DP accountant + per-user epsilon budget."""
from __future__ import annotations

import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException, Path, Request
from fastapi.responses import JSONResponse

from .accountant import epsilon_for_mechanism
from .ledger import BUDGET_DEFAULT, BudgetExceeded, get_budget, list_entries, record_spend
from .schemas import (
    CheckRequest,
    CheckResponse,
    LedgerEntry,
    SpendRequest,
    SpendResponse,
)

log = logging.getLogger("dp-accountant")
app = FastAPI(title="dp-accountant", version="0.1.0", docs_url="/docs", redoc_url=None)


@app.middleware("http")
async def propagate_trace(request: Request, call_next):
    response = await call_next(request)
    traceparent = request.headers.get("traceparent")
    if traceparent:
        response.headers["traceparent"] = traceparent
    return response


@app.exception_handler(BudgetExceeded)
async def _budget_exceeded(_request: Request, exc: BudgetExceeded) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": str(exc), "code": "budget_exceeded"})


@app.exception_handler(ValueError)
async def _value_error(_request: Request, exc: ValueError) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(exc), "code": "bad_request"})


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "dp-accountant", "version": "0.1.0"}


@app.post("/v1/budget/check", response_model=CheckResponse)
async def budget_check(req: CheckRequest) -> CheckResponse:
    snap = get_budget(req.user_id)
    allowed = req.epsilon_request <= snap.epsilon_remaining
    return CheckResponse(
        user_id=snap.user_id,
        epsilon_remaining=snap.epsilon_remaining,
        epsilon_budget=snap.epsilon_budget,
        epsilon_spent=snap.epsilon_spent,
        delta=req.delta,
        allowed=allowed,
        reason=None if allowed else "epsilon_request would exceed remaining budget",
    )


@app.post("/v1/budget/spend", response_model=SpendResponse)
async def budget_spend(req: SpendRequest) -> SpendResponse:
    eps = epsilon_for_mechanism(
        kind=req.mechanism.kind,
        noise_multiplier=req.mechanism.noise_multiplier,
        sample_rate=req.mechanism.sample_rate,
        steps=req.mechanism.steps,
        delta=req.delta,
    )
    if eps <= 0:
        raise HTTPException(status_code=400, detail="computed epsilon was non-positive")
    snap, receipt_id = record_spend(
        user_id=req.user_id,
        epsilon=eps,
        delta=req.delta,
        mechanism_kind=req.mechanism.kind,
        purpose=req.purpose,
    )
    return SpendResponse(
        user_id=snap.user_id,
        epsilon_spent_now=eps,
        epsilon_spent_total=snap.epsilon_spent,
        epsilon_remaining=snap.epsilon_remaining,
        epsilon_budget=snap.epsilon_budget,
        delta=req.delta,
        receipt_id=receipt_id,
        purpose=req.purpose,
    )


@app.get("/v1/budget/{user_id}", response_model=CheckResponse)
async def budget_status(user_id: Annotated[str, Path(min_length=1, max_length=128)]) -> CheckResponse:
    snap = get_budget(user_id)
    return CheckResponse(
        user_id=snap.user_id,
        epsilon_remaining=snap.epsilon_remaining,
        epsilon_budget=snap.epsilon_budget,
        epsilon_spent=snap.epsilon_spent,
        delta=1e-7,
        allowed=snap.epsilon_remaining > 0,
    )


@app.get("/v1/ledger/{user_id}", response_model=list[LedgerEntry])
async def ledger(user_id: Annotated[str, Path(min_length=1, max_length=128)]) -> list[LedgerEntry]:
    return list_entries(user_id)


@app.get("/v1/config")
async def config() -> dict[str, float | str]:
    return {"epsilon_budget_per_user": BUDGET_DEFAULT, "service": "dp-accountant", "version": "0.1.0"}
