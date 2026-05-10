"""Pydantic schemas for the DP accountant service."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Mechanism(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str = Field(pattern=r"^(gaussian|laplace)$")
    sensitivity: float = Field(gt=0)
    noise_multiplier: float = Field(gt=0, description="sigma / sensitivity for gaussian; b / sensitivity for laplace")
    sample_rate: float = Field(default=1.0, gt=0, le=1.0)
    steps: int = Field(default=1, ge=1)


class CheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    epsilon_request: float = Field(gt=0)
    delta: float = Field(default=1e-7, gt=0, lt=1)


class CheckResponse(BaseModel):
    user_id: str
    epsilon_remaining: float
    epsilon_budget: float
    epsilon_spent: float
    delta: float
    allowed: bool
    reason: str | None = None


class SpendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    mechanism: Mechanism
    delta: float = Field(default=1e-7, gt=0, lt=1)
    purpose: str = Field(min_length=1, max_length=256)


class SpendResponse(BaseModel):
    user_id: str
    epsilon_spent_now: float
    epsilon_spent_total: float
    epsilon_remaining: float
    epsilon_budget: float
    delta: float
    receipt_id: str
    purpose: str


class LedgerEntry(BaseModel):
    receipt_id: str
    user_id: str
    epsilon: float
    delta: float
    mechanism_kind: str
    purpose: str
    timestamp: str
