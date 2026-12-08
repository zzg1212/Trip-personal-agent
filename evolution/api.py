from __future__ import annotations

import asyncio
import hmac
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from evolution.evaluate import HOLDOUT, ROOT
from evolution.policy import ROUTES, validate_policy
from evolution.service import experiment_decision
from evolution.store import Conflict

router = APIRouter(prefix="/evolution", tags=["evolution"])


def get_service(request: Request):
    service = getattr(request.app.state, "evolution", None)
    if not service:
        raise HTTPException(status_code=404, detail="闭环功能未启用")
    return service


def admin(request: Request):
    service = get_service(request)
    supplied = request.headers.get("X-Evolution-Token", "").encode("utf-8")
    if not hmac.compare_digest(service.token, supplied):
        raise HTTPException(status_code=401, detail="管理令牌无效")
    return service


class Feedback(BaseModel):
    turn_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    token: str = Field(pattern=r"^[0-9a-f]{64}$")
    signal: Literal["helpful", "incorrect", "route", "evidence", "answer"]


class Candidate(BaseModel):
    spec: dict
    reason: str = Field(min_length=2, max_length=500)


class Publish(BaseModel):
    fraction: float = Field(default=0.1, gt=0, lt=1)


class Regression(BaseModel):
    turn_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    split: Literal["training", "holdout"]
    turns: list[str] = Field(min_length=1, max_length=4)
    routes: list[str] = Field(min_length=1, max_length=3)
    rubric: str = Field(min_length=2, max_length=500)
    cause: Literal["route", "evidence_insufficient", "answer", "validation", "execution"] = "answer"
    must_contain: list[str] = Field(default_factory=list, max_length=8)
    source: str | None = Field(default=None, max_length=128)
    refuse: bool = False


@router.post("/feedback")
async def submit_feedback(body: Feedback, request: Request):
    service = get_service(request)
    if not service.valid_feedback(body.turn_id, body.token):
        raise HTTPException(status_code=403, detail="反馈凭证无效")
    if not await asyncio.to_thread(service.store.feedback, body.turn_id, body.signal):
        raise HTTPException(status_code=404, detail="未找到可反馈的回答")
    return {"saved": True}


@router.get("/admin")
async def dashboard(service=Depends(admin)):
    response = await asyncio.to_thread(service.store.dashboard)
    response["bad_cases"] = await asyncio.to_thread(service.store.recent_bad)
    response["regressions"] = [*await asyncio.to_thread(service.store.regressions, "training"),
                               *await asyncio.to_thread(service.store.regressions, "holdout")]
    candidate_id = response["release"]["canary"]
    if candidate_id:
        rows = await asyncio.to_thread(service.store.experiment_turns, candidate_id)
        response["experiment"] = experiment_decision(rows, service.min_samples)
    return response


@router.post("/admin/run", status_code=202)
async def run_cycle(service=Depends(admin)):
    return {"job_id": await asyncio.to_thread(service.store.enqueue)}


@router.post("/admin/candidates", status_code=201)
async def add_candidate(body: Candidate, service=Depends(admin)):
    try:
        spec = validate_policy(body.spec)
        candidate_id = await asyncio.to_thread(service.store.create_candidate, spec, body.reason, {"manual": True})
        if not candidate_id:
            raise Conflict("该基线已存在相同策略")
    except Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"id": candidate_id}


@router.post("/admin/candidates/{candidate_id}/approve")
async def approve(candidate_id: str, body: Publish, service=Depends(admin)):
    try:
        await service.activate(candidate_id, body.fraction, "admin")
    except Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": "canary"}


@router.post("/admin/candidates/{candidate_id}/{action}")
async def change_candidate(candidate_id: str, action: Literal["rollback", "pause", "replay"], service=Depends(admin)):
    try:
        if action == "replay":
            await asyncio.to_thread(service.store.requeue, candidate_id)
            return {"job_id": await asyncio.to_thread(service.store.enqueue)}
        await asyncio.to_thread(service.store.close_experiment, candidate_id, action, {"actor": "admin"})
    except Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"status": action}


@router.post("/admin/regressions", status_code=201)
async def add_regression(body: Regression, service=Depends(admin)):
    if (set(body.routes) - ROUTES or any(not 2 <= len(turn.strip()) <= 600 for turn in body.turns)
            or any(not word.strip() or len(word) > 60 for word in body.must_contain)):
        raise HTTPException(status_code=422, detail="回归用例须为受支持的只读场景，输入或断言长度不合法")
    file_cases = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    existing = {query.casefold().strip() for case in file_cases for query in case["turns"]}
    training = json.loads((ROOT / "tests/eval/cases.json").read_text(encoding="utf-8"))["cases"]
    existing.update(case["query"].casefold().strip() for case in training)
    if any(turn.casefold().strip() in existing for turn in body.turns):
        raise HTTPException(status_code=409, detail="该问题已存在内置训练或留出样本")
    fixture = body.model_dump(exclude={"split", "turn_id"})
    fixture["turns"] = [turn.strip() for turn in fixture["turns"]]
    try:
        id_ = await asyncio.to_thread(service.store.add_regression, body.turn_id, body.split, fixture)
    except Conflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"id": id_}
