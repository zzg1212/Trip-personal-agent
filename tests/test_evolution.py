import os
import uuid

import pytest

from evolution.evaluate import decide_replay
from evolution.policy import apply_policy_set, validate_policy
from evolution.service import EvolutionService, experiment_decision
from evolution.store import Conflict, EvolutionStore


SPEC = {
    "kind": "route", "all_terms": ["住宿", "报销"], "exclude_terms": ["深圳", "杭州", "超标"],
    "from_route": "budget_check", "to_route": "rag_knowledge",
}


def intention():
    return {"intents": [{"type": "budget_check"}], "agent_schedule": [{"agent_name": "budget_check"}],
            "replan": False, "complexity": "simple", "key_entities": {"destination": None}}


def test_route_correction_skips_amount_checks_and_compound_routes():
    raw = intention()
    policy = [{"id": "p", "spec": validate_policy(SPEC)}]
    updated, hits, _ = apply_policy_set(raw, "公司住宿报销的限额是多少？", policy)
    assert hits == ["p"]
    assert updated["agent_schedule"][0]["agent_name"] == "rag_knowledge"
    assert raw["agent_schedule"][0]["agent_name"] == "budget_check"
    assert apply_policy_set(raw, "深圳住宿报销 650 元算超标吗", policy)[1] == []
    raw["agent_schedule"].append({"agent_name": "preference"})
    assert apply_policy_set(raw, "公司住宿报销的限额是多少？", policy)[1] == []


@pytest.mark.parametrize("spec", [
    {**SPEC, "to_route": "preference"}, {**SPEC, "code": "dynamic"},
    {"kind": "rag", "all_terms": ["住宿"], "exclude_terms": [],
     "query_template": "default", "answer_format": "arbitrary", "retry_when": "default"},
])
def test_policy_rejects_changes_outside_capabilities(spec):
    with pytest.raises(ValueError):
        validate_policy(spec)


def test_approval_replay_rejects_regression_despite_aggregate_improvement():
    def outcome(passed, hits=()):
        return {"quality_pass": passed, "hard_issues": [] if passed else ["错误"],
                "hits": list(hits), "elapsed_ms": 100, "work_units": 1}
    pairs = [
        {"case_id": "a", "baseline": outcome(False), "candidate": outcome(True, ["p"])},
        {"case_id": "b", "baseline": outcome(False), "candidate": outcome(True, ["p"])},
        {"case_id": "c", "baseline": outcome(True), "candidate": outcome(True)},
    ]
    assert decide_replay("p", pairs, "kb", True, "set")["passed"]
    pairs[-1]["candidate"] = outcome(False)
    report = decide_replay("p", pairs, "kb", True, "set")
    assert report["candidate_pass"] > report["baseline_pass"]
    assert not report["passed"] and report["regressed"] == ["c"]


def cohort_rows(group, n, fail=False, rated=True):
    return [{"cohort": group, "user_key": f"u-{idx % 4}", "feedback": "helpful" if rated else None,
             "outcome": {"causes": ["validation"] if fail else [], "elapsed_ms": 50, "work_units": 2}}
            for idx in range(n)]


def test_canary_has_sample_feedback_and_quality_gates():
    baseline = cohort_rows("control", 20)
    assert experiment_decision(baseline + cohort_rows("treatment", 3), 10)["decision"] == "continue"
    assert experiment_decision(baseline + cohort_rows("treatment", 20, rated=False), 10)["decision"] == "continue"
    assert experiment_decision(baseline + cohort_rows("treatment", 20, fail=True), 10)["decision"] == "rollback"
    assert experiment_decision(baseline + cohort_rows("treatment", 20), 10)["decision"] == "promote"


@pytest.fixture
def pg_store():
    port = os.getenv("EVOLUTION_TEST_PG_PORT")
    if not port:
        pytest.skip("需要隔离的 PostgreSQL 测试实例")
    store = EvolutionStore({"host": "127.0.0.1", "port": int(port),
                            "dbname": "postgres", "user": "evolution_test"})
    schema = f"evo_test_{uuid.uuid4().hex}"
    with store.transaction() as cur:
        cur.execute(f"CREATE SCHEMA {schema}")
    store.kwargs["options"] += f" -c search_path={schema}"
    store.init()
    yield store


def test_database_pins_snapshot_across_release_pause_and_rollback(pg_store):
    original = pg_store.pin("one", None, "input", "u-one")
    assert original["pinned"]["version"] == "builtin"
    candidate_id = pg_store.create_candidate(validate_policy(SPEC), "制度查询纠偏", {"case_ids": ["t1"]})
    with pytest.raises(Conflict, match="回放"):
        pg_store.activate(candidate_id, 0.5, "admin")
    pg_store.evaluated(candidate_id, {"passed": True})
    with pytest.raises(Conflict, match="人工"):
        pg_store.activate(candidate_id, 0.5, "auto")
    pg_store.activate(candidate_id, 0.5, "admin")
    cohorts = {}
    for idx in range(60):
        row = pg_store.pin(f"new-{idx}", None, "input", f"u-{idx}")
        cohorts[row["pinned"]["group"]] = row
    assert set(cohorts) == {"treatment", "control"}
    trial = cohorts["treatment"]
    control = cohorts["control"]
    for row in (trial, control):
        _, strategy = EvolutionService.select(row, intention(), "住宿报销标准多少")
        assert strategy["eligible"]
        assert (candidate_id in strategy["hits"]) == (row is trial)
    assert pg_store.pin("one", None, "input", "u-one")["turn_id"] == original["turn_id"]
    with pytest.raises(Conflict):
        pg_store.pin("one", original["session_id"], "different", "u-one")
    pg_store.close_experiment(candidate_id, "pause", {})
    assert pg_store.candidate(candidate_id)["status"] == "paused"
    pg_store.activate(candidate_id, 0.5, "admin")
    pg_store.close_experiment(candidate_id, "promote", {"decision": "promote"})
    assert pg_store.pin("after-promote", None, "input", "u")["pinned"]["policies"][0]["id"] == candidate_id
    pg_store.close_experiment(candidate_id, "rollback", {"decision": "rollback"})
    assert pg_store.pin("after-rollback", None, "input", "u")["pinned"]["version"] == "builtin"
    assert pg_store.pin(trial["request_key"], trial["session_id"], "input", trial["user_key"])["pinned"] == trial["pinned"]


def test_feedback_api_checks_capability_and_admin_token(pg_store):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from evolution.api import router

    app = FastAPI()
    app.include_router(router)
    token = "test-token-not-for-deployment"
    service = EvolutionService(pg_store, None, token)
    app.state.evolution = service
    turn = pg_store.pin("rated", None, "input", "user")
    service.record(turn, {}, {"status": "completed", "results": []}, 10)
    client = TestClient(app)
    assert client.get("/evolution/admin").status_code == 401
    feedback = {"turn_id": turn["turn_id"], "token": "0" * 64, "signal": "route"}
    assert client.post("/evolution/feedback", json=feedback).status_code == 403
    feedback["token"] = service.feedback_key(turn["turn_id"])
    assert client.post("/evolution/feedback", json=feedback).json() == {"saved": True}
    headers = {"X-Evolution-Token": token}
    assert client.get("/evolution/admin", headers=headers).json()["bad_cases"][0]["feedback"] == "route"
    body = {"turn_id": turn["turn_id"], "split": "training", "turns": ["住宿费用报销按什么档位？"],
            "routes": ["rag_knowledge"], "rubric": "核对档位与制度依据。"}
    assert client.post("/evolution/admin/regressions", json=body, headers=headers).status_code == 201
    assert client.post("/evolution/admin/regressions", json={**body, "split": "holdout"}, headers=headers).status_code == 409
    first = client.post("/evolution/admin/run", headers=headers).json()["job_id"]
    assert client.post("/evolution/admin/run", headers=headers).json()["job_id"] == first


def test_chat_durable_retry_uses_the_original_policy_snapshot(pg_store, monkeypatch):
    pytest.importorskip("agentscope")
    from types import SimpleNamespace

    from agentscope.message import Msg
    from fastapi.testclient import TestClient
    from utils.circuit_breaker import CircuitBreaker
    from utils.execution_tracer import ExecutionTracer
    from utils.idempotency import IdempotencyGuard
    from utils.pi_durable_client import DurableTurnTimeout
    import json
    import server

    service = EvolutionService(pg_store, None, "test-token-not-for-deployment")
    candidate = pg_store.create_candidate(validate_policy(SPEC), "制度查询纠偏", {})
    pg_store.evaluated(candidate, {"passed": True})
    pg_store.activate(candidate, 0.5, "admin")
    pg_store.close_experiment(candidate, "promote", {"decision": "promote"})

    submissions = []

    class Durable:
        async def available(self):
            return True

        async def submit_turn(self, payload):
            submissions.append(payload)
            return {"task_id": "checkpoint"}

        async def wait_turn(self, task_id):
            assert task_id == "checkpoint"
            if len(submissions) == 1:
                raise DurableTurnTimeout("仍在处理")
            return {"results": []}

    async def summary(*args):
        return ""

    async def recognize(*args):
        return Msg(name="IntentionAgent", role="assistant", content=json.dumps(intention()))

    def orchestrate(intention_data, *, strategy):
        return {"kind": "batches", "batches": [intention_data["agent_schedule"]], "reused": [],
                "fast_path": True, "context": {"evolution": strategy}}

    mm = SimpleNamespace(session_id="session", short_term=SimpleNamespace(get_recent_context=lambda **_: []),
                         add_message=lambda *_: None)
    orch = SimpleNamespace(tracer=ExecutionTracer(postgres_config=False), set_trace_context=lambda *_, **__: None,
                           _get_replay=lambda _: "safe", plan_batches=orchestrate,
                           finalize_turn=lambda *_args, **_kw: {"status": "completed", "results": []})
    monkeypatch.setattr(server, "get_pipeline", lambda *_: SimpleNamespace(orchestrator=orch, memory_manager=mm))
    monkeypatch.setattr(server, "_long_term_summary", summary)
    monkeypatch.setattr(server, "_recognize_intent", recognize)
    monkeypatch.setattr(server, "render_display_text", lambda _: "ok")
    monkeypatch.setattr(server.state, "pi_client", Durable())
    monkeypatch.setattr(server.state, "circuit_breaker", CircuitBreaker())
    monkeypatch.setattr(server.state, "idempotency", IdempotencyGuard(redis_config=False))
    monkeypatch.setattr(server.app.state, "evolution", service, raising=False)
    client = TestClient(server.app)
    body = {"message": "请查住宿报销制度", "user_id": "test", "session_id": "session", "request_id": "same"}
    assert client.post("/chat", json=body).status_code == 503
    pg_store.close_experiment(candidate, "rollback", {"reason": "test"})
    result = client.post("/chat", json=body)
    assert result.status_code == 200
    assert result.json()["turn_id"] == submissions[0]["turn_id"] == submissions[1]["turn_id"]
    assert submissions[0]["context"]["evolution"] == submissions[1]["context"]["evolution"]
    assert submissions[1]["batches"][0][0]["agent_name"] == "rag_knowledge"
    assert client.post("/chat", json=body).json() == result.json()
    assert len(submissions) == 2
