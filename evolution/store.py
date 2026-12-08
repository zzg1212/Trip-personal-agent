"""PostgreSQL 持久化。线上请求固定版本，发布和回滚在单个事务中切换指针。"""
from __future__ import annotations

import importlib
import uuid
from contextlib import contextmanager

from evolution.policy import fingerprint, treatment_bucket

SCHEMA = """
CREATE TABLE IF NOT EXISTS evolution_release (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    stable JSONB NOT NULL DEFAULT '[]',
    canary TEXT
);
INSERT INTO evolution_release(id) VALUES (1) ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS evolution_candidates (
    id TEXT PRIMARY KEY,
    signature TEXT NOT NULL UNIQUE,
    spec JSONB NOT NULL,
    reason TEXT NOT NULL,
    evidence JSONB NOT NULL,
    parent JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    report JSONB,
    fraction DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS evolution_turns (
    request_key TEXT PRIMARY KEY,
    turn_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    input_hash TEXT NOT NULL,
    user_key TEXT NOT NULL,
    pinned JSONB NOT NULL,
    outcome JSONB,
    feedback TEXT CHECK (feedback IN ('helpful','incorrect','route','evidence','answer')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS evolution_turns_time_idx ON evolution_turns (created_at DESC);
CREATE INDEX IF NOT EXISTS evolution_turns_experiment_idx ON evolution_turns ((pinned->>'experiment'));
CREATE TABLE IF NOT EXISTS evolution_events (
    id BIGSERIAL PRIMARY KEY,
    candidate_id TEXT,
    action TEXT NOT NULL,
    detail JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS evolution_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'queued',
    report JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS evolution_regression (
    id TEXT PRIMARY KEY,
    turn_id TEXT REFERENCES evolution_turns(turn_id),
    split TEXT NOT NULL CHECK (split IN ('training','holdout')),
    fixture JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS evolution_regression_turn_idx ON evolution_regression (turn_id);
"""


class Conflict(ValueError):
    pass


class EvolutionStore:
    def __init__(self, config):
        self.driver = importlib.import_module("psycopg2")
        self.extras = importlib.import_module("psycopg2.extras")
        self.kwargs = {key: config[key] for key in ("host", "port", "dbname", "user", "password")
                       if key in config}
        self.kwargs["connect_timeout"] = 3
        self.kwargs["options"] = "-c statement_timeout=8000 -c lock_timeout=5000"

    @contextmanager
    def transaction(self):
        conn = self.driver.connect(**self.kwargs)
        try:
            with conn, conn.cursor(cursor_factory=self.extras.RealDictCursor) as cur:
                yield cur
        finally:
            conn.close()

    @contextmanager
    def worker_lock(self):
        # 会话锁覆盖整个后台周期。进程退出时 PostgreSQL 自动释放。
        conn = self.driver.connect(**self.kwargs)
        conn.autocommit = True
        try:
            with conn.cursor() as cur:
                cur.execute("SELECT pg_try_advisory_lock(389771321)")
                yield cur.fetchone()[0]
        finally:
            conn.close()

    def init(self):
        with self.transaction() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(389771320)")
            cur.execute(SCHEMA)

    def release(self, cur, lock=False):
        suffix = " FOR UPDATE" if lock else ""
        cur.execute("SELECT stable, canary FROM evolution_release WHERE id=1" + suffix)
        return dict(cur.fetchone())

    def pin(self, key, session_id, input_hash, user_key):
        with self.transaction() as cur:
            cur.execute("SELECT * FROM evolution_turns WHERE request_key=%s", (key,))
            row = cur.fetchone()
            if row is None:
                release = self.release(cur)
                policies = list(release["stable"])
                experiment, group = release["canary"], None
                experiment_policy = None
                if experiment:
                    cur.execute("SELECT id, spec, fraction FROM evolution_candidates WHERE id=%s", (experiment,))
                    candidate = cur.fetchone()
                    experiment_policy = {"id": candidate["id"], "spec": candidate["spec"]}
                    group = "treatment" if treatment_bucket(user_key, experiment) < candidate["fraction"] else "control"
                    if group == "treatment":
                        policies = policies + [experiment_policy]
                pinned = {"policies": policies, "experiment_policy": experiment_policy,
                          "experiment": experiment, "group": group,
                          "version": fingerprint([p["id"] for p in policies])[:16] if policies else "builtin"}
                cur.execute(
                    """INSERT INTO evolution_turns(request_key,turn_id,session_id,input_hash,user_key,pinned)
                       VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                    (key, uuid.uuid4().hex, session_id or uuid.uuid4().hex[:8], input_hash, user_key,
                     self.extras.Json(pinned)),
                )
                cur.execute("SELECT * FROM evolution_turns WHERE request_key=%s", (key,))
                row = cur.fetchone()
            if row["input_hash"] != input_hash or (session_id and row["session_id"] != session_id):
                raise Conflict("该请求标识已用于其他消息或会话")
            return dict(row)

    def observe(self, key, outcome):
        with self.transaction() as cur:
            cur.execute(
                """UPDATE evolution_turns SET outcome=%s
                   WHERE request_key=%s AND (outcome IS NULL OR
                       (outcome->>'complete' = 'false' AND %s))""",
                (self.extras.Json(outcome), key, outcome["complete"]),
            )

    def feedback(self, turn_id, signal):
        with self.transaction() as cur:
            cur.execute(
                """UPDATE evolution_turns SET feedback=%s WHERE turn_id=%s
                   AND outcome->>'complete'='true'""", (signal, turn_id),
            )
            return cur.rowcount == 1

    def recent_bad(self):
        with self.transaction() as cur:
            cur.execute(
                """SELECT turn_id, outcome, feedback FROM evolution_turns
                   WHERE feedback IN ('incorrect','route','evidence','answer') OR outcome->'causes' <> '[]'
                   ORDER BY created_at DESC LIMIT 150"""
            )
            return list(cur.fetchall())

    def add_regression(self, turn_id, split, fixture):
        id_ = fingerprint([turn.casefold() for turn in fixture["turns"]])[:24]
        with self.transaction() as cur:
            self.release(cur, lock=True)
            cur.execute("SELECT fixture FROM evolution_regression")
            seen = {turn.strip().casefold() for row in cur.fetchall() for turn in row["fixture"]["turns"]}
            if seen.intersection(turn.strip().casefold() for turn in fixture["turns"]):
                raise Conflict("该问题已作为训练或留出样本")
            if turn_id:
                cur.execute("SELECT outcome FROM evolution_turns WHERE turn_id=%s", (turn_id,))
                row = cur.fetchone()
                if not row or not row["outcome"]:
                    raise Conflict("找不到关联的对话追踪")
            cur.execute(
                """INSERT INTO evolution_regression(id,turn_id,split,fixture) VALUES (%s,%s,%s,%s)
                   ON CONFLICT DO NOTHING""", (id_, turn_id, split, self.extras.Json({**fixture, "id": id_})),
            )
            if cur.rowcount != 1:
                raise Conflict("该样本或关联对话已有回归记录")
        return id_

    def regressions(self, split):
        with self.transaction() as cur:
            cur.execute("SELECT * FROM evolution_regression WHERE split=%s ORDER BY created_at DESC LIMIT 30",
                        (split,))
            return list(cur.fetchall())

    def experiment_turns(self, candidate_id):
        with self.transaction() as cur:
            cur.execute(
                """SELECT turn_id, user_key, pinned->>'group' AS cohort, outcome, feedback FROM evolution_turns
                   WHERE pinned->>'experiment'=%s AND outcome->>'eligible'='true'
                   ORDER BY created_at DESC LIMIT 5000""", (candidate_id,),
            )
            return list(cur.fetchall())

    def candidate(self, candidate_id):
        with self.transaction() as cur:
            cur.execute("SELECT * FROM evolution_candidates WHERE id=%s", (candidate_id,))
            return cur.fetchone()

    def candidates(self, limit=30):
        with self.transaction() as cur:
            cur.execute("SELECT * FROM evolution_candidates ORDER BY created_at DESC LIMIT %s", (limit,))
            return list(cur.fetchall())

    def create_candidate(self, spec, reason, evidence):
        with self.transaction() as cur:
            parent = self.release(cur, lock=True)["stable"]
            signature = fingerprint([spec, [entry["id"] for entry in parent]])
            id_ = uuid.uuid4().hex
            cur.execute(
                """INSERT INTO evolution_candidates(id,signature,spec,reason,evidence,parent)
                   VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(signature) DO NOTHING
                   RETURNING id""", (id_, signature, self.extras.Json(spec), reason,
                                      self.extras.Json(evidence), self.extras.Json(parent)),
            )
            if cur.fetchone() is not None:
                self._event(cur, id_, "proposed", {"evidence": evidence})
                return id_
            return None

    def evaluated(self, candidate_id, report):
        with self.transaction() as cur:
            cur.execute(
                """UPDATE evolution_candidates SET report=%s,status=%s
                   WHERE id=%s AND status IN ('pending','rejected')""",
                (self.extras.Json(report), "verified" if report["passed"] else "rejected", candidate_id),
            )
            if cur.rowcount != 1:
                raise Conflict("当前状态无法回放")
            self._event(cur, candidate_id, "evaluated", {"passed": report["passed"]})

    def requeue(self, candidate_id):
        with self.transaction() as cur:
            release = self.release(cur, lock=True)
            row = self._candidate_locked(cur, candidate_id)
            if row["status"] not in {"rejected", "verified", "paused"} or row["parent"] != release["stable"]:
                raise Conflict("当前版本不可重新回放；基线已变时需要提交新候选")
            cur.execute("UPDATE evolution_candidates SET status='pending' WHERE id=%s", (candidate_id,))
            self._event(cur, candidate_id, "replay_queued", {})

    def activate(self, candidate_id, fraction, actor):
        if not 0 < fraction < 1:
            raise ValueError("灰度比例必须严格介于 0 与 1")
        with self.transaction() as cur:
            release = self.release(cur, lock=True)
            if release["canary"]:
                raise Conflict("已有策略在灰度中")
            row = self._candidate_locked(cur, candidate_id)
            if row["status"] not in {"verified", "paused"} or not (row["report"] or {}).get("passed"):
                raise Conflict("策略必须先通过离线回放")
            if row["parent"] != release["stable"]:
                raise Conflict("线上基线已变更，需要以新基线重新构建候选")
            if actor == "auto" and row["spec"]["kind"] != "rag":
                raise Conflict("路由与组合策略需要人工批准")
            cur.execute("UPDATE evolution_candidates SET status='canary',fraction=%s WHERE id=%s",
                        (fraction, candidate_id))
            cur.execute("UPDATE evolution_release SET canary=%s WHERE id=1", (candidate_id,))
            self._event(cur, candidate_id, "canary", {"actor": actor, "fraction": fraction})

    def close_experiment(self, candidate_id, action, detail):
        if action not in {"promote", "rollback", "pause"}:
            raise ValueError("未知发布动作")
        with self.transaction() as cur:
            release = self.release(cur, lock=True)
            row = self._candidate_locked(cur, candidate_id)
            stable = release["stable"]
            if release["canary"] == candidate_id:
                if action == "promote":
                    if detail.get("decision") != "promote" or stable != row["parent"]:
                        raise Conflict("灰度样本未达标或基线已改变")
                    stable = stable + [{"id": candidate_id, "spec": row["spec"]}]
                status = {"promote": "stable", "rollback": "rolled_back", "pause": "paused"}[action]
            elif (action == "rollback" and not release["canary"] and stable
                  and stable[-1]["id"] == candidate_id):
                stable = row["parent"]
                status = "rolled_back"
            else:
                raise Conflict("只能暂停正在灰度的版本或回退最近发布的版本")
            cur.execute("UPDATE evolution_release SET stable=%s,canary=NULL WHERE id=1",
                        (self.extras.Json(stable),))
            cur.execute("UPDATE evolution_candidates SET status=%s WHERE id=%s", (status, candidate_id))
            self._event(cur, candidate_id, action, detail)

    def _candidate_locked(self, cur, candidate_id):
        cur.execute("SELECT * FROM evolution_candidates WHERE id=%s FOR UPDATE", (candidate_id,))
        row = cur.fetchone()
        if row is None:
            raise Conflict("候选不存在")
        return row

    def _event(self, cur, candidate_id, action, detail):
        cur.execute("INSERT INTO evolution_events(candidate_id,action,detail) VALUES (%s,%s,%s)",
                    (candidate_id, action, self.extras.Json(detail)))

    def dashboard(self):
        with self.transaction() as cur:
            release = self.release(cur)
            cur.execute("SELECT * FROM evolution_events ORDER BY id DESC LIMIT 30")
            events = list(cur.fetchall())
            cur.execute("SELECT * FROM evolution_jobs ORDER BY created_at DESC LIMIT 8")
            jobs = list(cur.fetchall())
        return {"release": release, "candidates": self.candidates(), "events": events, "jobs": jobs}

    def enqueue(self):
        with self.transaction() as cur:
            self.release(cur, lock=True)
            cur.execute("SELECT id FROM evolution_jobs WHERE status IN ('queued','running') ORDER BY created_at LIMIT 1")
            row = cur.fetchone()
            if row:
                return row["id"]
            id_ = uuid.uuid4().hex
            cur.execute("INSERT INTO evolution_jobs(id) VALUES (%s)", (id_,))
            return id_

    def take_job(self):
        # 只有持有 worker_lock 的进程能调用；上个进程中断后接续同一作业。
        with self.transaction() as cur:
            cur.execute(
                """UPDATE evolution_jobs SET status='running',updated_at=now()
                   WHERE id=(SELECT id FROM evolution_jobs WHERE status IN ('queued','running')
                             ORDER BY created_at LIMIT 1)
                   RETURNING id"""
            )
            row = cur.fetchone()
            return row["id"] if row else None

    def finish_job(self, job_id, status, report):
        with self.transaction() as cur:
            cur.execute("UPDATE evolution_jobs SET status=%s,report=%s,updated_at=now() WHERE id=%s",
                        (status, self.extras.Json(report), job_id))
