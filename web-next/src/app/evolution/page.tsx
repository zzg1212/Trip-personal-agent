"use client";

import { FormEvent, useEffect, useState } from "react";
import Link from "next/link";
import { evolutionAdmin } from "@/lib/api";
import styles from "./page.module.css";

type Pair = { case_id: string; baseline: { quality_pass: boolean }; candidate: { quality_pass: boolean; hard_issues: string[] } };
type Candidate = {
  id: string;
  status: string;
  reason: string;
  spec: { kind: string; all_terms: string[] };
  evidence: { case_ids?: string[]; turn_ids?: string[] };
  report?: { baseline_pass: number; candidate_pass: number; case_count: number; affected: number; pairs: Pair[] } | null;
};
type Cohort = { n: number; users: number; ratings: number; success: number; p95_ms: number; work_units: number };
type Summary = {
  release: { stable: { id: string }[]; canary?: string };
  candidates: Candidate[];
  jobs: { id: string; status: string; report?: { observed?: number; causes?: Record<string, number>; error?: string } }[];
  events: { id: number; action: string; candidate_id: string; created_at: string }[];
  bad_cases: { turn_id: string; feedback?: string; outcome?: { causes: string[]; routes: string[] } }[];
  regressions: { id: string; split: string; fixture: { turns: string[] } }[];
  experiment?: { decision: string; control: Cohort; treatment: Cohort };
};

const statusText: Record<string, string> = {
  pending: "待回放", verified: "回放通过", rejected: "回放未通过", paused: "已暂停",
  stable: "已发布", canary: "灰度中", rolled_back: "已回滚",
  queued: "等待中", running: "运行中", completed: "已完成", failed: "失败",
  proposed: "提出候选", evaluated: "回放", promote: "发布", rollback: "回滚", pause: "暂停", replay_queued: "重新回放",
  route: "意图路由", rag: "制度检索", workflow: "Skill 组合",
  evidence_insufficient: "证据不足", evidence: "缺少依据", answer: "回答有误",
  validation: "业务校验失败", execution: "执行失败", incorrect: "用户纠错",
  needs_input: "请求补充信息",
};

function label(value: string) {
  return statusText[value] ?? value;
}

export default function EvolutionPage() {
  const [token, setToken] = useState("");
  const [data, setData] = useState<Summary | null>(null);
  const [activeToken, setActiveToken] = useState("");
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [busy, setBusy] = useState(false);
  const [trace, setTrace] = useState("");

  async function connect(event: FormEvent) {
    event.preventDefault();
    setBusy(true);
    setError("");
    try {
      const summary = await evolutionAdmin<Summary>(token);
      setData(summary);
      setActiveToken(token);
      setToken("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "无法连接");
    } finally {
      setBusy(false);
    }
  }

  const running = data?.jobs.some(job => job.status === "queued" || job.status === "running");
  useEffect(() => {
    if (!activeToken || !running) return;
    const interval = window.setInterval(() => {
      evolutionAdmin<Summary>(activeToken).then(setData).catch(() => setError("无法刷新作业状态"));
    }, 3000);
    return () => window.clearInterval(interval);
  }, [activeToken, running]);

  async function action(path: string | null, body: unknown = {}, message = "") {
    setBusy(true);
    setError("");
    setNotice("");
    try {
      if (path) await evolutionAdmin(activeToken, path, body);
      setData(await evolutionAdmin<Summary>(activeToken));
      setNotice(message);
    } catch (e) {
      setError(e instanceof Error ? e.message : "操作失败");
    } finally {
      setBusy(false);
    }
  }

  function addRegression(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const form = new FormData(event.currentTarget);
    const turns = String(form.get("turns")).split("\n").map(t => t.trim()).filter(Boolean);
    const routes = form.getAll("routes");
    void action("/regressions", { turn_id: trace || undefined, split: form.get("split"), turns, routes,
      rubric: form.get("rubric"), source: form.get("source") || undefined,
      refuse: form.get("refuse") === "on", cause: form.get("cause") }, "已保存回归用例");
  }

  const latestStable = data?.release.stable.at(-1)?.id;
  return <main className={styles.page}>
    <header className={styles.header}>
      <div><Link href="/">返回商旅助手</Link><h1>策略迭代</h1></div>
      {data && <div className={styles.actions}>
        <button disabled={busy} onClick={() => action(null)}>刷新</button>
        <button disabled={busy || running} onClick={() => action("/run", {}, "闭环作业已入队")}>运行一次闭环</button>
        <button onClick={() => { setData(null); setActiveToken(""); setError(""); setNotice(""); }}>退出管理</button>
      </div>}
    </header>

    {error && <p className={styles.error} role="alert">{error}</p>}
    {notice && <p role="status">{notice}</p>}
    {!data && <form className={styles.card} onSubmit={connect}>
      <label>管理令牌 <input required type="password" value={token} autoComplete="off" onChange={e => setToken(e.target.value)} /></label>
      <button disabled={busy}>进入管理</button>
    </form>}

    {data && <>
      <section className={styles.card}>
        <h2>当前发布</h2>
        <p>已发布策略 {data.release.stable.length} 条 · {data.release.canary ? "有版本正在灰度" : "暂无灰度"}</p>
        {data.experiment && <table>
          <thead><tr><th>分组</th><th>样本</th><th>反馈数</th><th>质量通过率</th><th>P95 延迟</th><th>平均执行量</th></tr></thead>
          <tbody>{([["对照组", data.experiment.control], ["候选组", data.experiment.treatment]] as const).map(([name, group]) =>
            <tr key={name}><th>{name}</th><td>{group.n} / {group.users} 人</td><td>{group.ratings}</td>
              <td>{group.n ? `${Math.round(group.success * 100)}%` : "—"}</td><td>{group.p95_ms} ms</td><td>{group.work_units}</td></tr>
          )}</tbody>
        </table>}
      </section>

      <section className={styles.card}>
        <h2>策略候选</h2>
        {!data.candidates.length && <p>暂无候选。</p>}
        {data.candidates.map(c => <details key={c.id} className={styles.item}>
          <summary>{label(c.spec.kind)} · {c.spec.all_terms.join(" + ")} <strong>{label(c.status)}</strong></summary>
          <p>{c.reason}</p>
          <pre>{JSON.stringify(c.spec, null, 2)}</pre>
          <small>版本 {c.id} {c.evidence.case_ids?.length ? `· 依据 ${c.evidence.case_ids.join("、")}` : ""}</small>
          {c.report && <div>
            <p>回放通过 {c.report.baseline_pass} → {c.report.candidate_pass} / {c.report.case_count}，命中 {c.report.affected} 条</p>
            <ul>{c.report.pairs.map(p => <li key={p.case_id}>
              {p.case_id} · {p.baseline.quality_pass ? "通过" : "未通过"} → {p.candidate.quality_pass ? "通过" : "未通过"}
              {p.candidate.hard_issues.length ? `（${p.candidate.hard_issues.join("、")}）` : ""}
            </li>)}</ul>
          </div>}
          <div className={styles.actions}>
            {["verified", "paused", "rejected"].includes(c.status) &&
              <button disabled={busy} onClick={() => action(`/candidates/${c.id}/replay`, {}, "已安排重新回放")}>重新回放</button>}
            {["verified", "paused"].includes(c.status) && !data.release.canary &&
              <button disabled={busy} onClick={() => action(`/candidates/${c.id}/approve`, { fraction: 0.1 }, "已开启 10% 灰度")}>批准 10% 灰度</button>}
            {c.id === data.release.canary &&
              <button disabled={busy} onClick={() => action(`/candidates/${c.id}/pause`, {}, "已暂停灰度")}>暂停灰度</button>}
            {(c.id === data.release.canary || (c.id === latestStable && !data.release.canary)) &&
              <button disabled={busy} onClick={() => action(`/candidates/${c.id}/rollback`, {}, "已恢复上一稳定策略")}>回滚</button>}
          </div>
        </details>)}
      </section>

      <section className={styles.card}>
        <h2>失败回流</h2>
        {!data.bad_cases.length && <p>暂无待分析的失败信号。</p>}
        {data.bad_cases.slice(0, 12).map(row => <div className={styles.item} key={row.turn_id}>
          <button disabled={trace === row.turn_id} onClick={() => setTrace(row.turn_id)}>选作回归来源</button>{" "}
          {[row.feedback, ...(row.outcome?.causes ?? [])].filter((v): v is string => !!v).map(label).join(" · ")}
          <small> · {row.turn_id.slice(0, 10)} {row.outcome?.routes?.join(" / ")}</small>
        </div>)}
        <form className={styles.form} onSubmit={addRegression}>
          <h3>新增回归用例</h3>
          {trace && <p>关联对话 {trace.slice(0, 10)} <button type="button" onClick={() => setTrace("")}>取消关联</button></p>}
          <label>脱敏后的问题，每行一轮<textarea name="turns" required rows={3} maxLength={2400} /></label>
          <fieldset><legend>期望执行的 Skill</legend>
            <label><input name="routes" type="checkbox" value="rag_knowledge" /> 制度检索</label>
            <label><input name="routes" type="checkbox" value="budget_check" /> 预算核对</label>
            <label><input name="routes" type="checkbox" value="expense_estimate" /> 费用预估</label>
          </fieldset>
          <label>答案验收条件<textarea name="rubric" required maxLength={500} rows={2} /></label>
          <label>目标制度文件名（选填）<input name="source" maxLength={128} /></label>
          <label><input type="checkbox" name="refuse" /> 此题期望明确说明证据不足</label>
          <label>归因 <select name="cause"><option value="answer">回答有误</option><option value="route">意图路由</option>
            <option value="evidence_insufficient">证据不足</option><option value="validation">业务校验</option><option value="execution">执行失败</option></select></label>
          <label>用途 <select name="split"><option value="training">供候选归因</option><option value="holdout">仅用于上线验证</option></select></label>
          <button disabled={busy}>保存回归用例</button>
        </form>
        <ul>{data.regressions.slice(0, 8).map(row => <li key={row.id}>
          {row.split === "training" ? "归因" : "留出"} · {row.fixture.turns.at(-1)}
        </li>)}</ul>
      </section>

      <section className={styles.card}>
        <h2>运行与发布记录</h2>
        {data.jobs.map(job => <p key={job.id}>闭环 {job.id.slice(0, 8)} · {label(job.status)}
          {job.report?.observed !== undefined ? ` · 观察 ${job.report.observed} 条` : ""}{job.report?.error ? ` · ${job.report.error}` : ""}</p>)}
        {data.events.map(event => <p key={event.id}>{label(event.action)} · {event.candidate_id?.slice(0, 8)} · {new Date(event.created_at).toLocaleString()}</p>)}
      </section>
    </>}
  </main>;
}
