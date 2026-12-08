"""将经过验证的配置应用到现有 Skill。这里不接受模型生成的代码或提示词。"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

BASE_VERSION = "builtin"
ROUTES = {"rag_knowledge", "budget_check", "expense_estimate"}
QUERY_TERMS = {
    "lodging": "住宿费 标准 限额 城市分档",
    "receipts": "报销凭证 发票 审批 材料",
    "transport": "城市间交通 交通工具 差旅标准",
}
ANSWER_FORMATS = {
    "cite_first": "先列出能支持结论的具体制度条款，再说明适用条件。引用格式使用【知识片段N】。",
    "checklist": "按适用条件、步骤和所需材料组织；每项关键事实标明【知识片段N】。",
}
# 编排器仍按原优先级和 consumes 工作。组合只从审查过的现有节点中选择。
WORKFLOWS = {
    "policy_and_budget": (("rag_knowledge", 1), ("budget_check", 1)),
    "policy_and_expense": (("rag_knowledge", 1), ("budget_check", 1), ("expense_estimate", 2)),
}


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_policy(raw):
    if not isinstance(raw, dict):
        raise ValueError("策略必须为 JSON 对象")
    kind = raw.get("kind")
    if kind not in ("route", "rag", "workflow"):
        raise ValueError("未知策略类型")
    spec_fields = {
        "route": {"from_route", "to_route"},
        "rag": {"query_template", "retry_when", "answer_format"},
        "workflow": {"from_route", "workflow"},
    }[kind]
    if set(raw) != {"kind", "all_terms", "exclude_terms"} | spec_fields:
        raise ValueError("策略字段不符合契约")

    cleaned = {"kind": kind}
    for key in ("all_terms", "exclude_terms"):
        terms = raw[key]
        if not isinstance(terms, list) or not (0 <= len(terms) <= 8):
            raise ValueError("触发词应为最多八个短语")
        if any(not isinstance(term, str) or not 2 <= len(term.strip()) <= 24 for term in terms):
            raise ValueError("无效触发词")
        cleaned[key] = sorted({term.strip().casefold() for term in terms})
    if not cleaned["all_terms"] or set(cleaned["all_terms"]) & set(cleaned["exclude_terms"]):
        raise ValueError("需要非空触发词且与排除词互斥")

    def option(key, allowed):
        value = raw[key]
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{key} 未列入可用配置")
        cleaned[key] = value

    if kind == "route":
        option("from_route", ROUTES)
        option("to_route", ROUTES - {cleaned["from_route"]})
    elif kind == "workflow":
        option("from_route", {"budget_check", "expense_estimate"})
        option("workflow", WORKFLOWS)
        if cleaned["from_route"] not in dict(WORKFLOWS[cleaned["workflow"]]):
            raise ValueError("组合必须保留原 Skill")
    else:
        option("query_template", {*QUERY_TERMS, "default"})
        option("retry_when", {"default", "always"})
        option("answer_format", {*ANSWER_FORMATS, "default"})
        if all(cleaned[key] == "default" for key in spec_fields):
            raise ValueError("策略至少要改变一项行为")
    return cleaned


def matches(policy, query, intention):
    query = query.casefold()
    if not all(term in query for term in policy["all_terms"]):
        return False
    if any(term in query for term in policy["exclude_terms"]):
        return False
    schedule = [row.get("agent_name") for row in intention["agent_schedule"] if isinstance(row, dict)]
    if policy["kind"] == "rag":
        return "rag_knowledge" in schedule
    intents = intention["intents"]
    return (
        not intention["replan"] and len(intents) == 1 and isinstance(intents[0], dict)
        and intents[0].get("type") == policy["from_route"]
        and schedule == [policy["from_route"]]
    )


def apply_policy_set(intention, query, policies):
    """同一请求使用固定策略集合。每种能力最多命中一条，互不级联改路由。"""
    updated = deepcopy(intention)
    hits = []
    routing_changed = False
    rag_options = {}
    for row in reversed(policies):
        policy = row["spec"]
        kind = policy["kind"]
        if kind != "rag" and not routing_changed and matches(policy, query, intention):
            nodes = ([(policy["to_route"], 2 if policy["to_route"] == "expense_estimate" else 1)]
                     if kind == "route" else WORKFLOWS[policy["workflow"]])
            updated["agent_schedule"] = [
                {"agent_name": name, "priority": priority, "reason": f"策略 {row['id']}",
                 "expected_output": ""} for name, priority in nodes
            ]
            if kind == "route":
                updated["intents"] = [{**intention["intents"][0], "type": policy["to_route"]}]
            else:
                updated["complexity"] = "standard"
            hits.append(row["id"])
            routing_changed = True

    for row in reversed(policies):
        policy = row["spec"]
        if policy["kind"] == "rag" and matches(policy, query, updated):
            rag_options = {key: policy[key] for key in ("query_template", "retry_when", "answer_format")}
            hits.append(row["id"])
            break
    return updated, hits, rag_options


def treatment_bucket(user_key, experiment_id):
    return int(fingerprint([user_key, experiment_id])[:16], 16) / 2**64


def quality_signals(result):
    """采集业务信号，成功拒答和缺字段追问由后续分析解释。"""
    causes = set()
    if result.get("error") or result.get("status") in {"error", "no_agents"}:
        causes.add("execution")
    work_units = 1  # 意图识别；使用 Skill/补召回次数辅助比较执行开销。
    for row in result.get("results", []):
        if not isinstance(row, dict):
            continue
        work_units += 1
        data = row.get("data")
        data = data if isinstance(data, dict) else {}
        if row.get("status") in {"error", "exception", "failed"} or data.get("status") == "error":
            causes.add("execution")
        if row.get("agent_name") == "rag_knowledge":
            if row.get("status") == "no_knowledge" or not data.get("retrieved_documents"):
                causes.add("evidence_insufficient")
            if data.get("supplemental_retrieval"):
                work_units += 1
        for key in ("evaluation", "rule_check", "validation"):
            check = data.get(key) or row.get(key)
            if isinstance(check, dict) and check.get("verdict") == "failed":
                causes.add("validation")
    return sorted(causes), work_units
