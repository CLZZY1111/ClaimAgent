"""FastAPI 入口。启动时加载保单、建 FAISS 索引、初始化账本。"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException

from .config import settings
from .ledger import Ledger
from .pipeline import adjudicate
from .retriever import ClauseRetriever
from .schemas import ClaimInput, Policy

state: dict = {}


def load_policies() -> dict[str, Policy]:
    raw = json.loads(Path(settings.policies_path).read_text(encoding="utf-8"))
    return {p["policy_id"]: Policy.model_validate(p) for p in raw}


@asynccontextmanager
async def lifespan(app: FastAPI):
    policies = load_policies()
    state["policies"] = policies
    state["retriever"] = ClauseRetriever(list(policies.values()))
    ledger = Ledger()
    # 模拟投保：每张保单注入一笔保费进资金池（仅当账本为空时）
    if ledger.balance() == 0:
        for p in policies.values():
            ledger.add_premium(p.policy_id, p.per_diem * p.max_days)
    state["ledger"] = ledger
    yield
    state.clear()


app = FastAPI(title="ClaimDesk — 参数化理赔 Agent", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "healthy", "policies": len(state.get("policies", {}))}


@app.get("/policies")
def list_policies():
    return list(state["policies"].values())


@app.get("/ledger")
def ledger_state():
    ledger: Ledger = state["ledger"]
    return {"pool_balance": ledger.balance(), "flows": ledger.flows()}


@app.post("/claims")
def submit_claim(claim: ClaimInput):
    policies: dict[str, Policy] = state["policies"]
    ledger: Ledger = state["ledger"]

    policy = policies.get(claim.policy_id)
    if not policy:
        raise HTTPException(404, f"未知保单 {claim.policy_id}")

    # 幂等：重复 claim_id 不重复赔付
    if ledger.already_processed(claim.claim_id):
        raise HTTPException(409, f"理赔 {claim.claim_id} 已处理过（幂等保护）")

    decision = adjudicate(claim, policy, state["retriever"], ledger)
    ledger.record_decision(decision.claim_id, decision.policy_id, decision.verdict, decision.payout_amount)
    return decision
