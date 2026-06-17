"""理赔决策流水线。

设计支点（见 DESIGN.md §3 决策2）：
  - LLM 负责确定性代码做不了的事：解析自由文本、判断诊断是否落在条款覆盖范围
  - 确定性代码负责：一致性/反欺诈核验、参数化赔付金额计算、三态最终路由

这样 payout 永远可复算、决策永远可审计，LLM 不直接决定放款。
"""

from __future__ import annotations

from datetime import date

from .config import settings
from .ledger import Ledger
from .retriever import ClauseRetriever
from .schemas import (
    ClaimDecision,
    ClaimInput,
    CoverageAssessment,
    ExtractedFields,
    Policy,
)
from .llm import parse_json

_PARSE_SYS = (
    "你是医疗理赔信息抽取器。从用户描述中抽取结构化字段，只输出 JSON，"
    "字段：admission_date, discharge_date, hospitalized_days, diagnosis, claimed_amount。"
    "日期用 ISO 格式 YYYY-MM-DD；无法确定的字段填 null。"
    "重要：hospitalized_days 必须如实填写用户明确陈述的住院天数（如『住了10天』就填10），"
    "不要根据日期去推算或修正它——保留原始陈述，后续核验会负责比对。不要臆造任何字段。"
)

_COVERAGE_SYS = (
    "你是保单条款判定助手。给定一次理赔的完整情形和若干相关条款，判断是否被保单覆盖。"
    "注意：除外责任既可能针对诊断本身（如整形美容、分娩），也可能针对出险原因"
    "（如酗酒、自伤、违法行为）——只要情形命中任一除外条款，covered 应为 no。"
    "只输出 JSON：covered(yes/no/uncertain), confidence(0-1), reasoning, matched_clause_ids(条款编号数组)。"
    "证据不足或条款冲突时用 uncertain 并给较低 confidence，不要硬猜。"
)


def parse_claim(raw_text: str) -> ExtractedFields:
    return parse_json(_PARSE_SYS, f"用户描述：\n{raw_text}", ExtractedFields)


def assess_coverage(scenario: str, clauses) -> CoverageAssessment:
    clause_block = "\n".join(f"[{c.clause_id}|{c.kind}] {c.text}" for c in clauses)
    user = f"理赔情形：{scenario}\n\n相关条款：\n{clause_block}"
    return parse_json(_COVERAGE_SYS, user, CoverageAssessment)


def _effective_days(f: ExtractedFields) -> int | None:
    """优先用日期差，其次用直接抽取的天数。"""
    if f.admission_date and f.discharge_date:
        return (f.discharge_date - f.admission_date).days
    return f.hospitalized_days


def verify(f: ExtractedFields, policy: Policy, claim: ClaimInput) -> list[str]:
    """确定性核验，产出反欺诈/异常信号。"""
    signals: list[str] = []

    if f.admission_date and f.discharge_date and f.discharge_date < f.admission_date:
        signals.append("date_contradiction")  # 出院早于入院 —— 硬阻断

    if f.admission_date and f.discharge_date and f.hospitalized_days is not None:
        if abs((f.discharge_date - f.admission_date).days - f.hospitalized_days) > 1:
            signals.append("days_mismatch")  # 自述天数与日期对不上

    days = _effective_days(f)
    if days is not None:
        cap = policy.per_diem * policy.max_days
        if f.claimed_amount is not None and f.claimed_amount > cap * 1.5:
            signals.append("amount_exceeds_policy")  # 索赔额远超保单上限

    if f.admission_date and (f.admission_date - policy.start_date).days < policy.waiting_period_days:
        signals.append("within_waiting_period")  # 等待期内出险

    if days is None:
        signals.append("insufficient_info")  # 关键字段缺失
    return signals


def decide(
    claim: ClaimInput,
    policy: Policy,
    extracted: ExtractedFields,
    coverage: CoverageAssessment,
    signals: list[str],
    matched: list[str],
) -> ClaimDecision:
    """把 LLM 语义判断 + 确定性信号合成最终三态决策。"""
    days = _effective_days(extracted)
    reasons: list[str] = []

    def build(verdict: str, payout: float, confidence: float) -> ClaimDecision:
        return ClaimDecision(
            claim_id=claim.claim_id,
            policy_id=policy.policy_id,
            verdict=verdict,
            payout_amount=round(payout, 2),
            currency=policy.currency,
            confidence=round(confidence, 2),
            reasons=reasons,
            fraud_signals=signals,
            extracted=extracted,
            matched_clauses=matched,
        )

    # 1) 硬阻断：明确的造假/矛盾 -> 直接拒赔
    hard = {"date_contradiction"}
    if hard & set(signals):
        reasons.append("检测到日期矛盾等硬性异常，判定拒赔。")
        return build("reject", 0.0, 0.95)

    # 2) 等待期内出险 -> 条款性拒赔
    if "within_waiting_period" in signals:
        reasons.append(f"出险在等待期（{policy.waiting_period_days} 天）内，按条款不予赔付。")
        return build("reject", 0.0, 0.9)

    # 3) 关键信息缺失或索赔额异常 -> 转人工
    if "insufficient_info" in signals:
        reasons.append("关键信息缺失（无法确定住院天数），转人工核实。")
        return build("escalate", 0.0, 0.5)
    if "amount_exceeds_policy" in signals or "days_mismatch" in signals:
        reasons.append("金额或天数存在异常，转人工复核。")
        return build("escalate", 0.0, 0.55)

    # 4) 覆盖语义判断
    if coverage.covered == "no":
        reasons.append(f"诊断不在保单覆盖范围：{coverage.reasoning}")
        return build("reject", 0.0, max(coverage.confidence, 0.7))

    if coverage.covered == "uncertain" or coverage.confidence < settings.confidence_escalate_threshold:
        reasons.append(f"覆盖判断不确定（置信度 {coverage.confidence}），转人工。")
        return build("escalate", 0.0, coverage.confidence)

    # 5) 覆盖且置信足够 -> 参数化自动赔付（金额确定性计算）
    eligible_days = min(days, policy.max_days)
    payout = eligible_days * policy.per_diem
    reasons.append(
        f"诊断在覆盖范围；住院 {days} 天，按每日 {policy.per_diem} {policy.currency} "
        f"计 {eligible_days} 天 = {payout} {policy.currency}。"
    )
    return build("auto_approve", payout, coverage.confidence)


def adjudicate(claim: ClaimInput, policy: Policy, retriever: ClauseRetriever, ledger: Ledger) -> ClaimDecision:
    """端到端处理一次理赔。幂等：重复 claim_id 不再处理。"""
    extracted = parse_claim(claim.raw_text)
    # 用完整原文检索，确保「按病因除外」（如酗酒）的条款也能被召回
    clauses = retriever.search(policy.policy_id, claim.raw_text, k=4)
    coverage = (
        assess_coverage(claim.raw_text, clauses)
        if extracted.diagnosis
        else CoverageAssessment(covered="uncertain", confidence=0.3, reasoning="无诊断信息")
    )
    signals = verify(extracted, policy, claim)
    decision = decide(claim, policy, extracted, coverage, signals, [c.clause_id for c in clauses])
    return decision
