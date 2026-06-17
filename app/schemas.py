"""数据契约。

这是整个系统「不盲信 LLM」的核心：LLM 的每一处输出都必须落进这些
Pydantic 模型，非法输出会在 llm.py 里触发重试。决策结果也强约束为
三态 + 置信度 + 可追溯字段，保证可解释、可审计。
"""

from __future__ import annotations

from datetime import date
from typing import Literal, Optional

from pydantic import BaseModel, Field

Verdict = Literal["auto_approve", "escalate", "reject"]
Coverage = Literal["yes", "no", "uncertain"]


# ---- 保单 ----------------------------------------------------------------
class Clause(BaseModel):
    clause_id: str
    kind: Literal["coverage", "exclusion", "waiting", "limit"]
    text: str


class Policy(BaseModel):
    policy_id: str
    holder: str
    start_date: date
    per_diem: float          # 每住院日固定赔付（参数化核心）
    max_days: int            # 单次封顶天数
    waiting_period_days: int  # 等待期：保单生效后多少天内出险不赔
    currency: str = "USDC"
    status: Literal["active", "lapsed"] = "active"
    clauses: list[Clause] = Field(default_factory=list)


# ---- 理赔输入与中间产物 ---------------------------------------------------
class ClaimInput(BaseModel):
    claim_id: str
    policy_id: str
    raw_text: str            # 用户的自由文本 / 凭证 OCR 结果
    submission_date: date = Field(default_factory=date.today)


class ExtractedFields(BaseModel):
    """Parser（LLM）从混乱输入里抽出的结构化事实。"""

    admission_date: Optional[date] = None
    discharge_date: Optional[date] = None
    hospitalized_days: Optional[int] = None
    diagnosis: Optional[str] = None
    claimed_amount: Optional[float] = None


class CoverageAssessment(BaseModel):
    """Adjudicator（LLM）对「诊断是否落在保单覆盖范围」的语义判断。

    注意：LLM 只做语义判断，不算钱、不下最终结论——那是确定性代码的事。
    """

    covered: Coverage
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    matched_clause_ids: list[str] = Field(default_factory=list)


# ---- 最终决策 ------------------------------------------------------------
class ClaimDecision(BaseModel):
    claim_id: str
    policy_id: str
    verdict: Verdict
    payout_amount: float = 0.0
    currency: str = "USDC"
    confidence: float = Field(ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    fraud_signals: list[str] = Field(default_factory=list)
    extracted: ExtractedFields
    matched_clauses: list[str] = Field(default_factory=list)
