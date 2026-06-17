"""评估脚手架。

在标注评估集上跑完整流水线，量化 Agent 的判定质量。这是把项目从
「能跑的 demo」抬升到「像 AI 工程师一样验证过系统」的关键。

跑法：  python eval/run_eval.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ledger import Ledger  # noqa: E402
from app.main import load_policies  # noqa: E402
from app.pipeline import adjudicate  # noqa: E402
from app.retriever import ClauseRetriever  # noqa: E402
from app.schemas import ClaimInput  # noqa: E402

VERDICTS = ["auto_approve", "escalate", "reject"]


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def main() -> None:
    policies = load_policies()
    retriever = ClauseRetriever(list(policies.values()))
    ledger = Ledger(":memory:")

    cases = json.loads((ROOT / "data" / "claims_eval.json").read_text(encoding="utf-8"))

    rows = []
    confusion = {a: {b: 0 for b in VERDICTS} for a in VERDICTS}
    payout_ok = payout_total = 0

    for c in cases:
        claim = ClaimInput(
            claim_id=c["claim_id"], policy_id=c["policy_id"],
            raw_text=c["raw_text"], submission_date=c["submission_date"],
        )
        d = adjudicate(claim, policies[c["policy_id"]], retriever, ledger)
        exp = c["expected_verdict"]
        ok = d.verdict == exp
        confusion[exp][d.verdict] += 1
        rows.append((c["claim_id"], c["category"], exp, d.verdict, d.payout_amount, ok))

        if exp == "auto_approve" and "expected_payout" in c:
            payout_total += 1
            payout_ok += int(ok and abs(d.payout_amount - c["expected_payout"]) < 1e-6)

    # ---- 明细 ----
    print("\n=== 明细 ===")
    print(f"{'id':<5}{'category':<22}{'expected':<13}{'got':<13}{'payout':>8}  ok")
    for cid, cat, exp, got, pay, ok in rows:
        print(f"{cid:<5}{cat:<22}{exp:<13}{got:<13}{pay:>8.0f}  {'✅' if ok else '❌'}")

    # ---- 总体指标 ----
    n = len(rows)
    correct = sum(r[5] for r in rows)
    print("\n=== 指标 ===")
    print(f"样本数            : {n}")
    print(f"整体准确率        : {_safe_div(correct, n):.1%}")

    print("\n按类别 precision / recall：")
    for v in VERDICTS:
        tp = confusion[v][v]
        fp = sum(confusion[a][v] for a in VERDICTS if a != v)
        fn = sum(confusion[v][b] for b in VERDICTS if b != v)
        prec = _safe_div(tp, tp + fp)
        rec = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * prec * rec, prec + rec)
        print(f"  {v:<13} P={prec:.0%}  R={rec:.0%}  F1={f1:.0%}")

    # ---- 业务关注指标 ----
    should_reject = sum(1 for r in rows if r[2] == "reject")
    reject_caught = confusion["reject"]["reject"]
    leak = sum(confusion["reject"][b] for b in ("auto_approve", "escalate"))
    print("\n业务关注：")
    print(f"  应拒赔召回率    : {_safe_div(reject_caught, should_reject):.0%}  (漏放 {leak} 笔)")
    print(f"  自动赔付金额准确: {_safe_div(payout_ok, payout_total):.0%}  ({payout_ok}/{payout_total})")
    print()


if __name__ == "__main__":
    main()
