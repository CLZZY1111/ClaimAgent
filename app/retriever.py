"""保单条款检索。

条款是自然语言、无法硬编码，所以用向量检索找出与某次理赔最相关的条款，
再交给 LLM 做覆盖判断。每张保单条款很少，启动时一次性 embed 并建 FAISS 索引。
"""

from __future__ import annotations

import faiss

from .llm import embed
from .schemas import Clause, Policy


class ClauseRetriever:
    def __init__(self, policies: list[Policy]):
        self._by_policy: dict[str, tuple[faiss.Index, list[Clause]]] = {}
        for p in policies:
            if not p.clauses:
                continue
            vecs = embed([c.text for c in p.clauses])
            index = faiss.IndexFlatIP(vecs.shape[1])  # 内积 + 归一化向量 = 余弦
            index.add(vecs)
            self._by_policy[p.policy_id] = (index, p.clauses)

    def search(self, policy_id: str, query: str, k: int = 3) -> list[Clause]:
        entry = self._by_policy.get(policy_id)
        if not entry:
            return []
        index, clauses = entry
        qv = embed([query])
        k = min(k, len(clauses))
        _, idx = index.search(qv, k)
        return [clauses[i] for i in idx[0] if i >= 0]
