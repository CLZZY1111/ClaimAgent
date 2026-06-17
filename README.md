# ClaimDesk — 参数化医疗理赔 AI Agent

把混乱的住院凭证自动转化为结构化理赔判定：**解析 → 查条款 → 核验 → 三态判定（自动赔付 / 转人工 / 拒赔）**，写入模拟资金账本。

> 后端 / AI 工程作品集项目。合成数据，不接真实医疗数据、不上链、不处理真实资金。
> 完整设计与取舍见 [DESIGN.md](DESIGN.md)。

## 亮点

- **三态决策 + 置信度**：低置信样本强制转人工（human-in-the-loop），不盲信模型
- **LLM 与确定性逻辑分工**：LLM 只做解析和语义覆盖判断；核验、算钱、最终路由全由确定性代码完成，payout 永远可复算
- **Pydantic 强约束 + 重试**：LLM 输出非法即带错误回灌重试
- **反欺诈信号**：日期矛盾、天数不符、金额超限、等待期、信息缺失
- **幂等账本**：同一 claim_id 不重复赔付
- **评估集**：标注样本 + 准确率 / 各类 P-R / 欺诈漏放率

## 快速开始

```bash
cd ClaimDesk
uv venv && source .venv/bin/activate     # 或 python -m venv .venv
uv pip install -r requirements.txt        # 或 pip install -r requirements.txt
cp .env.example .env                       # 填入 DASHSCOPE_API_KEY（兼容 Groq/OpenAI）

# 跑评估集，看指标
python eval/run_eval.py

# 起服务
uvicorn app.main:app --reload
# http://localhost:8000/docs
```

## 试一下

```bash
curl -X POST http://localhost:8000/claims -H "Content-Type: application/json" -d '{
  "claim_id": "demo-1", "policy_id": "P001",
  "raw_text": "肺炎住院，2025年6月1日入院，6月6日出院，住了5天。"
}'
```

## 接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/claims` | 提交理赔，返回三态决策 |
| GET | `/policies` | 列出保单与条款 |
| GET | `/ledger` | 资金池余额与赔付流水 |
| GET | `/health` | 健康检查 |

## 技术栈

FastAPI · Pydantic · LangChain-free 轻量编排 · FAISS · SQLite · DashScope/OpenAI 兼容 LLM
