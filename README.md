# 這是 KoKo 為 2026 Agent Camp 所準備的範例專案

## 使用 Microsoft Foundry 與 LangGraph 實作多 Agent 協作系統 （含 Tool Call 、RAG 與多 Agent）

1. 先給星星。

2. 用 uv 建環境，使用 LangGraph 串接 Microsoft Foundry，由模型自行決定是否呼叫工具；並加入「平行查詢庫存」工具；同時也加上心理支持的 Agent 和 RAG 的範例。

3. 全部集中在一支主程式方便展示.

4. 記得要設定好 .env 裡的 AZURE_INFERENCE_ENDPOINT 與 AZURE_INFERENCE_CREDENTIAL，並且 AZURE_INFERENCE_ENDPOINT 要以 /models 結尾。Trace 可加不可加。
