import os
import sys
import requests
from dotenv import load_dotenv
from typing import Annotated, TypedDict, Literal
from typing_extensions import NotRequired
from langchain_azure_ai.chat_models import AzureAIChatCompletionsModel
from langchain_azure_ai.embeddings import AzureAIEmbeddingsModel
from langchain_azure_ai.callbacks.tracers import AzureAIOpenTelemetryTracer
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    BaseMessage,
    ToolMessage,
)
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command
from langchain.tools import ToolRuntime

# 讀取 .env
load_dotenv()

# 問庫存的 Web API 網址
WEB_API = "https://koko-demo-api.azurewebsites.net/inventory/"

# -------------------------
# Foundry / Model Inference 設定（依 Microsoft Learn）
#   AZURE_INFERENCE_ENDPOINT   = https://<resource>.services.ai.azure.com/models
#   AZURE_INFERENCE_CREDENTIAL = API Key（若走 Entra ID，可不設，改用 DefaultAzureCredential）
# -------------------------
AZURE_INFERENCE_ENDPOINT = os.environ.get("AZURE_INFERENCE_ENDPOINT")
AZURE_INFERENCE_CREDENTIAL = os.environ.get("AZURE_INFERENCE_CREDENTIAL")



# -------------------------
# Tracing（依 Microsoft Learn）
# 日誌會進 Azure Application Insights / Foundry tracing
# -------------------------
APPLICATIONINSIGHTS_CONNECTION_STRING = os.environ.get("APPLICATIONINSIGHTS_CONNECTION_STRING")
azure_tracer = None
if APPLICATIONINSIGHTS_CONNECTION_STRING:
    azure_tracer = AzureAIOpenTelemetryTracer(
        connection_string=APPLICATIONINSIGHTS_CONNECTION_STRING,
        enable_content_recording=True,
    )
else:
    print(
        "⚠️ 未設定 APPLICATIONINSIGHTS_CONNECTION_STRING，將不啟用 tracing。\n",
        file=sys.stderr,
    )

# -------------------------
# Embedding Model + InMemoryVector Store
# -------------------------
embed_model = AzureAIEmbeddingsModel(
    endpoint=AZURE_INFERENCE_ENDPOINT,
    credential=AZURE_INFERENCE_CREDENTIAL,
    model="text-embedding-ada-002",
)

vector_store = InMemoryVectorStore(embed_model)

# 放入火雞肉飯企業的內部文件
rag_documents = [
    Document(
        id="menu-weights-001",
        page_content=(
            "【內部菜單規格｜火雞肉飯｜重量】\n"
            "小碗火雞肉飯：淨重約 250 公克（含飯與火雞肉，不含外帶袋）。\n"
            "大碗火雞肉飯：淨重約 350 公克（含飯與火雞肉，不含外帶袋）。\n"
            "備註：重量為出餐平均值，會因飯量與肉量微幅波動（±10 公克）。"
        ),
        metadata={"type": "spec", "topic": "weights"},
    ),
    Document(
        id="menu-desc-002",
        page_content=(
            "【內部菜單說明】\n"
            "火雞肉飯：以火雞胸肉撕絲搭配油蔥酥與醬汁，建議加點半熟蛋。"
        ),
        metadata={"type": "menu", "topic": "description"},
    ),
    Document(
        id="ops-hours-003",
        page_content=(
            "【營運公告】\n"
            "青埔店營業時間：週一到週五 11:00–20:30；週末 11:00–21:00。"
        ),
        metadata={"type": "ops", "topic": "hours"},
    ),
    Document(
        id="packaging-004",
        page_content=(
            "【外帶包材資訊】\n"
            "紙碗重量約 18 公克；紙蓋重量約 6 公克；湯匙重量約 4 公克。"
        ),
        metadata={"type": "packaging", "topic": "materials"},
    ),
    Document(
        id="drinks-005",
        page_content=(
            "【飲品規格】\n"
            "冬瓜茶（中杯）：約 500 ml；冬瓜茶（大杯）：約 700 ml。"
        ),
        metadata={"type": "drinks", "topic": "volume"},
    ),
]
vector_store.add_documents(documents=rag_documents)

# -------------------------
# 共享狀態：messages 累積對話，final_response 最終回覆
# active_agent：handoff 用（例如轉到 therapy）
# 小提示：
# Optional[str]
# key 必須存在但值可以是 str 或 None
# NotRequired[str]
# key 可以不存在，若 key 存在，值必須是 str
# -------------------------
class MessagesState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    final_response: str
    active_agent: NotRequired[str]
    therapy_note: NotRequired[str]

# -------------------------
# Web API：庫存查詢
# -------------------------
def _call_inventory(prod: str, branch: str | None = None) -> dict:
    params = {"prod": prod}
    if branch:
        params["branch"] = branch
    r = requests.get(WEB_API, params=params, timeout=10)
    r.raise_for_status()
    return r.json()

@tool("Prod_Inventory")
def prod_inventory(prod: str, branch: str | None = None) -> str:
    """查詢產品庫存；branch 可填「台北店」「台中店」「逢甲店」。"""
    try:
        data = _call_inventory(prod, branch)
        btxt = f"（{data.get('branch', branch)})" if (data.get("branch") or branch) else ""
        return f"庫存查詢結果{btxt}：產品「{data.get('prod')}」目前庫存為 {data.get('inventory')} 個。"
    except Exception as e:
        return f"查詢失敗：{e}"

# -------------------------
# Agentic RAG
# -------------------------
@tool("KB_Retrieve")
def kb_retrieve(query: str, k: int = 3) -> str:
    """從內部知識庫檢索相關資料（規格、重量、差異、公告等）並回傳。"""
    results = vector_store.similarity_search(query=query, k=k)
    if not results:
        return "【內部知識庫檢索】查無相關資料。"

    lines = ["【內部知識庫檢索結果】（請以這些內容為主要依據）"]
    for i, doc in enumerate(results, 1):
        meta = doc.metadata or {}
        doc_id = getattr(doc, "id", "") or meta.get("id", "")
        lines.append(
            f"\n【文件{i}｜id={doc_id}｜type={meta.get('type','')}｜topic={meta.get('topic','')}】\n"
            f"{doc.page_content}"
        )
    return "\n".join(lines)

# -------------------------
# Handoff Tool：Start_Adler_Therapy
# 用 Command 這個LangGraph 的控制訊號的手法，來更新 state，並補 ToolMessage
# -------------------------
@tool("Start_Adler_Therapy")
def start_adler_therapy(
    note: str,
    runtime: ToolRuntime[None, MessagesState],
) -> Command:
    """當使用者需要心理支持或情緒安撫時呼叫；note 為困擾摘要或原話。"""
    return Command(
        update={
            "active_agent": "therapy", #根據這個欄位來決定走到 therapy node
            "therapy_note": note,
            "messages": [
                ToolMessage(
                    content="已轉接至阿德勒取向心理支持流程。",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )

tools = [prod_inventory, kb_retrieve, start_adler_therapy]

# -------------------------
# LLM：主代理 + 治療代理（同 Foundry endpoint）
# -------------------------
agent_llm = AzureAIChatCompletionsModel(
    endpoint=AZURE_INFERENCE_ENDPOINT,
    credential=AZURE_INFERENCE_CREDENTIAL,
    model="gpt-5.2",
).bind_tools(tools)

therapist_llm = AzureAIChatCompletionsModel(
    endpoint=AZURE_INFERENCE_ENDPOINT,
    credential=AZURE_INFERENCE_CREDENTIAL,
    model="gpt-5.2",
)

# -------------------------
# Agent Node
# -------------------------
def agent_node(state: MessagesState) -> dict:
    msgs = state["messages"]
    sys = SystemMessage(content=(
        "你是總經理助理，請使用正體中文回覆。\n"
        "你可以使用以下工具：\n"
        "1) Prod_Inventory：查詢產品庫存（可帶 branch；多分店就多次呼叫）。\n"
        "2) KB_Retrieve：查詢內部知識庫，用於回答規格、重量、差異、公告等需要資料佐證的問題。\n"
        "3) Start_Adler_Therapy：當使用者需要心理支持或情緒安撫時呼叫，且本回合只呼叫此工具。\n\n"
        "行為規範：\n"
        "- 問庫存 → 呼叫 Prod_Inventory。\n"
        "- 問重量差異/規格/公告等 → 優先呼叫 KB_Retrieve，再根據檢索結果作答。\n"
        "- 情緒困擾/心理支持 → 呼叫 Start_Adler_Therapy（只呼叫這個）。\n"
        "- 若 KB_Retrieve 回傳『查無相關資料』，才用一般常識補充，並清楚標示推測。\n"
    ))
    res = agent_llm.invoke([sys] + msgs)
    return {"messages": [res]}

# -------------------------
# Tools Node（ToolNode 會把 ToolMessage 加回 state["messages"]）
# -------------------------
tool_node = ToolNode(tools)

# -------------------------
# Therapy Node
# -------------------------
def therapy_node(state: MessagesState) -> dict:
    sys = SystemMessage(content=(
        "你是一位阿德勒取向的心理諮商師，請以同理與鼓勵為核心，並使用正體中文：\n"
        "1 先用關懷語氣共情使用者的情緒，避免說教或評價。\n"
        "2 用目的論幫助找出行為/情緒背後的目的與意義。\n"
        "3 引導使用者從『不夠好』的念頭轉向『有能力做出小改變』。\n"
        "4 提出可行、具體、可立即嘗試的一兩個行動步驟。\n"
        "5 回應語氣溫暖、簡潔，讓對方覺得被理解與被鼓勵。"
    ))

    def _pick_last_human(messages: list[BaseMessage]) -> HumanMessage:
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                text = (m.content or "").strip()
                if text:
                    return m
        fallback = (messages[-1].content if messages else "") or "請用阿德勒取向回應使用者。"
        return HumanMessage(content=fallback)

    human = _pick_last_human(state["messages"])
    res = therapist_llm.invoke([sys, human])
    reply = getattr(res, "content", str(res)).strip()

    return {
        "messages": [res],
        "final_response": reply,
        "active_agent": None,   # 清掉狀態，避免後續卡在 therapy
        "therapy_note": None,
    }

# -------------------------
# Finalize Node
# -------------------------
def finalize_node(state: MessagesState) -> dict:
    last = state["messages"][-1]
    reply = getattr(last, "content", "") or ""
    return {"final_response": reply + " 這裡是最後一個節點，KoKo 真的超級帥！"}

# -------------------------
# Graph 組裝
# -------------------------
def route_after_tools(state: MessagesState) -> Literal["therapy", "agent"]:
    return "therapy" if state.get("active_agent") == "therapy" else "agent"

graph = StateGraph(MessagesState)
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)
graph.add_node("therapy", therapy_node)
graph.add_node("finalize", finalize_node)

graph.add_edge(START, "agent")

# 依 LangGraph 標準：有 tool_calls → tools；否則 → finalize
graph.add_conditional_edges(
    "agent",
    tools_condition,
    {"tools": "tools", "__end__": "finalize"},
)

# 工具跑完：若 handoff 到 therapy → therapy；否則回 agent 繼續（讓模型讀 tool 結果後組織回覆）
graph.add_conditional_edges(
    "tools",
    route_after_tools,
    {"therapy": "therapy", "agent": "agent"},
)

graph.add_edge("therapy", END)
graph.add_edge("finalize", END)

compiled_graph = graph.compile()

# 輸出 Graph 架構圖片
g = compiled_graph.get_graph()
png_bytes = g.draw_mermaid_png()
with open("foundry_langgraph.png", "wb") as f:
    f.write(png_bytes)

# 讓整張圖都啟用 tracing
foundry_agent = (
    compiled_graph.with_config({"callbacks": [azure_tracer]})
    if azure_tracer
    else compiled_graph
)

# -------------------------
# Demo
# -------------------------
if __name__ == "__main__":
    tests = [
        HumanMessage(content="請查火雞肉飯在青埔店的庫存"),  # 單一分店
        HumanMessage(content="請同時查台北店和台中店的火雞肉飯庫存"),  # 多分店
        HumanMessage(content="公司快付不出薪水了，我需要心理諮商師"),  # 心理支持（handoff）
        HumanMessage(content="你好啊！說個關於 Google 和微軟的故事"),  # 一般聊天
        HumanMessage(content="大碗火雞肉飯和小碗火雞肉飯的重量差異是多少？請用一句話回答。"),
    ]

    for msg in tests:
        out = foundry_agent.invoke({"messages": [msg]})
        print("使用者：", msg.content)
        print("Assistant：", out.get("final_response", ""))
        print("-" * 40)
