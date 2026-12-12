"""LangGraph 接入示例（检索 → 生成 两节点）。需要：pip install langgraph langchain-core

同样只依赖 RetrievalService：多路召回、权限、降级都在服务内部，图里只关心业务流程。
本示例未随项目 CI 运行（依赖 langgraph），接入时请按你使用的 langgraph 版本核对 API。
"""
from typing import List, TypedDict

from langgraph.graph import END, StateGraph

from rag_engine.models import Identity, RetrievalRequest


class State(TypedDict):
    question: str
    context: List[str]
    answer: str


def build_graph(retrieval_service, identity: Identity, llm_call):
    def retrieve(state: State):
        res = retrieval_service.retrieve(RetrievalRequest(query=state["question"], top_k=6), identity)
        return {"context": [f"[{i}] {it.text}" for i, it in enumerate(res.items, 1)]}

    def generate(state: State):
        prompt = "请仅依据资料回答并标注[编号]。\n资料：\n" + "\n".join(state["context"]) + f"\n问题：{state['question']}"
        return {"answer": llm_call(prompt)}

    g = StateGraph(State)
    g.add_node("retrieve", retrieve)
    g.add_node("generate", generate)
    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "generate")
    g.add_edge("generate", END)
    return g.compile()
