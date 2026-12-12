"""LangChain 接入示例：把 RetrievalService 包成 BaseRetriever，LangChain 只负责编排。

运行（无需 Milvus / 真实 LLM）：
    pip install -e ".[langchain]" && python examples/langchain_rag.py
这里用一个假 LLM 演示链路；换成你自己的 ChatOpenAI/ChatTongyi 等即可。
"""
import io
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough

from rag_engine.application import Application
from rag_engine.config import Settings
from rag_engine.container import build_components
from rag_engine.integrations.langchain import EnterpriseRetriever
from rag_engine.models import Identity

settings = Settings()
settings.database.url = "sqlite://"
settings.ingest.upload_dir = "./data/example_uploads"
comps = build_components(settings)
app = Application(comps)

admin = Identity("demo", "admin", roles=("rag_admin",))
doc = "# 差旅制度\n\n## 住宿\n国内出差住宿标准：一线城市每晚 600 元，其他城市 400 元。".encode()
app.submit_document(admin, fileobj=io.BytesIO(doc), filename="travel.md", kb_id="kb", wait=True)

# identity 必须来自网关认证（JWT 验签后），这里演示直接构造
retriever = EnterpriseRetriever(service=comps.retrieval, identity=Identity("demo", "alice"), top_k=4)

prompt = ChatPromptTemplate.from_template("请只根据资料回答。\n资料：\n{context}\n\n问题：{question}")
llm = FakeListChatModel(responses=["（示例）一线城市每晚 600 元。"])


def format_docs(docs):
    return "\n\n".join(f"[{i}] ({d.metadata['title_path']})\n{d.page_content}" for i, d in enumerate(docs, 1))


chain = {"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser()
print(chain.invoke("国内出差住宿标准是多少？"))
