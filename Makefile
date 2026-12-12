PY ?= python3
export PYTHONPATH := src

.PHONY: help install install-dev test test-unit demo run worker eval up down logs init lint zip clean

help:
	@echo "make install-dev   安装开发依赖"
	@echo "make test          运行全部测试（unittest 兼容，也可直接 pytest）"
	@echo "make demo          无外部依赖的内存演示"
	@echo "make run           本地启动 API（内存后端，dev_header 认证）"
	@echo "make up / down     docker compose 启动 / 停止整套环境"
	@echo "make eval          在示例数据上跑 Dense/Sparse/Hybrid/Hybrid+Rerank 对照评测"

install:
	$(PY) -m pip install -e ".[api,milvus,redis,postgres,parsers,langchain]"

install-dev:
	$(PY) -m pip install -e ".[dev]"

test:
	$(PY) -m unittest discover -s tests -t . -v

demo:
	$(PY) -m rag_engine demo

run:
	$(PY) -m rag_engine serve --port 8080

worker:
	$(PY) -m rag_engine worker

init:
	$(PY) -m rag_engine init

eval:
	$(PY) -m rag_engine demo

up:
	docker compose up -d --build

down:
	docker compose down

logs:
	docker compose logs -f rag-api rag-worker

lint:
	ruff check src tests

clean:
	rm -rf data .pytest_cache build dist *.egg-info
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
