# macOS / Linux 一键命令。第一次先跑：make install
PY := .venv/bin/python
export PYTHONPATH := src

.PHONY: install test demo data eval eval-hash eval-llm eval-agent serve docker docker-run clean

install:            ## 建虚拟环境并装依赖（第一次要下载 torch，几分钟）
	python3 -m venv .venv
	$(PY) -m pip install -q --upgrade pip
	$(PY) -m pip install -q -r requirements-dev.txt

test:               ## 跑全部测试（离线，几秒）
	$(PY) -m pytest -q

demo:               ## 在完整 SciFact 库上跑 3 条示例
	$(PY) -m scicheck.cli --corpus data/full/corpus.jsonl --demo --explain

data:               ## 下载 SciFact 并构建完整论文库（5183 篇）
	$(PY) scripts/build_full.py

eval:               ## 完整 SciFact dev 评测：BM25 + embedding，规则判定
	$(PY) -m scicheck.evaluate --dataset full --retriever dense --save

eval-hash:          ## 对比基线：BM25 + 哈希向量
	$(PY) -m scicheck.evaluate --dataset full --retriever hash --save

eval-llm:           ## 大模型判定（先 export SCICHECK_PROVIDER / SCICHECK_API_KEY）
	$(PY) -m scicheck.evaluate --dataset full --retriever dense --judge llm --save

eval-agent:         ## 多轮查证 Agent（同样要先配 key）
	$(PY) -m scicheck.evaluate --dataset full --retriever dense --judge agent --save

serve:              ## 启动服务：网页 http://127.0.0.1:8000 ，接口文档 /docs
	SCICHECK_CORPUS=data/full/corpus.jsonl $(PY) -m uvicorn scicheck.api:app --port 8000

docker:             ## 构建镜像（内含完整论文库、embedding 模型和向量索引）
	docker build -t scicheck .

docker-run:         ## 运行镜像：http://127.0.0.1:8000 （要用大模型就先 export SCICHECK_API_KEY）
	docker run --rm -p 8000:8000 -e SCICHECK_PROVIDER=$${SCICHECK_PROVIDER:-deepseek} -e SCICHECK_API_KEY scicheck

clean:
	rm -rf .cache results trace.json .pytest_cache
