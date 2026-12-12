#!/usr/bin/env bash
# docker compose 启动（dev_header 认证）后的 API 调用示例。
set -euo pipefail
BASE=${BASE:-http://localhost:8080}
ADMIN=(-H "X-Tenant-ID: demo" -H "X-User-ID: admin" -H "X-Roles: rag_admin")
USER_H=(-H "X-Tenant-ID: demo" -H "X-User-ID: alice")
FIN_H=(-H "X-Tenant-ID: demo" -H "X-User-ID: bob" -H "X-Groups: dept:finance")

echo "== 上传公开文档（同步等待完成）"
curl -s "${ADMIN[@]}" -F "file=@src/rag_engine/sample_data/docs/差旅管理制度.md" -F kb_id=kb_company -F wait=true "$BASE/v1/documents" | python3 -m json.tool

echo "== 上传仅财务部可见的文档"
curl -s "${ADMIN[@]}" -F "file=@src/rag_engine/sample_data/docs/财务部薪酬管理办法.md" -F kb_id=kb_company -F acl_groups=dept:finance -F wait=true "$BASE/v1/documents" | python3 -m json.tool

echo "== 普通员工检索"
curl -s "${USER_H[@]}" -H 'Content-Type: application/json' -d '{"query":"国内出差住宿标准","top_k":3}' "$BASE/v1/retrieve" | python3 -m json.tool | head -40

echo "== 绩效奖金：普通员工 vs 财务部"
curl -s "${USER_H[@]}" -H 'Content-Type: application/json' -d '{"query":"绩效奖金怎么核算","top_k":3}' "$BASE/v1/retrieve" | python3 -c "import sys,json; print('alice:', [i['title'] for i in json.load(sys.stdin)['items']])"
curl -s "${FIN_H[@]}"  -H 'Content-Type: application/json' -d '{"query":"绩效奖金怎么核算","top_k":3}' "$BASE/v1/retrieve" | python3 -c "import sys,json; print('bob  :', [i['title'] for i in json.load(sys.stdin)['items']])"
