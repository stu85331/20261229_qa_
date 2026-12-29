import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import dotenv_values
from supabase import create_client

st.set_page_config(page_title="Supabase 資料表檢視", page_icon="🗂️", layout="wide")

TABLE = "qa_512"
SCHEMA = [
    {"欄位": "id", "預期 PostgreSQL 型態": "integer", "限制": "PRIMARY KEY"},
    {"欄位": "question", "預期 PostgreSQL 型態": "text", "限制": "NOT NULL"},
    {"欄位": "answer", "預期 PostgreSQL 型態": "text", "限制": "NOT NULL"},
    {"欄位": "embedding", "預期 PostgreSQL 型態": "vector(512)", "限制": "NOT NULL"},
]


def vector_values(value):
    if isinstance(value, str):
        value = json.loads(value)
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or not np.isfinite(vector).all():
        raise ValueError("Invalid embedding")
    return vector


def show_schema(rows=None):
    st.subheader("資料表結構")
    fields = pd.DataFrame(SCHEMA)
    if rows:
        actual = rows[0]
        fields["API 回傳型態"] = [
            type(actual[field]).__name__ if field in actual else "未回傳"
            for field in fields["欄位"]
        ]
        extra = sorted(set(actual) - set(fields["欄位"]))
        if extra:
            st.info("額外欄位：" + "、".join(extra))
    st.dataframe(fields, hide_index=True, use_container_width=True)
    st.caption("PostgreSQL 型態及限制來自建表 SQL；API 回傳型態取自實際資料。")


st.title("Supabase 資料表檢視")
st.caption("中文 QA 線上客服系統 / public.qa_512")
config = dotenv_values(Path(__file__).with_name(".env"), encoding="utf-8-sig")
url = (os.getenv("SUPABASE_URL") or config.get("SUPABASE_URL") or "").strip()
key = (
    os.getenv("SUPABASE_KEY")
    or os.getenv("SUPABASE_PUBLISHABLE_KEY")
    or config.get("SUPABASE_KEY")
    or config.get("SUPABASE_PUBLISHABLE_KEY")
    or ""
).strip()

with st.sidebar:
    st.header("連線設定")
    st.write("資料表：public.qa_512")
    st.write("URL：" + ("已設定" if url else "尚未設定"))
    st.write("API Key：" + ("已設定" if key else "尚未設定"))
    limit = st.selectbox("預覽筆數", [5, 10, 20, 50, 100], index=1)
    st.button("重新讀取", use_container_width=True)

if not url or not key:
    st.warning("請先在專案 .env 填入 Supabase URL 與 Publishable Key，再重新讀取。")
    st.code("SUPABASE_URL=https://your-project.supabase.co\nSUPABASE_KEY=your-publishable-key", language="bash")
    show_schema()
    st.stop()

try:
    with st.spinner("正在讀取 Supabase 資料表…"):
        client = create_client(url, key)
        response = client.table(TABLE).select("*", count="exact").order("id").limit(limit).execute()
        rows = response.data or []
except Exception as exc:
    code = getattr(exc, "code", None)
    st.error("讀取失敗。請檢查 URL、API Key、網路、資料表名稱與 RLS 讀取政策。")
    if isinstance(code, str) and code.isalnum():
        st.caption("API 錯誤代碼：" + code)
    show_schema()
    st.stop()

st.success("Supabase 查詢成功")
dimensions = []
preview = []
invalid = 0
for row in rows:
    try:
        vector = vector_values(row.get("embedding"))
        dimension = len(vector)
        dimensions.append(dimension)
    except (ValueError, TypeError):
        dimension = None
        invalid += 1
    preview.append({
        "ID": row.get("id"),
        "問題": row.get("question"),
        "回答": row.get("answer"),
        "向量維度": dimension,
    })

metrics = st.columns(3)
metrics[0].metric("可讀取資料總數", response.count if response.count is not None else "未知")
metrics[1].metric("預覽筆數", len(rows))
metrics[2].metric("預覽向量維度", ", ".join(map(str, sorted(set(dimensions)))) if dimensions else "—")
show_schema(rows)

if not rows:
    st.warning("查詢成功但沒有可讀取的資料。請確認資料已匯入且 RLS 允許讀取。")
    st.stop()

if invalid or any(dimension != 512 for dimension in dimensions):
    st.warning("預覽資料中有無效向量或維度不符的資料。")

st.subheader("問答資料預覽")
st.dataframe(
    pd.DataFrame(preview),
    hide_index=True,
    use_container_width=True,
    column_config={
        "ID": st.column_config.NumberColumn(width="small"),
        "問題": st.column_config.TextColumn(width="medium"),
        "回答": st.column_config.TextColumn(width="large"),
        "向量維度": st.column_config.NumberColumn(width="small"),
    },
)
st.subheader("向量內容")
index = st.selectbox("選擇預覽資料", range(len(rows)), format_func=lambda i: f"ID {rows[i].get('id')} — {rows[i].get('question')}")
try:
    selected = vector_values(rows[index].get("embedding"))
    st.caption(f"{len(selected)} 維 · L2 norm {np.linalg.norm(selected):.6f}")
    st.dataframe(pd.DataFrame({"維度": range(1, len(selected) + 1), "數值": selected}), hide_index=True, use_container_width=True)
except (ValueError, TypeError):
    st.warning("無法解析這筆資料的向量。")
