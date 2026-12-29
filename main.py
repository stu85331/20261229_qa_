"""AI 線上客服系統：Supabase QA 資料與中文語義搜尋。"""

import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
from dotenv import dotenv_values
from fastembed import TextEmbedding
from supabase import create_client

BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "BAAI/bge-small-zh-v1.5"
MODEL_CACHE = BASE_DIR / ".venv" / "model_cache"
TABLE_NAME = "qa_512"
DIMENSION = 512
TOP_K = 3
# 首頁快捷問題與手動輸入共用同一套語義搜尋流程。
QUICK_QUESTIONS = [
    ("育兒津貼", "如何申請育兒津貼？"),
    ("急難救助", "遇到經濟困難，如何申請急難救助？"),
    ("長照服務", "家中長輩需要照顧，如何申請長照服務？"),
]

CSS = """
<style>
.stApp { background: #f3f6fa; }
[data-testid="stMainBlockContainer"] { max-width: 920px; padding-top: 2rem; padding-bottom: 2rem; }
.hero { background: linear-gradient(125deg,#12324c,#176b72); color: #fff;
        border-radius: 22px; padding: 30px 34px; margin-bottom: 14px; }
.hero h1 { color: #fff; font-size: clamp(1.8rem,4vw,2.55rem); margin: 0 0 12px; }
.hero p { color: #e4f2f4; margin: 0; line-height: 1.7; }
[data-testid="stChatMessage"] { background: #fff; border-radius: 18px; padding: 16px 18px;
    border: 1px solid #dce6ed; margin: 10px 0; box-shadow: 0 3px 12px #17334b08; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: #e2effb; margin-left: 16%; border-color: #c8e0f5; flex-direction: row-reverse; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { margin-right: 5%; }
[data-testid="stChatMessageContent"] { min-width: 0; }
[data-testid="stChatMessageContent"] p { line-height: 1.8; color: #1d3447; }
[data-testid="stForm"] { background: #fff; border: 1px solid #dce6ed; border-radius: 18px; padding: 18px; }
[data-testid="stFormSubmitButton"] button { background: #146b73; color: white; border-color: #146b73;
    border-radius: 10px; font-weight: 600; min-height: 46px; }
[data-testid="stFormSubmitButton"] button:hover { background: #10535a; color: white; }
.notice { background: #e9f0f5; border-radius: 13px; padding: 16px 20px; color: #40556a; font-size: .92rem; }
.notice strong { color: #27465c; }
@media(max-width:600px) {
    .hero { padding: 23px; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { margin-left: 4%; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) { margin-right: 0; }
}
</style>
"""


def connection_settings():
    """讀取 Streamlit Secrets、環境變數或本機 .env。"""
    config = dotenv_values(BASE_DIR / ".env", encoding="utf-8-sig")
    try:
        secrets = st.secrets.to_dict()
    except FileNotFoundError:
        secrets = {}
    url = (
        os.getenv("SUPABASE_URL")
        or secrets.get("SUPABASE_URL")
        or config.get("SUPABASE_URL")
        or ""
    )
    key = (
        os.getenv("SUPABASE_KEY")
        or os.getenv("SUPABASE_PUBLISHABLE_KEY")
        or secrets.get("SUPABASE_KEY")
        or secrets.get("SUPABASE_PUBLISHABLE_KEY")
        or config.get("SUPABASE_KEY")
        or config.get("SUPABASE_PUBLISHABLE_KEY")
        or ""
    )
    return url.strip(), key.strip()


@st.cache_resource
def load_model():
    """重用已下載的 CPU 模型，首次安裝時將自動下載。"""
    return TextEmbedding(model_name=MODEL_NAME, cache_dir=str(MODEL_CACHE))


def normalized_vector(value):
    """解析 pgvector 回傳的字串或陣列，並驗證 512 維有限數值。"""
    if isinstance(value, str):
        value = json.loads(value)
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
        raise ValueError("Invalid vector dimensions or values")
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid vector norm")
    return vector / norm


def fetch_qa(url, key):
    """透過 Supabase Data API 分頁取出問答及既有向量。"""
    client = create_client(url, key)
    rows = []
    page_size = 100
    offset = 0
    while True:
        response = (
            client.table(TABLE_NAME)
            .select("id,question,answer,embedding", count="exact")
            .order("id")
            .range(offset, offset + page_size - 1)
            .execute()
        )
        page = response.data or []
        rows.extend(page)
        offset += len(page)
        if not page or (response.count is not None and offset >= response.count):
            break
        if response.count is None and len(page) < page_size:
            break
    return rows


def search_qa(question, url, key):
    """先將問題向量化，再對遠端資料執行精確餘弦相似度排名。"""
    model = load_model()
    query_vector = normalized_vector(next(iter(model.embed([question]))))
    rows = fetch_qa(url, key)
    if not rows:
        raise LookupError("No readable QA rows")

    valid_rows = []
    vectors = []
    for row in rows:
        try:
            vector = normalized_vector(row.get("embedding"))
        except (ValueError, TypeError):
            continue
        if not row.get("question") or not row.get("answer"):
            continue
        valid_rows.append(row)
        vectors.append(vector)

    if not vectors:
        raise LookupError("No valid 512-dimensional vectors")

    # 正規化向量的內積等於餘弦相似度，數值愈高代表語義愈接近。
    scores = np.clip(np.stack(vectors) @ query_vector, -1.0, 1.0)
    ranked = np.argsort(-scores, kind="stable")[:TOP_K]
    results = [
        {
            "id": valid_rows[i]["id"],
            "question": valid_rows[i]["question"],
            "answer": valid_rows[i]["answer"],
            "score": float(scores[i]),
        }
        for i in ranked
    ]
    return results, len(valid_rows)


def render_message(message):
    """直接呈現最相關的客服回答，其他候選與搜尋依據預設收合。"""
    with st.chat_message(message["role"]):
        if "results" not in message:
            st.write(message["text"])
            return

        best, *alternatives = message["results"]
        # 保留知識庫原有的回答內容，避免自行改寫造成福利資訊錯誤。
        st.write(best["answer"])

        if alternatives:
            with st.expander(f"查看更多相關回答（{len(alternatives)}）", expanded=False):
                for index, result in enumerate(alternatives, 1):
                    if index > 1:
                        st.divider()
                    st.write(result["answer"])
                    st.caption(f"資料來源 QA #{result['id']} · 相似度 {result['score']:.3f}")

        with st.expander("查詢依據", expanded=False):
            st.caption(
                f"最佳答案來源 QA #{best['id']} · 餘弦相似度 {best['score']:.3f} "
                f"· 共比對 {message['count']} 筆有效問答。相似度僅反映語義接近程度。"
            )



def main():
    st.set_page_config(page_title="AI 線上客服系統", page_icon="💬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><h1>AI 線上客服系統</h1>'
        '<p>臺灣社會福利諮詢｜輸入您的問題，系統將以中文語義搜尋，'
        '從社會福利知識庫找出最相關的回答。</p></div>',
        unsafe_allow_html=True,
    )
    url, key = connection_settings()
    if not url or not key:
        st.warning("尚未設定 Supabase 連線。請在 Streamlit App settings 的 Secrets（雲端部署）或專案 .env（本機執行）設定 SUPABASE_URL 與 SUPABASE_KEY。")

    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "text": "您好！請問您想了解哪一項社會福利？您可以點選下方的常見問題，或直接輸入想查詢的內容。",
            }
        ]

    title, reset = st.columns([4, 1], vertical_alignment="center")
    title.subheader("客服對話")
    if reset.button("清除對話", use_container_width=True):
        st.session_state.pop("messages", None)
        st.rerun()

    for message in st.session_state.messages:
        render_message(message)

    # 尚無使用者對話時顯示三個常見問題，按下後直接送出查詢。
    quick_question = None
    if len(st.session_state.messages) == 1:
        st.markdown("**常見問題**")
        quick_columns = st.columns(3)
        for index, (label, prompt) in enumerate(QUICK_QUESTIONS):
            with quick_columns[index]:
                if st.button(
                    label,
                    key=f"quick_{index}",
                    help=prompt,
                    use_container_width=True,
                    disabled=not (url and key),
                ):
                    quick_question = prompt

    # 表單只在使用者按下送出時查詢，避免輸入中反覆執行模型。
    with st.form("question_form", clear_on_submit=True):
        question = st.text_area(
            "您的問題",
            placeholder="例如：家裡收入不夠，可以申請什麼補助？",
            height=100,
            max_chars=500,
        )
        submitted = st.form_submit_button("送出查詢", use_container_width=True, disabled=not (url and key))

    if submitted or quick_question is not None:
        question = (quick_question if quick_question is not None else question).strip()
        if not question:
            st.warning("請先輸入想查詢的問題。")
        else:
            st.session_state.messages.append({"role": "user", "text": question})
            with st.spinner("正在將問題轉換為 512 維向量並搜尋相關問答…"):
                try:
                    results, count = search_qa(question, url, key)
                    st.session_state.messages.append(
                        {"role": "assistant", "results": results, "count": count}
                    )
                except LookupError:
                    st.session_state.messages.append(
                        {"role": "assistant", "text": "目前沒有可讀取的有效問答，請確認資料已匯入及 RLS 讀取權限。"}
                    )
                except Exception:
                    # 不顯示底層例外內容，避免連線憑證或內部設定出現在畫面。
                    st.session_state.messages.append(
                        {"role": "assistant", "text": "查詢暫時失敗，請確認 Supabase 連線、網路及中文向量模型設定後再試。"}
                    )
            st.rerun()

    st.markdown(
        '<div class="notice"><strong>使用提醒</strong><br>'
        '此模型僅供教學展示。搜尋結果來自既有知識庫，可能與最新福利政策或個人資格有所差異。'
        '實際申請條件及補助資訊請以主管機關公告為準。</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
