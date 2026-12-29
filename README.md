# AI 線上客服系統

以 Streamlit 建立臺灣社會福利問答介面，使用 BGE 中文語義模型及 Supabase 資料庫，直接顯示最佳答案，並可展開其他相關回答。

## 開發環境

- Python 3.13
- Streamlit
- FastEmbed / ONNX Runtime
- Supabase Python SDK
- NumPy
- python-dotenv

## 安裝及啟動

在 PowerShell 進入專案目錄。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

已有虛擬環境時可直接使用，不必重新建立。

在專案根目錄建立或編輯 .env，填入 Supabase 專案的實際 URL 及 Publishable Key。

```dotenv
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-publishable-key
```

請將 .env 保留在本機，避免將連線憑證提交到版本控制或公開分享。

執行客服 APP。

```powershell
.\.venv\Scripts\python.exe -m streamlit run main.py --server.port 8502
```

瀏覽 http://localhost:8502 。原有的資料表測試頁可繼續使用 8501。

## Streamlit Community Cloud 部署

部署時選擇 `main` 分支及 `main.py`，Python 版本可選擇 3.13。已部署的 APP 可從 Streamlit 工作區開啟 App settings，在 Secrets 頁籤填入以下 TOML 設定並儲存。內容請替換為本機 `.env` 中的實際值。

```toml
SUPABASE_URL = "https://your-project.supabase.co"
SUPABASE_KEY = "your-publishable-key"
```

雲端 APP 會讀取 Streamlit Secrets；本機執行仍可使用 `.env`。請勿將實際憑證加入 GitHub 倉庫。

## Supabase 資料表

使用 public.qa_512，欄位如下。

| 欄位 | PostgreSQL 型態 |
|---|---|
| id | integer PRIMARY KEY |
| question | text NOT NULL |
| answer | text NOT NULL |
| embedding | extensions.vector(512) NOT NULL |

首次匯入可依序在 SQL Editor 執行 supabase_sql_8 中的 01 至 08 檔案。

如果客服知識庫可公開讀取，且尚未設定讀取政策，可在 SQL Editor 執行以下語法。若已有適用的 SELECT policy，無須重複建立。

```sql
GRANT SELECT ON public.qa_512 TO anon, authenticated;
CREATE POLICY "QA public read"
ON public.qa_512
FOR SELECT TO anon, authenticated
USING (true);
```

## 查詢流程

1. 使用者可點選首頁的育兒津貼、急難救助或長照服務快捷問題，也可自行輸入問題並按下「送出查詢」。
2. BAAI/bge-small-zh-v1.5 模型將問題轉成 512 維向量並正規化。
3. 使用 Supabase Data API 分頁讀取 qa_512 的問答及既有向量。
4. NumPy 計算精確餘弦相似度，以分數由高至低排序。
5. 聊天介面直接顯示最相關的答案內容，另外兩筆放入預設收合的相關回答區塊。來源編號及相似度可透過「查詢依據」檢視。

資料集目前只有 300 筆，直接在 Python 進行精確比對即可使用既有資料表，不需額外建立資料庫 RPC。模型預設使用 CPU，並存放於 .venv/model_cache，首次使用時若尚未下載模型，需要網路連線。

## 專案檔案

- main.py：客服介面、模型載入、Supabase 讀取及相似度搜尋。
- requirements.txt：完整虛擬環境套件版本。
- README.md：安裝、設定與操作說明。
- test_supabase.py：原有資料表連線與向量檢視頁。
- qa_512.csv：300 筆問答及 512 維向量。
- supabase_sql_8/：分批匯入 SQL。

## 使用提醒

此模型僅供教學展示。相似度不代表答案正確率，實際福利政策與申請資格請以主管機關公告為準。
