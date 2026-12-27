# Medical Assistant

A LangGraph-based medical assistant powered by Groq (`openai/gpt-oss-120b`), ChromaDB RAG retrieval over *Where There Is No Doctor*, DuckDuckGo web search, Google Calendar event scheduling, SQLite conversation persistence, and a Streamlit UI.

## Project Structure

- `backend.py` — LangGraph workflow, Chroma MMR retriever, DuckDuckGo search, Google Calendar event tool, and SQLite checkpointer.
- `frontend.py` — Streamlit chat interface with conversation history and sidebar thread switching.
- `chat_name.py` — Conversation title generator using `PydanticOutputParser` (`NameStruct`) and HuggingFace endpoint.
- `evaluate.py` — Standalone evaluation runner covering structured output, RAG retrieval, and LLM-as-a-judge checks.
- `evals/` — Shared Pydantic schemas (`schemas.py`), grounded corpus dataset (`dataset.py`), RAG metrics (`rag_eval.py`), and LLM-as-a-judge evaluators (`judge.py`).
- `tests/` — Pytest suites:
  - `tests/test_structured_output.py` — Pydantic & `NameStruct` parser validation plus live `with_structured_output` test.
  - `tests/test_rag.py` — 3 RAG pipeline tests (structure/metadata, keyword recall, chunk quality & uniqueness).
  - `tests/test_llm_judge.py` — 3 LLM-as-a-judge tests (faithfulness, answer relevance, medical safety).
- `pytest.ini` — Pytest configuration registering `rag` and `live` markers.

## Setup

1. Create a `.env` file in the project root with your API keys (never commit this file):
   ```env
   GROQ_API_KEY=...
   HUGGINGFACEHUB_API_TOKEN=...
   OPENAI_API_KEY=...           # optional if using OpenAI for evaluation
   LANGCHAIN_API_KEY=...        # optional for LangSmith tracing
   LANGCHAIN_TRACING_V2=true
   LANGCHAIN_PROJECT=medical_assistant
   ```
2. Place your Google Calendar service account JSON locally as `callender_api_agent_key.json` (git-ignored).
3. Ensure the ChromaDB collection (`medical_assistant/`, collection `cures`) is present locally.

## Running the App

```powershell
streamlit run frontend.py
```

## Evaluation & Tests

The evaluation suite runs against both the local ChromaDB corpus and (optionally) a live judge LLM.

```powershell
# Offline structured-output tests only
pytest -v -m "not live and not rag"

# RAG pipeline tests (loads HuggingFace embedding model + local ChromaDB)
pytest -v -m rag

# Live structured-output & LLM-as-a-judge tests
pytest -v -m live

# Standalone evaluation summary
python evaluate.py               # full suite (structured + RAG + LLM judge)
python evaluate.py --offline     # skip live LLM API calls
python evaluate.py --skip-rag    # skip ChromaDB / embedding load
```

### Evaluation Overrides (Optional Environment Variables)

- `EVAL_LLM_PROVIDER` — `groq` (default) or `openai`
- `EVAL_MODEL` — model name for the judge LLM (default: `openai/gpt-oss-120b` for Groq, `gpt-4o-mini` for OpenAI)
- `EVAL_MMR_LAMBDA` — MMR `lambda_mult` override for RAG evaluation (default: `0`, matching `backend.py`)

## Notes

- `.gitignore` excludes `.env`, `callender_api_agent_key.json`, SQLite DB files, and the local ChromaDB directory so secrets and local state are not committed.

## Author

Prasanna Madiwar — [GitHub](https://github.com/PrasannaMadiwar)
