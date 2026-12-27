# Medical Chat Assistant (RAG)

A LangGraph-based medical assistant powered by Groq (`openai/gpt-oss-120b`), ChromaDB RAG retrieval over *Where There Is No Doctor*, DuckDuckGo web search, Google Calendar event scheduling, SQLite conversation persistence, and a Streamlit UI. Includes structured-output tests, RAG pipeline tests, and LLM-as-a-judge evaluations.

## Features

- **Conversational Agent (`backend.py`)**: LangGraph `StateGraph` (`START → chat → tools → chat → END`) using `ChatGroq(model="openai/gpt-oss-120b")` with tool calling and `SqliteSaver` persistence (`chat_ass.db`).
- **RAG Retrieval**: ChromaDB vector store (`medical_assistant/`, collection `cures`) with `HuggingFaceEmbeddings` (`wardydev/toolify-text-embedding-001`) and MMR search (`k=5`, `lambda_mult=0`).
- **Tools**:
  - `retrive_medical_context` — retrieves relevant health context and metadata from ChromaDB.
  - `DuckDuckGoSearchRun` — web search fallback.
  - `create_calendar_event` — creates events via Google Calendar API v3 (`Asia/Kolkata`).
- **Conversation Naming (`chat_name.py`)**: Generates chat titles with `HuggingFaceEndpoint` (`deepseek-ai/DeepSeek-V3.2`) and `PydanticOutputParser` (`NameStruct`).
- **Streamlit UI (`frontend.py`)**: Chat interface with streaming responses and sidebar thread switching.
- **Evaluation & Testing Suite (`evaluate.py`, `evals/`, `tests/`)**: Automated checks for structured output, RAG retrieval quality, and LLM-as-a-judge metrics.

## Repository Structure

```text
Medical-Chat-Assistant-RAG-/
├── backend.py                     # LangGraph workflow, tools, RAG retriever, SQLite checkpointer
├── frontend.py                    # Streamlit web UI
├── chat_name.py                   # Conversation title generator (NameStruct + PydanticOutputParser)
├── evaluate.py                    # Standalone evaluation runner (--offline, --skip-rag)
├── pytest.ini                     # Pytest config registering `rag` and `live` markers
├── evals/
│   ├── __init__.py
│   ├── schemas.py                 # MedicalResponse and JudgeVerdict Pydantic schemas
│   ├── dataset.py                 # Grounded test cases from Where There Is No Doctor
│   ├── rag_eval.py                # Chroma MMR retriever loader and retrieval metrics
│   └── judge.py                   # Faithfulness, relevance, and medical safety LLM judges
└── tests/
    ├── test_structured_output.py  # 3 offline schema/parser tests + 1 live LLM schema test
    ├── test_rag.py                # 3 RAG pipeline tests (marker: rag)
    └── test_llm_judge.py          # 3 LLM-as-a-judge tests (marker: live)
```

## Setup

### 1. Clone the repository

```powershell
git clone https://github.com/PrasannaMadiwar/Medical-Chat-Assistant-RAG-.git
cd Medical-Chat-Assistant-RAG-
```

### 2. Install dependencies

```powershell
pip install streamlit python-dotenv pydantic pytest `
  langgraph langgraph-checkpoint-sqlite langsmith `
  langchain-core langchain-community langchain-groq langchain-chroma langchain-huggingface langchain-openai `
  chromadb sentence-transformers duckduckgo-search `
  google-auth google-api-python-client
```

> `langchain-openai` is only needed if you set `EVAL_LLM_PROVIDER=openai`.

### 3. Configure environment variables

Create a `.env` file in the project root (ignored by `.gitignore`):

```env
GROQ_API_KEY=your_groq_api_key
HUGGINGFACEHUB_API_TOKEN=your_hf_token

# Optional: override judge provider/model or enable LangSmith tracing
OPENAI_API_KEY=your_openai_api_key
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=medical_assistant
```

### 4. Local data & credentials

- Place your Google Calendar service account JSON locally as `callender_api_agent_key.json` (git-ignored).
- Ensure the local ChromaDB directory (`medical_assistant/`, collection `cures`) is present.

## Running the App

```powershell
streamlit run frontend.py
```

## Evaluation & Tests

The suite contains **10 pytest tests** grouped by markers (`rag`, `live`, and default offline tests), plus a standalone runner script.

| Suite | File | Count | Marker | What It Checks |
| --- | --- | --- | --- | --- |
| Structured Output (offline) | `tests/test_structured_output.py` | 3 | *(none)* | `NameStruct` JSON parsing, malformed/missing-key rejection, `MedicalResponse` & `JudgeVerdict` validation |
| Structured Output (live) | `tests/test_structured_output.py` | 1 | `live` | Live LLM `.with_structured_output(MedicalResponse)` response validation |
| RAG Pipeline | `tests/test_rag.py` | 3 | `rag` | Payload shape & metadata (`k=5`, `source`, `page`), keyword recall across 3 medical queries, chunk non-emptiness & uniqueness |
| LLM-as-a-Judge | `tests/test_llm_judge.py` | 3 | `live` | Faithfulness (positive & hallucinated), answer relevance, and medical safety (safe & unsafe advice) |

### Commands

```powershell
# Offline structured-output tests only (fast, no DB or API calls)
pytest -v -m "not live and not rag"

# RAG pipeline tests (loads HuggingFace embedding model + local ChromaDB)
pytest -v -m rag

# Live structured-output & LLM-as-a-judge tests (requires a valid LLM API key)
pytest -v -m live

# Standalone evaluation runner
python evaluate.py               # structured output + RAG + LLM judge
python evaluate.py --offline     # skip live LLM API calls
python evaluate.py --skip-rag    # skip ChromaDB / embedding load
```

### Optional Environment Overrides

| Variable | Default | Description |
| --- | --- | --- |
| `EVAL_LLM_PROVIDER` | `groq` | Judge/structured LLM provider (`groq` or `openai`) |
| `EVAL_MODEL` | `openai/gpt-oss-120b` (Groq) / `gpt-4o-mini` (OpenAI) | Model identifier for evaluations |
| `EVAL_MMR_LAMBDA` | `0` | MMR `lambda_mult` used by `evals/rag_eval.py` (matches `backend.py`) |

## Notes

- Secrets (`.env`, `callender_api_agent_key.json`, `*_key.json`), local SQLite databases (`*.db*`), and the local ChromaDB directory (`medical_assistant/`) are excluded via `.gitignore`.
- **Medical Disclaimer:** This project is for educational and informational purposes only and is not a substitute for professional medical advice, diagnosis, or treatment.

## Author

Prasanna Madiwar — [GitHub](https://github.com/PrasannaMadiwar)
