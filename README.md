# CivicAssist — AI-Powered Civic Issue Reporting & Municipal Admin System

CivicAssist enables citizens to report civic sense and urban infrastructure issues by uploading photos, descriptions, and locations, while giving municipal administrators a categorized dashboard backed by local AI triage, vector similarity search, RAG resolution guidelines, and executable agent tools.

## Tech Stack Architecture

| Component | Role in CivicAssist | Implementation |
|---|---|---|
| **Web Frontend** | Citizen portal, Track & Validate portal, Admin Dashboard with live workflow, AI Assistant UI (HTML/CSS/JS) | [frontend/index.html](frontend/index.html), [frontend/static/styles.css](frontend/static/styles.css), [frontend/static/app.js](frontend/static/app.js) |
| **FastAPI** | Serves the web UI and REST API (`/complaints`, `/complaints/{id}/decision`, `/complaints/{id}/validate`, `/stats`, `/rag/query`, `/agent/chat`) | [app/main.py](app/main.py) |
| **LangChain PDF Engine** | Ingests municipal PDFs (`PyPDFLoader` + `RecursiveCharacterTextSplitter` + `FAISS` + `ChatOllama`), decides SLA/escalation/actions after type & priority triage | [app/langchain_pdf.py](app/langchain_pdf.py) |
| **Ollama** | Local LLM for complaint understanding, RAG synthesis, and tool calling | [app/llm_agent.py](app/llm_agent.py) |
| **Pydantic** | Strict schema validation of AI outputs (category, priority, summary, department) & API contracts | [app/schemas.py](app/schemas.py) |
| **Sentence Transformers** | Converts complaint text and municipal SOPs into 384-dim L2-normalized embeddings (`all-MiniLM-L6-v2`) | [app/embeddings.py](app/embeddings.py) |
| **FAISS** | Vector similarity search for duplicate/similar past complaints & RAG chunk retrieval | [app/vector_store.py](app/vector_store.py) |
| **SQLite** | Persistent relational store for complaint IDs, image paths, locations, categories, priorities, and statuses | [app/database.py](app/database.py) |
| **RAG** | Retrieves municipal resolution SOPs, departments, and SLAs from `knowledge_base/` | [app/rag.py](app/rag.py), [knowledge_base/municipal_resolution_guidelines.md](knowledge_base/municipal_resolution_guidelines.md) |
| **Agent Tools** | Backend tools (`search_complaints`, `find_similar_complaints`, `get_resolution_guidelines`, `register_complaint`, `update_complaint_status`) | [app/tools.py](app/tools.py) |

## Quick Start

### 1. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 2. Pull a Local Ollama Model (Recommended)
Make sure Ollama is running, then pull a local model (e.g., `llama3.2`, or a vision model like `llava` / `llama3.2-vision` if you want image-aware triage):
```powershell
ollama pull llama3.2
```
> Note: If no Ollama model is pulled yet, CivicAssist automatically uses a deterministic rule + RAG fallback so the app remains fully functional while displaying `rule-fallback` / `tool-router` as the analysis source.

### 3. Start the CivicAssist Web App & API
```powershell
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

### Import Sample Complaints
To load a complaint dataset in JSON format into the local database and search index:
```powershell
python scripts\import_complaints_json.py "C:\path\to\complaints.json"
```
The importer maps supported issue domains and statuses, creates a PDF-guideline workflow for each record, keeps source complaint IDs, and skips IDs already in the database. Remote evidence URLs are displayed as links; the CNN assessor only evaluates local uploaded image files.

### 4. Run Automated Tests
```powershell
pytest -v
```
