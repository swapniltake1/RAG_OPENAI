# RAG with Your Own Data + Local Docker Model Runner

This project demonstrates an end-to-end **Retrieval-Augmented Generation (RAG)** workflow using your own documents, Chroma vector storage, Gemini embeddings, and a **local Docker-served LLM** for offline-style inference.

It is organized as a practical notebook journey so you can learn each stage step by step, then run question answering against your private knowledge base.

---

## What This Project Covers

### Core Features

- Build a RAG pipeline from scratch using your own data.
- Ingest and chunk both plain text and PDF documents.
- Generate embeddings with `models/gemini-embedding-2-preview`.
- Persist vectors in a local Chroma database (`chroma_db/`).
- Perform similarity search and retrieval over your indexed data.
- Run an interactive retrieval + answer workflow.
- Switch generation from cloud to a **local Docker Model Runner** endpoint using an OpenAI-compatible API (`http://localhost:12434/engines/v1`).

### Why This Setup Is Useful

- Your source documents remain in your own environment.
- Vector database is stored locally and reusable across notebooks.
- Local model serving reduces dependency on external generation APIs for inference.
- The notebook flow makes experimentation and learning easier.

---

## Project Structure

```text
rag-implementation-with-own-data/
├── README.md
├── pyproject.toml
├── requirements.txt
├── main.py
├── src/
│   ├── 1.0_RAG_With_Own_Text.ipynb
│   ├── 2.0_RAG_With_PDF.ipynb
│   ├── 3.0_Simalirity_Search_VectorDB.ipynb
│   └── 4.0_Docker_Model_Runner.ipynb
└── chroma_db/
    └── ... (persisted vector index)
```

---

## Tech Stack

- **Python**
- **LangChain** (`langchain`, `langchain-classic`, `langchain-community`)
- **ChromaDB** (`chromadb`, `langchain-chroma`)
- **Google GenAI** (`google-genai`, `langchain-google-genai`) for embedding and cloud LLM notebooks
- **OpenAI-compatible client** (`langchain-openai`) for local Docker model endpoint
- **PyPDF** for PDF ingestion
- **Jupyter notebooks** for step-by-step implementation

---

## RAG Architecture

The project follows a standard Retrieval-Augmented Generation architecture where user documents are converted into embeddings, stored in Chroma, retrieved using similarity search, and passed as context to a generation model.

### High-Level RAG Flow

```mermaid
flowchart LR
    A["Text / PDF Documents"] --> B["Document Loader"]
    B --> C["Text Chunking"]
    C --> D["Gemini Embeddings"]
    D --> E["Chroma Vector Database"]

    Q["User Question"] --> R["Query Embedding"]
    R --> E
    E --> S["Similarity Search"]
    S --> T["Relevant Context"]
    T --> U["RAG Prompt"]
    U --> V["LLM"]
    V --> W["Generated Answer"]

    style A fill:#f9f,stroke:#333,stroke-width:1px
    style B fill:#bbf,stroke:#333,stroke-width:1px
    style C fill:#c7d2fe,stroke:#333,stroke-width:1px
    style D fill:#fff7ed,stroke:#333,stroke-width:1px
    style E fill:#dfd,stroke:#333,stroke-width:1px
    style Q fill:#dbeafe,stroke:#333,stroke-width:1px
    style S fill:#fde68a,stroke:#333,stroke-width:1px
    style T fill:#ffedd5,stroke:#333,stroke-width:1px
    style U fill:#e0e7ff,stroke:#333,stroke-width:1px
    style V fill:#ecfdf5,stroke:#333,stroke-width:1px
    style W fill:#dcfce7,stroke:#333,stroke-width:1px
```

### Local Docker Model Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Document Ingestion"]
        Text["Text Files"]
        PDF["PDF Documents"]
        Loader["LangChain Document Loaders"]
        Chunker["Recursive Character Text Splitter"]
        Embed["Gemini Embeddings"]
    end

    subgraph Storage["Local Vector Storage"]
        Chroma["Chroma Vector Database"]
    end

    subgraph Retrieval["Retrieval Pipeline"]
        Question["User Question"]
        QueryEmbed["Query Embedding"]
        Search["Similarity Search"]
        Context["Retrieved Context"]
    end

    subgraph Generation["Generation Layer"]
        Prompt["RAG Prompt"]
        Docker["Docker Model Runner"]
        Model["Qwen3 0.6B Local Model"]
        Answer["Generated Answer"]
    end

    Text --> Loader
    PDF --> Loader
    Loader --> Chunker
    Chunker --> Embed
    Embed --> Chroma

    Question --> QueryEmbed
    QueryEmbed --> Search
    Chroma --> Search
    Search --> Context
    Context --> Prompt
    Question --> Prompt
    Prompt --> Docker
    Docker --> Model
    Model --> Answer

    style Loader fill:#bbf
    style Chunker fill:#c7d2fe
    style Embed fill:#fff7ed
    style Chroma fill:#dfd
    style Search fill:#fde68a
    style Context fill:#ffedd5
    style Prompt fill:#e0e7ff
    style Docker fill:#dbeafe
    style Model fill:#ecfdf5
    style Answer fill:#dcfce7
```

### Notebook Learning Flow

```mermaid
flowchart TD
    N1["1. RAG With Own Text"] --> N2["2. RAG With PDF"]
    N2 --> N3["3. Similarity Search VectorDB"]
    N3 --> N4["4. Docker Model Runner"]
    N4 --> APP["Streamlit Web App"]

    N1 --> VDB["Persistent Chroma Database"]
    N2 --> VDB
    N3 --> VDB
    N4 --> VDB

    VDB --> APP

    style N1 fill:#bbf
    style N2 fill:#c7d2fe
    style N3 fill:#fff7ed
    style N4 fill:#dbeafe
    style VDB fill:#dfd
    style APP fill:#dcfce7
```

### Architecture Notes

- **Document ingestion:** Text and PDF files are loaded through LangChain document loaders.
- **Chunking:** Documents are split into smaller retrieval-friendly chunks.
- **Embeddings:** Gemini Embeddings convert document chunks and user queries into vectors.
- **Vector storage:** Chroma persists the embeddings locally in `chroma_db/`.
- **Retrieval:** Similarity search identifies the most relevant chunks for a question.
- **Prompt construction:** Retrieved context and the user's question are combined into the RAG prompt.
- **Generation:** The current local workflow sends the prompt to Docker Model Runner using an OpenAI-compatible endpoint.
- **Web application:** The project also exposes the workflow through a Streamlit application.

---

## End-to-End Workflow (What We Did)

Follow the notebooks in order:

### 1) `1.0_RAG_With_Own_Text.ipynb`

- Loaded environment configuration.
- Initialized Gemini chat model for early testing.
- Created `Document` objects from custom text data.
- Split text into chunks using `RecursiveCharacterTextSplitter`.
- Embedded chunks using `GoogleGenerativeAIEmbeddings`.
- Saved embeddings to local Chroma (`../chroma_db`).

### 2) `2.0_RAG_With_PDF.ipynb`

- Loaded PDFs with `PyPDFDirectoryLoader`.
- Split documents into retrieval-ready chunks.
- Embedded and stored chunks in the same Chroma database.
- Built retrieval + generation chain with a prompt template.
- Queried the indexed PDF knowledge through RAG.

### 3) `3.0_Simalirity_Search_VectorDB.ipynb`

- Reopened the persisted Chroma vector store.
- Performed similarity-based retrieval.
- Connected retriever with a Gemini chat model.
- Added interactive query handling via widgets for easier testing.

### 4) `4.0_Docker_Model_Runner.ipynb`

- Reused the **same embedding model and same Chroma store**.
- Replaced cloud generation model with local Docker-served model:
  - Model: `ai/qwen3:0.6B-F16`
  - Base URL: `http://localhost:12434/engines/v1`
- Built retrieval chain exactly as before.
- Answered questions using your indexed data with a locally served model backend.

---

## Setup Instructions

## 1. Clone the repository

```bash
git clone <your-repo-url>
cd rag-implementation-with-own-data
```

## 2. Create and activate a Python environment

```bash
python -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

Use either `requirements.txt` or `pyproject.toml` workflow.

```bash
pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

> Even when you use a local Docker-served LLM for generation, this project still uses Gemini embeddings for vector creation/loading in current notebooks.

---

## Running the Notebooks

Start Jupyter and execute notebooks in this order:

1. `src/1.0_RAG_With_Own_Text.ipynb`
2. `src/2.0_RAG_With_PDF.ipynb`
3. `src/3.0_Simalirity_Search_VectorDB.ipynb`
4. `src/4.0_Docker_Model_Runner.ipynb`

```bash
jupyter notebook
```

---

## Run Webapp

```bash
uv run streamlit run src/app.py
```

link: http://localhost:8501

---

## Docker Model Runner Notes

For the local model notebook (`4.0_Docker_Model_Runner.ipynb`) to work, ensure:

- A Docker-based model runner is running locally.
- It exposes an OpenAI-compatible endpoint at:
  - `http://localhost:12434/engines/v1`
- The selected model (`ai/qwen3:0.6B-F16`) is available in that runner.

If the service is not running, retrieval chain setup will succeed, but answer generation calls will fail.

---

## Data and Privacy Considerations

- Your vector index is stored locally in `chroma_db/`.
- Only data you load gets indexed.
- Keep API keys private and never commit `.env`.
- Review model and API usage policies before production use.

---

## Current Limitations

- Main implementation is notebook-based (not yet packaged as production modules).
- Embeddings currently depend on Gemini API.
- Local model quality and latency depend on your hardware/model size.
- The repository does not include Docker compose files; it assumes a running local model runner endpoint.

---

## Next Improvements

- Add scripted CLI pipeline (`ingest`, `query`, `evaluate`).
- Add full local embedding option for fully offline operation.
- Add Docker Compose for one-command local startup.
- Add automated tests and benchmark notebook outputs.

---

## Quick Summary

This project shows how to:

1. Build a local vector knowledge base from your own text/PDF files.
2. Retrieve relevant context with similarity search.
3. Generate final answers with either cloud or local models.
4. Use Docker-served local models while keeping the same retrieval architecture.

## Output of project:

<img width="1919" height="1078" alt="image" src="https://github.com/user-attachments/assets/faa9b141-e2a5-41fc-a023-9d61b93942b8" />

<img width="1919" height="1079" alt="image" src="https://github.com/user-attachments/assets/ee6ae369-29ca-47d3-860f-67fa150c5466" />

<img width="1920" height="2160" alt="image" src="https://github.com/user-attachments/assets/07b249c9-38e5-43c5-8b6f-28ef7916de9b" />

<img width="1920" height="2160" alt="image" src="https://github.com/user-attachments/assets/46d86e5e-7503-476b-addb-b4224a7600d2" />
