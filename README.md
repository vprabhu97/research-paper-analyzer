# 🔬 Research Paper Analyzer & Comparator

> An AI-powered web application that uses **Retrieval-Augmented Generation (RAG)** to deeply analyze research papers and compare them side by side — extracting summaries, key insights, research gaps, and producing structured comparisons.

<br>

---

## 📸 Demo

### 📄 Paper Summary
![Paper Summary](screenshots/Paper_Analysis_Summary.png)

### 💡 Key Insights Extraction
![Key Insights](screenshots/Paper_Analysis_Insights.png)

### 🔍 Research Gaps Detection
![Research Gaps](screenshots/Paper_Analysis_Gaps.png)

### ⚖️ Paper Comparison — Quick Reference Table
![Comparison Page 1](screenshots/Paper_Comparision_Page1.png)

### ⚖️ Paper Comparison — Detailed Analysis
![Comparison Page 2](screenshots/Paper_Comparision_Page2.png)

<br>

---

## ✨ Features

### 📄 Single Paper Analysis
| Mode | Description |
|---|---|
| **Summary** | Structured overview — objectives, methodology, key results, and conclusions |
| **Key Insights** | 5–7 extracted insights with significance explanations |
| **Research Gaps** | Limitations and open problems with suggested future research directions |

### ⚖️ Compare Two Papers Side by Side
- Quick reference comparison table (topic, methodology, dataset, contribution)
- Shared themes and common ground identification
- Key differences in approach, scope, and findings
- Novelty assessment — which paper contributes more and why
- How the papers complement each other
- Tailored reading recommendation based on the reader's goal

<br>

---

## 🏗️ Architecture

```
User uploads PDF(s)
        │
        ▼
 PyPDFLoader (LangChain)
        │
        ▼
 RecursiveCharacterTextSplitter
  chunk_size=600 · overlap=80
        │
        ▼
 HuggingFace Embeddings
 sentence-transformers/all-MiniLM-L6-v2
        │
        ▼
 FAISS Vector Store ◄──── Similarity Search (top-k chunks)
        │
        ▼
 Structured Prompt + Retrieved Context
        │
        ▼
 OpenAI gpt-4o-mini
        │
        ▼
 Markdown Response ──► Gradio UI
```

> **For paper comparison:** Both PDFs are embedded into separate FAISS stores. Each chunk is labelled `[Paper A]` or `[Paper B]` before embedding, then both stores are **merged** so the retriever draws from both papers simultaneously — giving the LLM the context it needs to perform a grounded, attributed comparison.

<br>

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **LLM** | OpenAI `gpt-4o-mini` |
| **Embeddings** | HuggingFace `sentence-transformers/all-MiniLM-L6-v2` |
| **Vector Store** | FAISS (CPU) |
| **RAG Framework** | LangChain |
| **PDF Parsing** | PyPDF |
| **Backend API** | FastAPI |
| **Frontend UI** | Gradio |
| **Server** | Uvicorn |

<br>

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 1. Clone the repository
```bash
git clone https://github.com/your-username/research-paper-analyzer.git
cd research-paper-analyzer
```

### 2. Create and activate a virtual environment
```bash
python -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
```

Open `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-...your-key-here...
```

### 5. Run the application
```bash
python run.py
```

The app starts at **http://127.0.0.1:8000** and opens automatically in your browser.

Alternatively, run just the server:
```bash
python -m app.main
```

<br>

---

## 📁 Project Structure

```
research-paper-analyzer/
├── app/
│   ├── __init__.py        # Package metadata
│   ├── analyzer.py        # Core RAG logic — PDF processing, vector stores, LLM chains
│   ├── ui.py              # Gradio interface — tabs, inputs, outputs
│   └── main.py            # FastAPI app with Gradio mounted at root
├── tests/
│   ├── __init__.py
│   └── test_analyzer.py   # Unit tests
├── screenshots/           # UI screenshots for documentation
├── research_papers/       # Sample PDFs for testing
├── .env.example           # Environment variable template
├── .gitignore
├── requirements.txt
├── run.py                 # Convenience launcher — starts server & opens browser
└── README.md
```

<br>

---

## 💡 How RAG Works Here

**Retrieval-Augmented Generation (RAG)** grounds the LLM's responses in actual document content, preventing hallucination and ensuring every answer is based on what the paper actually says.

1. **Chunking** — The PDF is split into overlapping text chunks (600 tokens, 80-token overlap) to preserve context across chunk boundaries.
2. **Embedding** — Each chunk is converted to a dense vector using a sentence transformer model.
3. **Indexing** — Vectors are stored in a FAISS index enabling fast cosine-similarity search.
4. **Retrieval** — The query is embedded and the top-k most semantically similar chunks are retrieved.
5. **Generation** — Retrieved chunks are injected into a structured prompt and sent to `gpt-4o-mini`, which returns a formatted Markdown response.

<br>

---

## 🧪 Running Tests

```bash
pip install pytest
pytest tests/ -v
```

<br>

---

## 🔮 Future Improvements

- [ ] URL input support (e.g. paste an arXiv link directly)
- [ ] DOCX and TXT input format support
- [ ] Batch processing of multiple papers at once
- [ ] Export analysis as PDF or Word document
- [ ] Chat interface for follow-up questions about a paper
- [ ] Citation network visualization
- [ ] Persistent vector store to avoid re-processing on reload

<br>

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

<br>

---

## 🙏 Acknowledgements

- [LangChain](https://github.com/langchain-ai/langchain) — RAG orchestration framework
- [OpenAI](https://openai.com) — Language model (`gpt-4o-mini`)
- [FAISS](https://github.com/facebookresearch/faiss) — Vector similarity search by Meta
- [Gradio](https://gradio.app) — UI framework for ML applications
- [HuggingFace](https://huggingface.co) — Sentence transformer embeddings
