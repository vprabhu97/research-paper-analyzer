"""
analyzer.py
-----------
Core RAG logic for analyzing and comparing research papers.
"""

import os
import tempfile
from typing import Tuple

from langchain_community.document_loaders import PyPDFLoader
# from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
# from langchain.prompts import PromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.schema.runnable import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Model initialisation
# ---------------------------------------------------------------------------

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

llm = ChatOpenAI(
    model="gpt-4o-mini",
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0.3,
)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert academic reviewer. Using only the document content below,
provide a structured summary of the research paper.

Document content:
{context}

Respond in this format:

## 📄 Paper Overview
[2–3 sentence high-level summary of what the paper is about and its contribution]

## 🎯 Objectives
[Bullet list of the main research objectives or questions]

## 🔬 Methodology
[Brief description of the methods, datasets, and experimental setup used]

## 📊 Key Results
[The most important findings and their significance]

## ✅ Conclusions
[What the authors conclude and recommend]

Query: {question}
""",
)

INSIGHTS_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert academic reviewer. Extract the most important insights
from the document below that a researcher or practitioner would find valuable.

Document content:
{context}

Respond in this format:

## 💡 Key Insights

For each insight use this structure:
### [Insight Title]
**What:** [1–2 sentences describing the insight]
**Why it matters:** [1 sentence on significance or real-world impact]

List 5–7 insights total.

## 🔑 Takeaway
[One paragraph connecting all insights and their collective importance]

Query: {question}
""",
)

GAPS_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a critical academic reviewer. Identify the research gaps, limitations,
and open problems in the document below.

Document content:
{context}

Respond in this format:

## 🔍 Research Gaps & Limitations

For each gap use this structure:
### [Gap Title]
**Gap:** [2 sentences explaining what is missing or limited]
**Future direction:** [1 sentence suggesting how future work could address this]

Identify 4–6 gaps total.

## 🚀 Opportunities for Future Research
[One paragraph summarising the overall landscape of open problems]

Query: {question}
""",
)

COMPARISON_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an expert academic reviewer comparing two research papers.
The content below contains excerpts from both papers, labelled [Paper A] and [Paper B].

Document content:
{context}

Provide a thorough comparison in this format:

## 📌 Quick Reference
| Aspect | Paper A | Paper B |
|--------|---------|---------|
| Main Topic | ... | ... |
| Methodology | ... | ... |
| Dataset / Domain | ... | ... |
| Key Contribution | ... | ... |

## 🔗 Common Ground
[2–3 sentences on shared themes, goals, or methods between the papers]

## ⚔️ Key Differences
[4–5 bullet points highlighting the most important differences in approach, scope, or findings]

## 🏆 Novelty Assessment
[Which paper makes the more novel contribution and why — be specific]

## 🤝 How They Complement Each Other
[How a researcher could use both papers together — what each adds to the other]

## 💡 Overall Recommendation
[Which paper to read first and why, depending on the reader's goal]

Query: {question}
""",
)

# ---------------------------------------------------------------------------
# PDF processing
# ---------------------------------------------------------------------------

def load_pdf_to_vectorstore(pdf_path: str, label: str = "") -> FAISS:
    """Load a PDF, optionally prefix chunks with a label, and return a FAISS store."""
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    if label:
        for doc in documents:
            doc.page_content = f"[{label}]\n{doc.page_content}"

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    chunks = splitter.split_documents(documents)
    return FAISS.from_documents(chunks, embeddings)


def save_upload_to_temp(pdf_file) -> str:
    """Save a Gradio-uploaded file to a temp path and return the path."""
    if isinstance(pdf_file, str) and os.path.exists(pdf_file):
        return pdf_file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        if hasattr(pdf_file, "read"):
            content = pdf_file.read()
            tmp.write(content if isinstance(content, bytes) else content.encode())
        elif isinstance(pdf_file, bytes):
            tmp.write(pdf_file)
        else:
            with open(str(pdf_file), "rb") as f:
                tmp.write(f.read())
        return tmp.name


# ---------------------------------------------------------------------------
# RAG query helper
# ---------------------------------------------------------------------------

def run_rag(vectorstore: FAISS, prompt_template: PromptTemplate, query: str, k: int = 5) -> str:
    """Run a RAG chain against the given vectorstore and return the LLM response."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    chain = {"context": retriever, "question": RunnablePassthrough()} | create_stuff_documents_chain(llm, prompt_template)
    return chain.invoke(query)


# ---------------------------------------------------------------------------
# Public API — single paper
# ---------------------------------------------------------------------------

def analyze_paper(pdf_file, analysis_type: str) -> Tuple[str, str]:
    """
    Analyze a single paper.

    Parameters
    ----------
    pdf_file : Gradio file object or path string
    analysis_type : one of 'Summary', 'Key Insights', 'Research Gaps'

    Returns
    -------
    (markdown_response, sources_note)
    """
    pdf_path = save_upload_to_temp(pdf_file)
    try:
        vs = load_pdf_to_vectorstore(pdf_path)
        prompt_map = {
            "Summary": (SUMMARY_PROMPT, "Provide a structured summary of this research paper."),
            "Key Insights": (INSIGHTS_PROMPT, "What are the key insights of this research paper?"),
            "Research Gaps": (GAPS_PROMPT, "What are the research gaps and limitations of this paper?"),
        }
        prompt, query = prompt_map[analysis_type]
        response = run_rag(vs, prompt, query)
        return response, "✅ Analysis based on the uploaded paper."
    finally:
        if pdf_path != getattr(pdf_file, "name", pdf_file):
            try:
                os.remove(pdf_path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Public API — compare two papers
# ---------------------------------------------------------------------------

def compare_papers(pdf_file_a, pdf_file_b) -> Tuple[str, str]:
    """
    Compare two research papers side by side.

    Parameters
    ----------
    pdf_file_a, pdf_file_b : Gradio file objects or path strings

    Returns
    -------
    (markdown_response, sources_note)
    """
    path_a = save_upload_to_temp(pdf_file_a)
    path_b = save_upload_to_temp(pdf_file_b)
    try:
        vs_a = load_pdf_to_vectorstore(path_a, label="Paper A")
        vs_b = load_pdf_to_vectorstore(path_b, label="Paper B")

        # Merge both stores so the retriever sees content from both papers
        vs_a.merge_from(vs_b)
        combined_vs = vs_a

        response = run_rag(
            combined_vs,
            COMPARISON_PROMPT,
            "Compare and contrast these two research papers in detail.",
            k=8,
        )
        return response, "✅ Comparison based on both uploaded papers."
    finally:
        for path, original in [(path_a, pdf_file_a), (path_b, pdf_file_b)]:
            if path != getattr(original, "name", original):
                try:
                    os.remove(path)
                except OSError:
                    pass
