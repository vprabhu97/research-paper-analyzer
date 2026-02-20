"""
ui.py
-----
Gradio interface definition for the Research Paper Analyzer & Comparator.
"""

import gradio as gr
from app.analyzer import analyze_paper, compare_papers


# ---------------------------------------------------------------------------
# Tab 1 – Single Paper Analysis
# ---------------------------------------------------------------------------

def single_paper_tab():
    with gr.Tab("📄 Analyze Paper"):
        gr.Markdown(
            """
            ## Analyze a Single Research Paper
            Upload a PDF and choose the type of analysis you want.
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(label="Upload PDF", file_types=[".pdf"])
                analysis_type = gr.Radio(
                    choices=["Summary", "Key Insights", "Research Gaps"],
                    value="Summary",
                    label="Analysis Type",
                )
                analyze_btn = gr.Button("🔍 Analyze", variant="primary")
            with gr.Column(scale=2):
                output_md = gr.Markdown(label="Result")
                output_src = gr.Textbox(label="Source", interactive=False)

        analyze_btn.click(
            fn=analyze_paper,
            inputs=[pdf_input, analysis_type],
            outputs=[output_md, output_src],
        )


# ---------------------------------------------------------------------------
# Tab 2 – Compare Two Papers
# ---------------------------------------------------------------------------

def compare_papers_tab():
    with gr.Tab("⚖️ Compare Papers"):
        gr.Markdown(
            """
            ## Compare Two Research Papers Side by Side
            Upload two PDFs and get a detailed comparison including similarities,
            differences, novelty assessment, and recommendations.
            """
        )
        with gr.Row():
            pdf_a = gr.File(label="📄 Paper A", file_types=[".pdf"])
            pdf_b = gr.File(label="📄 Paper B", file_types=[".pdf"])

        compare_btn = gr.Button("⚖️ Compare Papers", variant="primary")

        with gr.Row():
            with gr.Column():
                compare_output = gr.Markdown(label="Comparison Result")
                compare_src = gr.Textbox(label="Source", interactive=False)

        compare_btn.click(
            fn=compare_papers,
            inputs=[pdf_a, pdf_b],
            outputs=[compare_output, compare_src],
        )


# ---------------------------------------------------------------------------
# Main app builder
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title="Research Paper Analyzer & Comparator",
        theme=gr.themes.Soft(),
    ) as demo:
        gr.Markdown(
            """
            # 🔬 Research Paper Analyzer & Comparator
            > Powered by OpenAI · LangChain · FAISS · HuggingFace Embeddings

            Use the tabs below to **analyze a single paper** or **compare two papers** side by side.
            """
        )
        single_paper_tab()
        compare_papers_tab()

        gr.Markdown(
            """
            ---
            *Built with ❤️ using RAG (Retrieval-Augmented Generation)*
            """
        )
    return demo
