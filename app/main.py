"""
main.py
-------
FastAPI application with Gradio mounted at root.
Run with:  python -m app.main
"""

import uvicorn
from fastapi import FastAPI
import gradio as gr
from app.ui import build_ui

app = FastAPI(
    title="Research Paper Analyzer & Comparator API",
    description="Analyze and compare research papers using RAG and OpenAI.",
    version="1.0.0",
)

# Mount Gradio UI at root
demo = build_ui()
app = gr.mount_gradio_app(app, demo, path="/")


def run_server(host: str = "127.0.0.1", port: int = 8000):
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
