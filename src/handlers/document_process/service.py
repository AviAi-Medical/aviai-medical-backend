from .ollama_client import extract_metadata
import io
import os
import tempfile
import asyncio

from fastapi import UploadFile
from pdfminer.high_level import extract_text as extract_pdf_text
from docx import Document as DocxDocument

from scenario.record import render_scenario_data
from handlers.document_process.schema import DocumentExtractResp, DocumentLLMResp


def _extract_text_from_txt(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore")


def _extract_text_from_pdf(file_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        return extract_pdf_text(tmp_path)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def _extract_text_from_docx(file_bytes: bytes) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".docx") as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    try:
        doc = DocxDocument(tmp_path)
        return "\n".join(p.text for p in doc.paragraphs)
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


async def extract_text_from_upload(upload_file: UploadFile) -> str:
    contents = await upload_file.read()
    filename = upload_file.filename.lower()

    if filename.endswith(".txt"):
        return contents.decode("utf-8", errors="ignore")

    if filename.endswith(".pdf"):
        return await asyncio.to_thread(_extract_text_from_pdf, contents)

    if filename.endswith((".docx", ".doc")):
        return await asyncio.to_thread(_extract_text_from_docx, contents)

    raise ValueError("Unsupported file type. Please upload a .txt, .pdf, or .docx file.")


async def process_document(upload_file: UploadFile) -> DocumentExtractResp:
    text = await extract_text_from_upload(upload_file)

    llm_resp: DocumentLLMResp = await extract_metadata(text)

    return DocumentExtractResp(
        scenario=render_scenario_data(llm_resp.scenario_data),
        scenario_data=llm_resp.scenario_data,
        scenario_name=llm_resp.scenario_name,
        scenario_summary=llm_resp.scenario_summary,
        character_name=llm_resp.character_name,
        gender=llm_resp.gender,
    )
