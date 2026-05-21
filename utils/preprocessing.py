import os
import re

import pdfplumber
from docx import Document


def extract_text_from_file(file_path: str) -> str:
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".pdf":
        return extract_pdf_text(file_path)
    if extension == ".docx":
        return extract_docx_text(file_path)
    if extension == ".txt":
        return extract_txt_text(file_path)
    return ""


def extract_pdf_text(file_path: str) -> str:
    pages = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
    except Exception:
        return ""
    return "\n".join(pages)


def extract_docx_text(file_path: str) -> str:
    text_lines = []
    try:
        document = Document(file_path)
        for paragraph in document.paragraphs:
            if paragraph.text:
                text_lines.append(paragraph.text)
    except Exception:
        return ""
    return "\n".join(text_lines)


def extract_txt_text(file_path: str) -> str:
    try:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def clean_text(text: str) -> str:
    if not text:
        return ""
    cleaned = text.replace("\r", " ").replace("\t", " ")
    cleaned = re.sub(r"\n{2,}", "\n", cleaned)
    cleaned = re.sub(r"[ ]{2,}", " ", cleaned)
    return cleaned.strip()
