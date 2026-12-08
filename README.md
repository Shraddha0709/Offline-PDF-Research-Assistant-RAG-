# Sumago AI - Offline Document Assistant

Offline ChatGPT-style assistant for your documents (Streamlit + Ollama + ChromaDB).

## Features
- Ask questions about PDF, Word, PowerPoint, Excel, CSV, HTML, text, code and image files
- Streaming answers, follow-up memory, Stop / Regenerate / Copy buttons
- Sources under every answer - click one to open the exact page
- Summarize, Quiz and Flashcards for any file (one click)
- Custom instructions (e.g. "Answer in Marathi")
- Sumi recognises a file name in your question and answers only from that file
- Rename / delete chats and files, export a chat as .md, duplicate-file block
- One shared ChromaDB collection: every file is embedded only once

## Run
```bash
pip install -U -r requirements.txt
ollama pull llama3
ollama pull nomic-embed-text
python -m streamlit run app.py
```
Optional OCR (scanned PDFs / images): install Tesseract OCR for Windows, then `pip install pytesseract pymupdf`.
