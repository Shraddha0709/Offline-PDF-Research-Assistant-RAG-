"""Read every supported file type into a list of "pages".

A page is a dict:
    {"page": 3, "unit": "page"|"slide"|"sheet"|"part"|"rows", "title": "...", "text": "..."}

Files without real pages (Word, text, ...) are cut into "parts" so that a
citation can still point to a place in the file.
Problems raise ExtractionError with a clear message (nothing is silently indexed).
"""
import csv
import io
import os
import re
import tempfile
from html.parser import HTMLParser

SUPPORTED_TYPES = [
    "pdf", "doc", "docx", "txt", "md", "rtf", "ppt", "pptx", "xls", "xlsx", "csv", "tsv",
    "html", "htm", "json", "xml", "log", "yaml", "yml", "py", "js", "java", "c", "cpp", "sql",
    "png", "jpg", "jpeg",
]
TEXT_TYPES = {".txt", ".md", ".log", ".json", ".xml", ".yaml", ".yml",
              ".py", ".js", ".java", ".c", ".cpp", ".sql"}
IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
PART_SIZE = 3000          # characters per "part" for files without pages
ROWS_PER_PAGE = 30        # table rows per page for csv / xls


class ExtractionError(Exception):
    pass


# =====================================================
# OPTIONAL OCR (scanned PDFs and images)
# =====================================================

_OCR_STATE = {}


def ocr_available():
    if "ok" in _OCR_STATE:
        return _OCR_STATE["ok"]
    try:
        import pytesseract
        for path in (r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                     r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
            if os.path.exists(path):
                pytesseract.pytesseract.tesseract_cmd = path
                break
        pytesseract.get_tesseract_version()
        _OCR_STATE["ok"] = True
    except Exception:
        _OCR_STATE["ok"] = False
    return _OCR_STATE["ok"]


OCR_HELP = ("OCR is not set up. Install 'Tesseract OCR' (Windows installer from "
            "github.com/UB-Mannheim/tesseract/wiki) and run: pip install pytesseract pymupdf pillow")


def _ocr_image(pil_image):
    import pytesseract
    return pytesseract.image_to_string(pil_image) or ""


def _ocr_pdf_page(data, page_index):
    """OCR one PDF page (needs PyMuPDF + Tesseract)."""
    try:
        import fitz
        from PIL import Image
        doc = fitz.open(stream=data, filetype="pdf")
        pix = doc[page_index].get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        doc.close()
        return _ocr_image(img)
    except Exception:
        return ""


# =====================================================
# SMALL HELPERS
# =====================================================

def read_text(data):
    """Decode bytes -> str, trying the common encodings."""
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return data.decode("utf-16", errors="ignore")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="ignore")


def to_parts(text, size=PART_SIZE):
    """Cut long text into parts at paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    paragraphs = re.split(r"\n\s*\n|\n", text)
    parts, current = [], ""
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if current and len(current) + len(para) + 1 > size:
            parts.append(current)
            current = ""
        # a single huge paragraph: hard-split it
        while len(para) > size:
            parts.append(para[:size])
            para = para[size:]
        current = (current + "\n" + para).strip() if current else para
    if current:
        parts.append(current)
    return [{"page": i, "unit": "part", "title": f"Part {i}", "text": p}
            for i, p in enumerate(parts, start=1)]


def _rows_to_pages(rows, unit="rows", sheet_title=None):
    """rows: list of lists. First non-empty row = header. Each row becomes
    'Header: value | Header: value' so column names are kept."""
    rows = [[("" if c is None else str(c)).strip() for c in r] for r in rows]
    rows = [r for r in rows if any(r)]
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    lines = []
    for r in body:
        cells = []
        for i, value in enumerate(r):
            if value == "":
                continue
            name = header[i] if i < len(header) and header[i] else f"Column {i + 1}"
            cells.append(f"{name}: {value}")
        if cells:
            lines.append(" | ".join(cells))
    if not lines:                     # only one row
        lines = [" | ".join(header)]
    pages = []
    for start in range(0, len(lines), ROWS_PER_PAGE):
        block = lines[start:start + ROWS_PER_PAGE]
        title = f"rows {start + 1}-{start + len(block)}"
        if sheet_title:
            title = f"{sheet_title}, {title}"
        pages.append({"page": len(pages) + 1, "unit": unit, "title": title,
                      "text": "Columns: " + ", ".join(h for h in header if h) + "\n" + "\n".join(block)})
    return pages


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "head"}

    def __init__(self):
        super().__init__()
        self.out, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.out.append(data)


# =====================================================
# PER-FORMAT READERS (each takes a file path)
# =====================================================

def _read_pdf(path, data):
    from pypdf import PdfReader
    reader = PdfReader(path)
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ExtractionError("This PDF is password protected.")
    pages, scanned = [], 0
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if len(text.strip()) < 20 and ocr_available():
            text = _ocr_pdf_page(data, number - 1) or text
        if text.strip():
            pages.append({"page": number, "unit": "page", "title": f"Page {number}", "text": text})
        else:
            scanned += 1
    if not pages:
        msg = "No readable text found in this PDF (it looks like scanned images)."
        if not ocr_available():
            msg += " " + OCR_HELP
        raise ExtractionError(msg)
    return pages


def _read_docx(path):
    from docx import Document
    document = Document(path)
    lines = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                lines.append(" | ".join(cells))
    return to_parts("\n".join(lines))


def _read_pptx(path):
    from pptx import Presentation

    def shape_texts(shapes):
        for shape in shapes:
            if shape.shape_type == 6 and hasattr(shape, "shapes"):     # group
                yield from shape_texts(shape.shapes)
                continue
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                yield shape.text_frame.text
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        yield " | ".join(cells)

    pages = []
    for number, slide in enumerate(Presentation(path).slides, start=1):
        texts = list(shape_texts(slide.shapes))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                texts.append("Speaker notes: " + notes)
        if texts:
            pages.append({"page": number, "unit": "slide", "title": f"Slide {number}",
                          "text": "\n".join(texts)})
    return pages


def _read_xlsx(path):
    from openpyxl import load_workbook
    workbook = load_workbook(path, data_only=True, read_only=True)
    pages = []
    for sheet in workbook.worksheets:
        rows = [list(r) for r in sheet.iter_rows(values_only=True)]
        sub = _rows_to_pages(rows, unit="sheet", sheet_title=sheet.title)
        if sub:
            text = "\n".join(p["text"] for p in sub)
            pages.append({"page": len(pages) + 1, "unit": "sheet",
                          "title": f"Sheet: {sheet.title}", "text": text})
    workbook.close()
    return pages


def _read_xls(path):
    try:
        import xlrd
    except ImportError:
        raise ExtractionError("Reading .xls needs the 'xlrd' package: pip install xlrd")
    workbook = xlrd.open_workbook(path)
    pages = []
    for sheet in workbook.sheets():
        rows = [[c.value for c in r] for r in sheet.get_rows()]
        sub = _rows_to_pages(rows, unit="sheet", sheet_title=sheet.name)
        if sub:
            pages.append({"page": len(pages) + 1, "unit": "sheet", "title": f"Sheet: {sheet.name}",
                          "text": "\n".join(p["text"] for p in sub)})
    return pages


def _read_csv(data, delimiter=","):
    text = read_text(data)
    try:
        delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except Exception:
        pass
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    return _rows_to_pages(rows)


def _com_office(path, kind):
    """Old .doc / .ppt through Microsoft Office (Windows only)."""
    try:
        import pythoncom
        import win32com.client
    except ImportError:
        raise ExtractionError(f"Reading .{kind} needs Windows + Microsoft Office + 'pywin32'. "
                              "Please save the file as .docx/.pptx and upload again.")
    pythoncom.CoInitialize()
    app = None
    try:
        if kind == "doc":
            app = win32com.client.Dispatch("Word.Application")
            app.Visible = False
            doc = app.Documents.Open(os.path.abspath(path))
            text = doc.Content.Text
            doc.Close(False)
            return to_parts(text)
        app = win32com.client.Dispatch("PowerPoint.Application")
        pres = app.Presentations.Open(os.path.abspath(path), WithWindow=False)
        pages = []
        for number, slide in enumerate(pres.Slides, start=1):
            texts = [s.TextFrame.TextRange.Text for s in slide.Shapes
                     if s.HasTextFrame and s.TextFrame.TextRange.Text.strip()]
            if texts:
                pages.append({"page": number, "unit": "slide", "title": f"Slide {number}",
                              "text": "\n".join(texts)})
        pres.Close()
        return pages
    except ExtractionError:
        raise
    except Exception as e:
        raise ExtractionError(f"Could not read the .{kind} file: {e}")
    finally:
        try:
            if app is not None:
                app.Quit()
        except Exception:
            pass


# =====================================================
# MAIN ENTRY
# =====================================================

def extract_pages(name, data):
    """Return the list of pages for an uploaded file. Raises ExtractionError."""
    ext = os.path.splitext(name)[1].lower()
    fd, path = tempfile.mkstemp(suffix=ext)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)

        if ext == ".pdf":
            pages = _read_pdf(path, data)
        elif ext == ".docx":
            pages = _read_docx(path)
        elif ext == ".pptx":
            pages = _read_pptx(path)
        elif ext == ".xlsx":
            pages = _read_xlsx(path)
        elif ext == ".xls":
            pages = _read_xls(path)
        elif ext == ".csv":
            pages = _read_csv(data)
        elif ext == ".tsv":
            pages = _read_csv(data, "\t")
        elif ext == ".doc":
            pages = _com_office(path, "doc")
        elif ext == ".ppt":
            pages = _com_office(path, "ppt")
        elif ext == ".rtf":
            try:
                from striprtf.striprtf import rtf_to_text
            except ImportError:
                raise ExtractionError("Reading .rtf needs 'striprtf': pip install striprtf")
            pages = to_parts(rtf_to_text(read_text(data)))
        elif ext in (".html", ".htm"):
            parser = _HTMLText()
            parser.feed(read_text(data))
            pages = to_parts("".join(parser.out))
        elif ext in TEXT_TYPES:
            pages = to_parts(read_text(data))
        elif ext in IMAGE_TYPES:
            if not ocr_available():
                raise ExtractionError("Images need OCR. " + OCR_HELP)
            from PIL import Image
            text = _ocr_image(Image.open(path))
            pages = [{"page": 1, "unit": "page", "title": "Image", "text": text}] if text.strip() else []
        else:
            raise ExtractionError(f"File type '{ext or name}' is not supported.")

        if not pages:
            raise ExtractionError("No readable text was found in this file.")
        return pages
    except ExtractionError:
        raise
    except Exception as e:
        raise ExtractionError(f"Could not read this file: {e}")
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


# =====================================================
# PDF PAGE PREVIEW (for the document viewer)
# =====================================================

def pdf_page_count(data):
    try:
        from pypdf import PdfReader
        return len(PdfReader(io.BytesIO(data)).pages)
    except Exception:
        return 0


def render_pdf_page(data, page_number, zoom=1.5):
    """PNG bytes of one PDF page, or None if PyMuPDF is not installed."""
    try:
        import fitz
        doc = fitz.open(stream=data, filetype="pdf")
        pix = doc[page_number - 1].get_pixmap(matrix=fitz.Matrix(zoom, zoom))
        png = pix.tobytes("png")
        doc.close()
        return png
    except Exception:
        return None
