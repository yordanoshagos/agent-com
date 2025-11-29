import pdfplumber
from pathlib import Path

def extract_text(file: UploadFile):
    ext = Path(file.filename).suffix.lower()
    content = file.file.read()
    if ext == ".txt":
        return content.decode("utf-8")
    elif ext == ".pdf":
        with open("temp.pdf", "wb") as f:
            f.write(content)
        with pdfplumber.open("temp.pdf") as pdf:
            return "\n\n".join(p.extract_text() or "" for p in pdf.pages)
    else:
        raise ValueError("Unsupported file type")
