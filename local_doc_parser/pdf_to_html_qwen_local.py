"""Convert PDF pages to a single HTML document using a local Ollama model.

This module renders PDF pages to images and asks a locally hosted Ollama
model to produce a small HTML fragment for each page. The collected fragments
are assembled into a self-contained HTML file saved under ``./data``.
"""

import base64
import sys
from pathlib import Path
from typing import List, Optional

import fitz  # PyMuPDF
from ollama import Client
from tqdm import tqdm

# ------------------ Configuration ------------------
DATA_DIR = Path("./data")
PAGES_DIR = DATA_DIR / "pages"
MODEL_NAME = "qwen3-vl:8b"
OLLAMA_HOST = None  # e.g., "http://localhost:11434" if non-default
DPI = 150
EMBED_PAGE_IMAGE = True  # include original page image below model HTML for reference

# A concise system/task prompt to steer the model toward valid, minimal HTML
HTML_PROMPT = (
    "You are an expert at converting document page screenshots into clean, minimal, semantic HTML. "
    "Given the page image, output ONLY a valid HTML fragment (no markdown, no prose, no backticks). "
    "Use basic tags: <section>, <h1>-<h4>, <p>, <ul>/<ol>/<li>, <table>/<thead>/<tbody>/<tr>/<th>/<td>, <strong>, <em>, <code>, <hr>. "
    "Keep inline CSS to a minimum. Do not include <html>, <head>, or <body>. "
    "Preserve reading order and headings. For tables, create a simple <table> where it reasonably looks tabular. "
    "If the page is mostly an image or form, summarize with headings and paragraphs. "
    "Return just the HTML fragment."
)


def render_pdf_to_images(pdf_path: Path, out_dir: Path, dpi: int = DPI) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    images: List[Path] = []
    try:
        for i in range(doc.page_count):
            page = doc.load_page(i)
            mat = fitz.Matrix(dpi / 72, dpi / 72)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            out_path = out_dir / f"{pdf_path.stem}_page_{i + 1:03d}.png"
            pix.save(str(out_path))
            images.append(out_path)
    finally:
        doc.close()
    return images


def b64_of_file(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def call_qwen_html_for_image(
    client: Optional[Client], image_path: Path, model: str = MODEL_NAME
) -> str:
    if client is None:
        client = Client(host=OLLAMA_HOST) if OLLAMA_HOST else Client()
    message = {
        "role": "user",
        "content": HTML_PROMPT,
        "images": [str(image_path)],
    }
    try:
        resp = client.chat(model=model, messages=[message])
    except Exception as e:
        raise RuntimeError(
            "Failed to call Ollama. Ensure `ollama serve` is running and the model is pulled (e.g. `ollama pull qwen3-vl:8b`)."
        ) from e

    # Extract assistant content
    text = None
    if (
        isinstance(resp, dict)
        and "message" in resp
        and isinstance(resp["message"], dict)
    ):
        text = resp["message"].get("content")
    if not text:
        text = str(resp)

    # Try to cut to an HTML-ish fragment (avoid stray explanations)
    start = text.find("<")
    end = text.rfind(">")
    if start != -1 and end != -1 and end > start:
        frag = text[start : end + 1]
    else:
        # Fallback: wrap whatever we got in <pre>
        frag = f"<pre>{_escape_html(text)}</pre>"
    return frag


def _escape_html(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def build_full_html(
    doc_title: str, page_frags: List[str], page_images: List[Optional[Path]]
) -> str:
    css = """
    body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Ubuntu, Cantarell, 'Helvetica Neue', Arial, 'Noto Sans', 'Liberation Sans', sans-serif; margin: 1.5rem; }
    .doc-title { font-size: 1.75rem; margin-bottom: 1rem; }
    .page { margin: 2rem 0; padding: 1rem; border: 1px solid #ddd; border-radius: 10px; }
    .page h1, .page h2, .page h3 { margin-top: 0; }
    .page .orig { margin-top: 1rem; border-top: 1px dashed #ccc; padding-top: 1rem; }
    .page .orig img { max-width: 100%; height: auto; display: block; }
    table { border-collapse: collapse; width: 100%; }
    th, td { border: 1px solid #ccc; padding: 6px 8px; vertical-align: top; }
    """
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        f'  <meta charset="utf-8">',
        f'  <meta name="viewport" content="width=device-width, initial-scale=1">',
        f"  <title>{_escape_html(doc_title)}</title>",
        f"  <style>{css}</style>",
        "</head>",
        "<body>",
        f'  <div class="doc-title">{_escape_html(doc_title)}</div>',
    ]

    for i, frag in enumerate(page_frags, start=1):
        parts.append(f'  <div class="page" id="page-{i}">')
        parts.append(f"    <h3>Page {i}</h3>")
        parts.append('    <section class="model-html">')
        parts.append(f"{frag}")
        parts.append("    </section>")
        if EMBED_PAGE_IMAGE and page_images[i - 1] is not None:
            img_b64 = b64_of_file(page_images[i - 1])
            parts.append('    <div class="orig">')
            parts.append("      <h4>Original page image</h4>")
            parts.append(
                f'      <img alt="page {i}" src="data:image/png;base64,{img_b64}"/>'
            )
            parts.append("    </div>")
        parts.append("  </div>")

    parts.append("</body>")
    parts.append("</html>")
    return "\n".join(parts)


def process_pdf(pdf_path: Path, model: str = MODEL_NAME) -> Path:
    out_dir = PAGES_DIR / pdf_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Rendering pages for {pdf_path.name} ...")
    images = render_pdf_to_images(pdf_path, out_dir, dpi=DPI)

    try:
        client = Client(host=OLLAMA_HOST) if OLLAMA_HOST else Client()
    except Exception:
        print(
            "Warning: could not initialize Ollama client; proceeding but calls will fail if server is not running."
        )
        client = None

    page_frags: List[str] = []
    for i, img in enumerate(tqdm(images, desc="Model HTML per page"), start=1):
        try:
            frag = call_qwen_html_for_image(client, img, model=model)
        except Exception as e:
            sys.stderr.write(f"\n[Error] Page {i}: {e}\n")
            frag = f"<pre>Model error on page {i}: {_escape_html(str(e))}</pre>"
        page_frags.append(frag)

    full_html = build_full_html(pdf_path.name, page_frags, images)
    out_html = DATA_DIR / f"{pdf_path.stem}.html"
    out_html.write_text(full_html, encoding="utf-8")
    print(f"Wrote HTML: {out_html.resolve()}")
    return out_html


def main(model: str = MODEL_NAME) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(DATA_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {DATA_DIR.resolve()} — add files and re-run.")
        return
    for pdf_path in pdfs:
        process_pdf(pdf_path, model=model)


if __name__ == "__main__":
    main()
