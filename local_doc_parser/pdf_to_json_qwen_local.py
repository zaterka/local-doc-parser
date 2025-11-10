"""Parse PDFs to structured JSON using a local Ollama model.

This module renders PDF pages to images and asks a locally hosted Ollama
model to return a small JSON object per page. Outputs are saved under
``./data``.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF
from ollama import Client
from tqdm import tqdm

# Configuration
DATA_DIR = Path("./data")
PAGES_DIR = DATA_DIR / "pages"
OUTPUT_JSON = DATA_DIR / "parsed_output.json"
MODEL_NAME = "qwen3-vl:8b"
OLLAMA_HOST = None


def render_pdf_to_images(pdf_path: Path, out_dir: Path, dpi: int = 150) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(str(pdf_path))
    image_paths = []
    for i in range(doc.page_count):
        page = doc.load_page(i)
        mat = fitz.Matrix(dpi / 72, dpi / 72)
        pix = page.get_pixmap(matrix=mat, alpha=False)
        out_path = out_dir / f"{pdf_path.stem}_page_{i + 1:03d}.png"
        pix.save(str(out_path))
        image_paths.append(out_path)
    doc.close()
    return image_paths


def extract_text_from_pdf(pdf_path: Path) -> str:
    doc = fitz.open(str(pdf_path))
    parts = []
    for p in range(doc.page_count):
        page = doc.load_page(p)
        parts.append(page.get_text("text"))
    doc.close()
    return "\n\n---PAGE_BREAK---\n\n".join(parts)


def call_qwen3vl_with_image(
    client: Optional[Client], image_path: Path, prompt: str, model: str = MODEL_NAME
) -> Dict[str, Any]:
    if client is None:
        client = Client(host=OLLAMA_HOST) if OLLAMA_HOST else Client()

    message = {
        "role": "user",
        "content": prompt,
        "images": [str(image_path)],
    }

    try:
        resp = client.chat(model=model, messages=[message])
    except Exception as e:
        raise RuntimeError(
            "Failed to call Ollama. Ensure `ollama serve` is running and the model is pulled (e.g. `ollama pull qwen3-vl:8b`)."
        ) from e

    out_text = None
    if isinstance(resp, dict) and "message" in resp:
        msg = resp["message"]
        if isinstance(msg, dict) and "content" in msg:
            out_text = msg["content"]
    if out_text is None:
        out_text = str(resp)

    return {"raw_response": resp, "text": out_text}


PARSER_PROMPT = """You are a document parsing assistant. Given the page image provided, extract the following fields and return a valid JSON object only (no commentary, no markdown):

{
  "page_number": <int>,
  "title": <string or null>,
  "date": <string or null>,
  "parties": <array of strings> ,
  "key_points": <array of short strings>,
  "tables": <array of objects or empty array> ,
  "raw_text_snippet": <short text snippet from the page or null>
}

If a field is not present, use null or an empty array as appropriate. For the `raw_text_snippet` field, include 1-3 short sentences extracted from the visible text on the page. Make sure the output is a single, parseable JSON object."""


def parse_pdfs_in_folder(
    data_dir: Path, pages_dir: Path, output_json: Path, model: str = MODEL_NAME
) -> None:
    client = None
    try:
        client = Client(host=OLLAMA_HOST) if OLLAMA_HOST else Client()
    except Exception:
        print(
            "Warning: Could not connect to Ollama client at default host. Calls will likely fail if server is not running."
        )

    results = {}
    pdf_files = list(sorted(data_dir.glob("*.pdf")))
    if not pdf_files:
        print(f"No PDFs found in {data_dir.resolve()}. Put files in ./data and re-run.")
        return

    for pdf_path in pdf_files:
        print(f"Processing {pdf_path.name} ...")
        doc_pages_dir = pages_dir / pdf_path.stem
        images = render_pdf_to_images(pdf_path, doc_pages_dir, dpi=150)
        text_all = extract_text_from_pdf(pdf_path)

        page_outputs = []
        for i, img_path in enumerate(tqdm(images, desc="Pages")):
            prompt = PARSER_PROMPT.replace("<int>", str(i + 1))
            prompt = "Page " + str(i + 1) + " of the document.\n" + PARSER_PROMPT
            try:
                resp = call_qwen3vl_with_image(client, img_path, prompt, model=model)
            except Exception as e:
                print(f"Error calling model for page {i + 1}: {e}")
                resp = {"error": str(e)}

            parsed = None
            text_out = resp.get("text") if isinstance(resp, dict) else None
            if text_out:
                try:
                    start = text_out.find("{")
                    end = text_out.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        json_str = text_out[start : end + 1]
                        parsed = json.loads(json_str)
                except Exception:
                    parsed = {"raw_text": text_out}
            else:
                parsed = {"raw_response": resp}

            page_outputs.append(
                {
                    "page_index": i,
                    "image_path": str(img_path),
                    "model_text": text_out,
                    "parsed": parsed,
                }
            )

        results[str(pdf_path.name)] = {
            "text_extracted": text_all[:4000],
            "pages": page_outputs,
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"Saved parsed outputs to {output_json.resolve()}")


if __name__ == "__main__":
    parse_pdfs_in_folder(DATA_DIR, PAGES_DIR, OUTPUT_JSON)


def show_parsed_results(output_json: Path):
    if not output_json.exists():
        print("No parsed output available.")
        return
    with open(output_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    for pdf_name, info in data.items():
        print("= PDF:", pdf_name)
        for p in info["pages"]:
            print(
                f"- Page {p['page_index'] + 1}: parsed keys = {list(p.get('parsed', {}).keys())}"
            )
