# local-doc-parser

Small package that wraps two helper scripts for converting PDFs to HTML or
JSON using a local Qwen3-VL visual-language model via an Ollama server.

This repo contains two original scripts (packaged copies are under
`local_doc_parser/`) that:

- Render PDF pages to PNG images using PyMuPDF
- Send each page image to a local `qwen3-vl:8b` model via the Ollama Python
  client
- Ask the model to return either a minimal HTML fragment per page or a
  small structured JSON object

Requirements
------------

Install dependencies into your Python environment:

```bash
python -m pip install -r requirements.txt
```

You must also run the Ollama server locally and pull the model:

```bash
# start Ollama server (example)
ollama pull qwen3-vl:8b
ollama serve
```

Install the package (editable mode is convenient while iterating):

```bash
python -m pip install -e .
```

Usage
-----

After installation you'll have two console entry points available:

- `pdf-to-html` — renders pages and asks the model to output a minimal HTML
  fragment per page. Writes `./data/{pdf_stem}.html` and page PNGs under
  `./data/pages/{pdf_stem}/`.
- `pdf-to-json` — parses pages and asks the model to return structured JSON
  per page. Writes `./data/parsed_output.json` and page PNGs.

Both commands accept an optional `--model` flag to specify the Ollama model
to use. The default is `qwen3-vl:8b`.

Examples
--------

Put the PDFs you want to process into the `./data` directory, then run:

```bash
# produce HTML files
pdf-to-html --model qwen3-vl:8b

# produce JSON output
pdf-to-json --model qwen3-vl:8b
```

You can also run the CLI module directly:

```bash
python -m local_doc_parser.cli pdf-to-html
python -m local_doc_parser.cli pdf-to-json
```

Notes & troubleshooting
-----------------------

- The model-generated HTML/JSON is heuristic; review the outputs.
- If the Ollama client cannot connect, ensure `ollama serve` is running and
  the `qwen3-vl:8b` model is pulled.
- If you prefer not to install, you can run the original scripts directly
  from the repository root with `python pdf_to_html_qwen_local.py` or
  `python pdf_to_json_qwen_local.py`.

Developer tools
---------------

Install development dependencies (includes `ruff` for formatting/linting):

```bash
python -m pip install -e .[dev]
```

Run ruff to check or fix files:

```bash
# check files
ruff check .

# fixable issues (format/apply fixes)
ruff check --fix .
```
# Local Document Parser

A local OCR (Optical Character Recognition) system using Ollama and Qwen3-VL for document parsing and analysis.

## Features

- **Local Processing**: No API keys or cloud services required
- **Multiple Output Formats**: HTML and Markdown with bounding box coordinates
- **Vision-Language Model**: Uses Qwen3-VL for accurate document understanding
- **Structured Parsing**: Extracts tables, text, and layout information

## Setup

### 1. Install Dependencies

```bash
# Activate virtual environment
source .venv/bin/activate

# Install Python packages
uv pip install requests pillow beautifulsoup4
```

### 2. Install Ollama

Download and install Ollama from [ollama.ai](https://ollama.ai)

### 3. Pull Qwen3-VL Model

```bash
ollama pull qwen3-vl:8b
```

### 4. Start Ollama Server

```bash
ollama serve
```

## Usage

### Processing PDF Documents

#### Option 1: Using the Local Document Parsing Notebook (Recommended)

1. Open `local_document_parsing.ipynb`
2. Run the cells to process your PDF documents
3. The notebook automatically converts PDFs to images and extracts content
4. Supports both HTML and Markdown output formats

#### Option 2: Using the Original Notebook (Image-only)

1. Open `document_parsing.ipynb`
2. Convert your PDF to images first (see the local notebook for examples)
3. Run the cells to process images
4. The notebook demonstrates both HTML and Markdown parsing

#### Option 3: Using the Command Line Script

```bash
python process_pdf.py
```

This will automatically process the Equifax document in your data folder.

### Using the Test Script

```python
python test_ocr.py
```

Modify `test_image.jpg` in the script to point to your document image.

### Programmatic Usage

```python
from test_ocr import inference_with_ollama

# HTML format
html_result = inference_with_ollama("your_image.jpg", "qwenvl html")

# Markdown format
md_result = inference_with_ollama("your_image.jpg", "qwenvl markdown")
```

## Output Formats

### QwenVL HTML Format
- Structured HTML with bounding box coordinates
- Preserves document layout and positioning
- Includes `data-bbox` attributes for element positioning

### QwenVL Markdown Format
- Standard Markdown with coordinate placeholders
- Tables represented as LaTeX
- Images and tables include position information

## Requirements

- Python 3.8+
- Ollama
- Qwen3-VL model (qwen3-vl:8b)
- PIL (Pillow)
- requests
- beautifulsoup4
- pdf2image (for PDF processing)
- poppler-utils (system dependency for pdf2image)

## Troubleshooting

- **Model not found**: Ensure you've pulled the qwen3-vl:8b model with `ollama pull qwen3-vl:8b`
- **Ollama not running**: Start Ollama with `ollama serve`
- **Port issues**: Ollama runs on localhost:11434 by default