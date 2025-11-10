"""Command line entry points for the package.

Two subcommands are provided: `pdf-to-html` and `pdf-to-json`. Each has a
--model option to choose the Ollama model (default: qwen3-vl:8b).
"""

import argparse

DEFAULT_MODEL = "qwen3-vl:8b"


def _run_pdf_to_html(model: str) -> None:
    from . import pdf_to_html_qwen_local as html_mod

    html_mod.main(model=model)


def _run_pdf_to_json(model: str) -> None:
    from . import pdf_to_json_qwen_local as json_mod

    json_mod.parse_pdfs_in_folder(
        json_mod.DATA_DIR, json_mod.PAGES_DIR, json_mod.OUTPUT_JSON, model=model
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="local_doc_parser")
    sub = parser.add_subparsers(dest="cmd")

    p_html = sub.add_parser("pdf-to-html", help="Render PDFs to HTML using a model")
    p_html.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model to use")

    p_json = sub.add_parser(
        "pdf-to-json", help="Parse PDFs to structured JSON using a model"
    )
    p_json.add_argument("--model", default=DEFAULT_MODEL, help="Ollama model to use")

    args = parser.parse_args(argv)
    if args.cmd == "pdf-to-html":
        _run_pdf_to_html(args.model)
        return 0
    if args.cmd == "pdf-to-json":
        _run_pdf_to_json(args.model)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
