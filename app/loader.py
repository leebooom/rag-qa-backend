"""文档加载与清洗：支持 txt / md / pdf。

面试要点：RAG 的上游质量决定下游效果，加载阶段要做编码兼容、
空白规范化、去除无效字符；不同来源文档在这里被统一成纯文本。
"""
from pathlib import Path
from typing import Dict, List

SUPPORTED_SUFFIX = {".txt", ".md", ".pdf"}


def load_file(path: Path) -> Dict:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIX:
        raise ValueError(f"不支持的文件类型: {suffix}")

    if suffix == ".pdf":
        text = _read_pdf(path)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    return {
        "source": path.name,
        "title": path.stem,
        "text": text,
    }


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("读取 PDF 需要安装 pypdf") from exc

    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "") for page in reader.pages]
    return "\n".join(pages)


def load_directory(dir_path: Path) -> List[Dict]:
    documents: List[Dict] = []
    for path in sorted(dir_path.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIX:
            documents.append(load_file(path))
    return documents
