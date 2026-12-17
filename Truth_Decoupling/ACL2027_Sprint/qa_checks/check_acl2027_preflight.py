import argparse
import ast
import io
import re
import sys
import tokenize
from pathlib import Path

TEX_FORBIDDEN = [
    (r"/Users/", "Local macOS path leak"),
    (r"/data/sanshizhao", "Server private path leak"),
    (r"sanshizhao|zhaosanshi|Zhao\s+Lei|\u8d75\u78ca", "Author identity leak"),
    (r"sha256|SHA-256", "Internal checksum jargon"),
    (r"Rule\s+2026-", "Internal rule ID"),
    (r"\bzero-touch\b", "Internal workflow label"),
    (r"tencent|\u817e\u8baf|copilot\.tencent", "Private endpoint vendor leak"),
    (r"[\u8001\u5bfc]\u5e08", "Private personal reference"),
    (r"\bss[_-]das\b|\bold4\b|\br0[0-9]\b|\bcedar\b|\bdecaf\b", "Legacy identifier leak"),
    (r"[\u2013\u2014\u2018\u2019\u201c\u201d]", "Raw Unicode smart punctuation"),
]

REPO_FORBIDDEN = [
    (r"tencent|\u817e\u8baf|copilot\.tencent", "Private endpoint vendor leak"),
    (r"[\u8001\u5bfc]\u5e08", "Private personal reference"),
    (r"/Users/", "Local macOS path leak"),
    (r"/data/sanshizhao", "Server private path leak"),
    (r"\bss[_-]das\b|\bold4\b|\br0[0-9]_[a-z]|\bIteration_0[123]\b", "Legacy identifier leak"),
]

FILENAME_FORBIDDEN = re.compile(r"(^|[_-])(r0[0-9]|round[0-9]|iter[0-9]|old4|ss[_-]das)([_.-]|$)", re.IGNORECASE)

ADVISORY_AI_WORDS = (
    "delve",
    "delves",
    "delving",
    "underscore",
    "underscores",
    "underscoring",
    "showcase",
    "showcases",
    "pivotal",
)


def strip_tex_comments(tex):
    out = []
    for line in tex.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def check_python_zero_comments(py_path):
    errs = []
    raw = py_path.read_text(encoding="utf-8")
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(raw).readline))
    except tokenize.TokenError as exc:
        return [f"{py_path.name}: tokenize error: {exc}"]
    for tok in tokens:
        if tok.type == tokenize.COMMENT:
            errs.append(f"{py_path.name}:{tok.start[0]}: comment token not allowed")
    try:
        tree = ast.parse(raw, filename=str(py_path))
    except SyntaxError as exc:
        return [f"{py_path.name}: syntax error: {exc}"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    errs.append(f"{py_path.name}:{node.body[0].lineno}: docstring not allowed")
    return errs


def check_sprint_dir(sprint_dir, self_path):
    errs = []
    for p in sorted(sprint_dir.rglob("*")):
        if not p.is_file():
            continue
        if "build" in p.parts or "__pycache__" in p.parts:
            continue
        if FILENAME_FORBIDDEN.search(p.name):
            errs.append(f"{p.relative_to(sprint_dir)}: legacy token in filename")
        if p.suffix == ".py":
            errs.extend(check_python_zero_comments(p))
        if p.resolve() == self_path.resolve():
            continue
        if p.name in ("official_acl_example.tex", "acl.sty", "acl_natbib.bst", "references.bib"):
            continue
        if p.suffix in (".py", ".md", ".json", ".tex"):
            text = p.read_text(encoding="utf-8")
            for pat, desc in REPO_FORBIDDEN:
                m = re.search(pat, text, flags=re.IGNORECASE)
                if m:
                    errs.append(f"{p.relative_to(sprint_dir)}: {desc} (`{m.group(0)}`)")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-dir", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, required=True)
    ap.add_argument("--sprint-dir", type=Path)
    args = ap.parse_args()

    errors = []
    warnings = []

    main_tex_path = args.tex_dir / "main.tex"
    if not main_tex_path.exists():
        print(f"[FAIL] Missing {main_tex_path}", file=sys.stderr)
        return 1

    main_clean = strip_tex_comments(main_tex_path.read_text(encoding="utf-8"))
    if r"\usepackage[review]{acl}" not in main_clean:
        errors.append("main.tex must enable \\usepackage[review]{acl}")

    idx_body = main_clean.find(r"\input{body}")
    m_lim = re.search(r"\\section\*?\{Limitations\}", main_clean)
    idx_bib = main_clean.find(r"\bibliography")
    if not m_lim:
        errors.append("Missing mandatory Limitations section")
    elif not (idx_body < m_lim.start() < idx_bib):
        errors.append("Limitations must appear after body and before bibliography")

    tex_files = [
        p
        for p in sorted(args.tex_dir.glob("*.tex"))
        if p.name not in ("official_acl_example.tex", "preprint.tex")
    ]
    for p in tex_files:
        clean = strip_tex_comments(p.read_text(encoding="utf-8"))
        for pat, desc in TEX_FORBIDDEN:
            m = re.search(pat, clean, flags=re.IGNORECASE)
            if m:
                errors.append(f"{p.name}: {desc} (`{m.group(0)}`)")
        lower_words = re.findall(r"[a-zA-Z]+", clean.lower())
        hits = sorted({w for w in lower_words if w in ADVISORY_AI_WORDS})
        if hits:
            warnings.append(f"{p.name}: advisory vocabulary detected: {hits}")
        em_dashes = clean.count("---") + clean.count("\u2014")
        if em_dashes > 12:
            warnings.append(f"{p.name}: high em-dash count ({em_dashes})")

    if not args.pdf.exists() or args.pdf.stat().st_size < 1024:
        errors.append(f"Compiled PDF missing or invalid: {args.pdf}")
    else:
        raw_pdf = args.pdf.read_bytes()
        if not raw_pdf.startswith(b"%PDF-"):
            errors.append(f"{args.pdf} lacks valid PDF header")
        pages = len(re.findall(rb"/Type\s*/Page\b", raw_pdf))
        if pages == 0:
            warnings.append("Could not count PDF pages from raw bytes")
        else:
            print(f"[INFO] {args.pdf.name} total pages: {pages}")
        if re.search(rb"sanshizhao|zhaosanshi|Zhao\s+Lei", raw_pdf, flags=re.IGNORECASE):
            errors.append(f"{args.pdf.name}: author identity string detected in PDF bytes")

    if args.sprint_dir:
        errors.extend(check_sprint_dir(args.sprint_dir, Path(__file__)))

    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[PASS] Preflight check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
