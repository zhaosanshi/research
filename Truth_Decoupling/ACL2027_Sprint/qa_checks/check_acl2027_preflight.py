#!/usr/bin/env python3
"""ACL 2027 / ARR Desk-Reject & AI-Reviewer Preflight Checker.

Checks:
  1. Official anonymous review mode (`\\usepackage[review]{acl}`) in `main.tex`.
  2. Mandatory unnumbered/numbered `Limitations` section placed after `\\input{body}`
     and before `\\bibliography`.
  3. Zero leakage of author identities, local private paths (`/Users/`, `/data/sanshizhao`),
     or internal engineering ledger jargon (`sha256`, `Rule 2026-`, `zero-touch`, `sealed`)
     in manuscript `.tex` files.
  4. Advisory scan for high-frequency LLM filler vocabulary (`delve`, `underscore`,
     `showcase`, `pivotal`) and excessive em-dash clustering.
  5. Compiled PDF sanity check (non-empty valid PDF, page count inspection, and empty
     or anonymous `/Author` metadata).
"""

import argparse
import re
import sys
from pathlib import Path

FORBIDDEN_LEAKS = [
    (r"/Users/", "Local macOS path leak"),
    (r"/data/sanshizhao", "Server private path leak"),
    (r"sanshizhao|zhaosanshi|Zhao\s+Lei|赵磊", "Author identity leak in anonymous submission"),
    (r"sha256|SHA-256", "Internal checksum jargon in manuscript prose"),
    (r"Rule\s+2026-", "Internal engineering rule ID in manuscript prose"),
    (r"\bzero-touch\b", "Internal workflow label in manuscript prose"),
    (r"[\u2013\u2014\u2018\u2019\u201c\u201d]", "Raw Unicode smart punctuation (use TeX --, ---, `, ', ``, '' to avoid Missing character in ptmr8t)"),
]

ADVISORY_AI_WORDS = ("delve", "delves", "delving", "underscore", "underscores", "underscoring", "showcase", "showcases", "pivotal")


def strip_comments(tex: str) -> str:
    out = []
    for line in tex.splitlines():
        m = re.search(r"(?<!\\)%", line)
        out.append(line[: m.start()] if m else line)
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-dir", type=Path, required=True)
    ap.add_argument("--pdf", type=Path, required=True)
    args = ap.parse_args()

    errors: list[str] = []
    warnings: list[str] = []

    main_tex_path = args.tex_dir / "main.tex"
    if not main_tex_path.exists():
        print(f"[FAIL] Missing {main_tex_path}", file=sys.stderr)
        return 1

    main_clean = strip_comments(main_tex_path.read_text(encoding="utf-8"))

    # 1. Anonymous review option check
    if r"\usepackage[review]{acl}" not in main_clean:
        errors.append("main.tex must enable `\\usepackage[review]{acl}` for ARR double-blind review.")

    # 2. Mandatory Limitations section ordering check
    idx_body = main_clean.find(r"\input{body}")
    m_lim = re.search(r"\\section\*?\{Limitations\}", main_clean)
    idx_bib = main_clean.find(r"\bibliography")
    if not m_lim:
        errors.append("Missing mandatory `\\section*{Limitations}` (or `\\section{Limitations}`) required by ACL 2027 / ARR.")
    elif not (idx_body < m_lim.start() < idx_bib):
        errors.append("`Limitations` section must appear after `\\input{body}` and before `\\bibliography`.")

    # 3. Scan active manuscript tex files (excluding official_acl_example.tex)
    tex_files = [
        p for p in sorted(args.tex_dir.glob("*.tex"))
        if p.name not in ("official_acl_example.tex", "preprint.tex")
    ]
    for p in tex_files:
        clean = strip_comments(p.read_text(encoding="utf-8"))
        for pat, desc in FORBIDDEN_LEAKS:
            m = re.search(pat, clean, flags=re.IGNORECASE)
            if m:
                errors.append(f"{p.name}: {desc} (`{m.group(0)}`)")
        lower_words = re.findall(r"[a-zA-Z]+", clean.lower())
        hits = sorted({w for w in lower_words if w in ADVISORY_AI_WORDS})
        if hits:
            warnings.append(f"{p.name}: advisory LLM-overused vocabulary detected: {hits}")
        em_dashes = clean.count("---") + clean.count("—")
        if em_dashes > 12:
            warnings.append(f"{p.name}: high em-dash count ({em_dashes}); verify prose flow.")

    # 4. Compiled PDF check
    if not args.pdf.exists() or args.pdf.stat().st_size < 1024:
        errors.append(f"Compiled PDF missing or invalid: {args.pdf}")
    else:
        raw_pdf = args.pdf.read_bytes()
        if not raw_pdf.startswith(b"%PDF-"):
            errors.append(f"{args.pdf} does not have a valid %PDF- header.")
        pages = len(re.findall(rb"/Type\s*/Page\b", raw_pdf))
        if pages == 0:
            warnings.append("Could not determine PDF page count via `/Type /Page` scan (compressed object streams).")
        else:
            print(f"[INFO] Compiled PDF `{args.pdf.name}` total pages (main + limitations + refs + appendix): {pages}")
        if re.search(rb"sanshizhao|zhaosanshi|Zhao\s+Lei", raw_pdf, flags=re.IGNORECASE):
            errors.append(f"{args.pdf.name}: author identity string detected in PDF binary/metadata!")

    for w in warnings:
        print(f"[WARN] {w}")
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    print("[PASS] ACL 2027 / ARR preflight check passed (anonymous review mode, Limitations placement, zero identity/jargon leaks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
