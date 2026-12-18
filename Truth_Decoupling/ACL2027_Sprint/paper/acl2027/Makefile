# Official *ACL 2027 / ARR Build Makefile (supports tectonic and pdflatex+bibtex)
TECTONIC := $(shell command -v tectonic 2>/dev/null)
PDFLATEX := $(shell command -v pdflatex 2>/dev/null)
TABLES := $(wildcard tables/*.tex)
FIGURES := $(wildcard figures/*.pdf)

.PHONY: assets review preprint check clean

assets:
	python3 -B ../../code/src/render_paper_assets.py \
		--formal-summary ../../results/formal_summary.json \
		--mechanism-supplement ../../results/mechanism_supplement.json \
		--prompt-baselines ../../results/prompt_baselines_summary.json \
		--risk-coverage ../../results/risk_coverage_curves.json \
		--pareto-sweep ../../results/pareto_sweep_summary.json \
		--pair-counts ../../audits/final_consensus_review/pair_counts.json \
		--models-config ../../code/configs/models.json \
		--paper-dir .

review: build/main.pdf

preprint: build/preprint.pdf

build/%.pdf: %.tex main.tex body.tex appendix.tex references.bib acl.sty acl_natbib.bst $(TABLES) $(FIGURES)
	@set -eu; \
	mkdir -p build; \
	if [ -n "$(TECTONIC)" ]; then \
		"$(TECTONIC)" --outdir build "$<"; \
	elif [ -n "$(PDFLATEX)" ]; then \
		cp *.tex *.bib acl.sty acl_natbib.bst build/; \
		if [ -d figures ]; then mkdir -p build/figures && cp -r figures/* build/figures/ 2>/dev/null || true; fi; \
		if [ -d tables ]; then mkdir -p build/tables && cp -r tables/* build/tables/ 2>/dev/null || true; fi; \
		cd build && pdflatex -halt-on-error -interaction=nonstopmode "$*.tex" >/dev/null && \
		bibtex "$*" >/dev/null && \
		pdflatex -halt-on-error -interaction=nonstopmode "$*.tex" >/dev/null && \
		pdflatex -halt-on-error -interaction=nonstopmode "$*.tex" >/dev/null; \
	else \
		echo "Error: neither tectonic nor pdflatex found in PATH." >&2; exit 1; \
	fi

check: review
	python3 -B ../../qa_checks/check_acl2027_preflight.py --tex-dir . --pdf build/main.pdf --sprint-dir ../..

clean:
	rm -rf build *.aux *.bbl *.blg *.log *.out *.synctex.gz
