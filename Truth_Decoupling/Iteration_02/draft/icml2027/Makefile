# Set STYLE_DIR to the unpacked official ICML 2027 template directory.
STYLE_DIR ?= icml2027
TEX = pdflatex -halt-on-error -interaction=nonstopmode -no-shell-escape
.PHONY: public anonymous plots

public: paper.pdf
anonymous: build/main.pdf
plots:
	python3 -B figures.py

paper.pdf: build/public.pdf
	cp "$<" "$@"

build/%.pdf: %.tex body.tex main.tex appendix.tex related.bib ../references.bib figures/fig1.pdf figures/fig2.pdf figures/fig3.pdf
	@set -eu; \
	test -f "$(STYLE_DIR)/icml2027.sty" && test -f "$(STYLE_DIR)/icml2027.bst" || { echo "Set STYLE_DIR to the ICML 2027 LaTeX directory" >&2; exit 1; }; \
	mkdir -p build/figures; \
	cp *.tex related.bib build/; cp figures/*.pdf build/figures/; \
	cp "$(STYLE_DIR)"/*.sty "$(STYLE_DIR)"/icml2027.bst build/; \
	sed 's|\.\./references,related|references,related|' main.tex >build/main.tex; \
	cp ../references.bib build/; cd build; \
	$(TEX) "$*.tex" >"$*.stdout"; bibtex "$*"; \
	$(TEX) "$*.tex" >"$*.stdout"; $(TEX) "$*.tex" >"$*.stdout"; \
	if grep -E 'Overfull|undefined references|undefined citations|Missing character' "$*.log"; then exit 1; fi

.PHONY: translation check
translation: paper.pdf
	mkdir -p build/zh/figures
	cp zh/figures/*.pdf build/zh/figures/
	cp zh/main_zh.tex build/zh/
	python3 -B zh/align.py build/zh/layout_zh.tex
	@set -eu; cd build/zh; for k in 1 2 3; do xelatex -halt-on-error -interaction=nonstopmode -no-shell-escape main_zh.tex >zhlog; done
	cp build/zh/main_zh.pdf paper_zh.pdf
	python3 -B zh/combine.py
check: anonymous translation
	python3 -B verify.py
