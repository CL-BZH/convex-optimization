# Build the book:              make
# Build a single chapter:      make chapter CH=chapters/01-convex-sets
# Build the solutions volume:  make solutions   (builds the book first)
# Build the Essentials volume: make essentials  (builds the book first)
# Remove auxiliary files:      make clean
MAIN = main
LATEXMK = latexmk -pdf -interaction=nonstopmode -halt-on-error

.PHONY: all chapter solutions essentials clean distclean

all:
	@rm -f includeonly.tex
	$(LATEXMK) $(MAIN).tex

chapter:
	@test -n "$(CH)" || (echo "usage: make chapter CH=chapters/<file>"; exit 1)
	@echo '\includeonly{$(CH)}' > includeonly.tex
	$(LATEXMK) -jobname=chapter $(MAIN).tex
	@rm -f includeonly.tex

solutions: all
	$(LATEXMK) solutions.tex

essentials: all
	$(LATEXMK) essentials.tex

clean:
	latexmk -c $(MAIN).tex
	latexmk -c -jobname=chapter $(MAIN).tex
	latexmk -c solutions.tex
	latexmk -c essentials.tex
	find chapters -name '*.aux' -delete

distclean: clean
	rm -f $(MAIN).pdf chapter.pdf solutions.pdf essentials.pdf
