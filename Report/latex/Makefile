title = main
latex  = pdflatex 
papers = $(title).tex

all: pdf

pdf : $(papers)
	$(latex) $(papers)
	bibtex $(title)
	$(latex) $(papers)
	$(latex) $(papers)

clean:
	rm -rf $(title).bbl $(title).blg $(title).log $(title).pdf $(title).aux

abstract.txt: sections/abstract.tex
	cat $< |grep -v '\\begin' | grep -v '\\end' | \
	    sed -e '/^%/d' | \
	    sed -e 's/\\sys/$(SYS)/g' | \
	    sed -e 's/~/ /g' | \
	    sed -e 's/{//g' | \
	    sed -e 's/}//g' | \
	    sed -e 's/\\%/%/g' | \
	    fmt -w72 > $@
