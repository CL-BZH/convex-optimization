# Style guide

Conventions shared by the book and its solutions volume. All environments
and macros are defined in `tex/style.tex`; the visual language is the one
of the companion books of the series. Documents use only the
environments listed here.

## Structure of a chapter of the book

```latex
\chapter{Title}
\label{ch:slug}
\chaptersubtitle{One-line subtitle}

\begin{chapterintro}
  One or two paragraphs of motivation, then "You will learn" + itemize.
  \prerequisites{...}
\end{chapterintro}

\section{...}   % motivation, definitions, results with proofs, examples

\begin{mlthread}[Title] where the mathematics shows up in ML \end{mlthread}
\begin{sources} matching sections of the textbooks \end{sources}
\begin{chaptersummary} itemize of the key results \end{chaptersummary}

\section*{Exercises}
\begin{exercise}[Title] \label{prefix:exr:name} ... \hint{...} \end{exercise}
```

Labels are prefixed with the chapter prefix: `prefix:sec:...`,
`prefix:def:...`, `prefix:thm:...`, `prefix:prop:...`, `prefix:ex:...`,
`prefix:fig:...`, `prefix:exr:...`. The prefixes are `sets`, `separation`, `functions`, `subgradients`, `conjugates`, `linear`, `lagrangian`, `conic`, `descent`, `mirror`, `proximal`, `interior`, `splitting`, `stochastic`, `models`, `transport`, `background`;
the chapter labels are `ch:prefix`. Cross references in the book use
`\cref`.

Each exercise has a solution in `book/solutions/NN-slug.tex`, introduced
by `\solution{prefix:exr:name}`. The solutions volume reads the numbers
from `book/main.aux` (package `xr-hyper`, prefix `book-`): references to
the book are written `Theorem~\ref*{book-prefix:thm:name}`, not with
`\cref`.

## The textbooks

| Short name | Book |
|---|---|
| Boyd–Vandenberghe | S. Boyd, L. Vandenberghe, *Convex Optimization*, Cambridge, 2004 |
| Beck | A. Beck, *First-Order Methods in Optimization*, SIAM, 2017 |
| Nesterov | Y. Nesterov, *Lectures on Convex Optimization*, 2nd edition, Springer, 2018 |
| Bubeck | S. Bubeck, *Convex Optimization: Algorithms and Complexity*, Found. Trends Mach. Learn. 8, 2015 |
| Gallier–Quaintance | J. Gallier, J. Quaintance, *Linear Algebra and Optimization with Applications to Machine Learning*, volume II, World Scientific |
| Peyré–Cuturi | G. Peyré, M. Cuturi, *Computational Optimal Transport*, Found. Trends Mach. Learn. 11, 2019 |
| Krantz | S. G. Krantz, *Convex Analysis*, first edition, CRC Press, 2015 |
| Moklyachuk | M. Moklyachuk, *Convex Optimization: Introductory Course*, Wiley |
| Shalev-Shwartz–Ben-David | S. Shalev-Shwartz, S. Ben-David, *Understanding Machine Learning*, Cambridge |
| Mohri et al. | M. Mohri, A. Rostamizadeh, A. Talwalkar, *Foundations of Machine Learning*, 2nd edition, MIT Press |

Further sources, used for single topics, are listed in
`references/README.md`.

## Cross-references to the other books of the series

Results of the other books are cited by number and not proved again:
`\acml{Theorem~11.15}`, `\linalg`, `\realan`, `\topo`, `\measure`,
`\funcan`, `\diffgeo`, `\proba`. An unnumbered item of another book is
cited by its title and chapter, never by a page. Every result used in
the book or in the solutions volume, even if only there, is listed in
Appendix A with its statement.

## Environments

| Environment | Use |
|---|---|
| `theorem`, `proposition`, `lemma`, `corollary` | results that are proved, or quoted with an attribution. A result that is stated and proved is always in a box, never in a run-in paragraph |
| `definition` | definitions |
| `example` | worked examples and counterexamples, numbered, with a title and a `\label` |
| `remark` | side comments |
| `intuition` | what a definition or result says, in words |
| `pitfall` | common mistakes |
| `mlthread` | where the mathematics shows up in machine learning |
| `keyidea` | an idea that organizes a whole section |
| `sources` | matching sections of the textbooks |
| `chapterintro`, `chaptersummary`, `chapterplan` | chapter frame |
| `exercise` (+ `\hint`) | exercises of the book, numbered per chapter |

## Unnumbered items and citations

An unnumbered item that is cited elsewhere (a `pitfall`, an `intuition`
box, a run-in paragraph) gets a title and
`\pagelabel{prefix:kind:name}` (kinds: `pit`, `par`, `rem`), and
is cited by its title and page, never by its position:

```latex
\begin{pitfall}[Measurability]
\pagelabel{generalisation:pit:measurability}
...
the pitfall ``Measurability'' (p.~\pageref{generalisation:pit:measurability})
```

In the solutions and in the Essentials the same label is read through
`xr`: `(p.~\pageref*{book-generalisation:pit:measurability} of the book)`.
Worked examples with numbers are `example` boxes, not `intuition` boxes
or run-in paragraphs.

An Essentials box that summarizes a section of the book carries the
label of the section (`prefix:sec:name`); its corner then reads
"Section 7.1, p. 86" (`\bkp` in `tex/essentials.tex`, the series
template, does this), and in the text a section is cited as
`Section~\bk{prefix:sec:name}`, a figure as `Figure~\bk{prefix:fig:name}`.
Where a box would be cut by a page break although it fits on a page,
`\bookroom{<n>\baselineskip}` before the box (or before the heading above
it) moves it whole to the next page.

## Placement of figures

A figure sits on the page of the text that introduces it, and every
figure is cited in the text (`\cref`). Most figures are floats
(`[ht]`, `[!t]`), placed in the source next to the citing paragraph.
When a float cannot be made to land on the right page, the shared tools
are `[H]` (package `float`: the figure exactly where the source has it)
and `\bookroom{<length>}` before the statement or paragraph that must
stay with its figure (a new page unless that much room is left; it is
the hard `\Needspace` of the package `needspace`). No chapter-local
layout macros, no raw `\vskip`/`\penalty`, and not the soft
`\needspace`, which under `\raggedbottom` can break a page that still
has room. In a figure with two panels, the left panel is pushed to the
left margin and the right one to the right margin
(`\noindent ... \hfill ...`).

## Notation and conventions

- The space is `\R^n` with `\inner xy`, `\norm x` the Euclidean norm
  unless another norm is named. Symmetric matrices `\Sym_n` carry
  `\inner AB=\tr(AB)`; `A\psd0` means positive semidefinite.
- Convex functions take values in `\Rx`; `\dom f`, `\epi f`. *Proper*:
  not identically `+\infty`. *Closed*: closed epigraph.
- `\chf C` (iota) is the indicator function of C (0 on C, `+\infty`
  outside), `\supf C` the support function, `\proj C` the projection.
- The superscript star is the conjugate only: `\cj f`. A minimizer is
  `\xs`, the minimum value `\fs`. The polar cone is `\polar K`, the dual
  cone `\dcone K=-\polar K`, the normal cone `\ncone Cx`.
- `L` is a smoothness constant (Lipschitz constant of the gradient), `m`
  a strong-convexity constant, `G` a bound on subgradients, `k` the
  iteration, `\eta` a step size.
- Multipliers are `\lambda` (inequalities, `\lambda\ge0`) and `\nu`
  (equalities); the numbers of constraints are `p` and `q`. `\mu` is a
  measure, never a constant of `f`; the parameter of a barrier is
  `\theta`.
- Spelling: -ize (minimize, regularize), British otherwise (neighbourhood,
  behaviour, colour, centre; analyse).
- `\log` is the natural logarithm; expectations are written `\E[X]`.
- *Increasing* and *decreasing* are strict; otherwise *non-decreasing*,
  *non-increasing* (Chapter 3, paragraph "Increasing and
  non-decreasing").
- The empty set is `\varnothing`. Integers of five digits or more have a
  thin space: `10\,000`; the scripts write it into their macros.
- The front matter has a list of notation (`book/frontmatter/notation.tex`):
  a sign used in more than one chapter is entered there with the place of
  its definition.
- Primes are derivatives only; a second point is y or `\tilde x`.

## Proofs and figures

- Proofs are written step by step. A proof longer than a few lines is
  cut into labelled steps (`\emph{Step 1: title.}`), each saying what it
  proves before proving it. Most proofs start by saying why the result
  should be true and how the argument goes.
- A figure accompanies every definition or result that has a picture.
  Figures are drawn with TikZ or pgfplots in the source, and are
  labelled `prefix:fig:...`.
- Data of figures that are read quantitatively are computed by a script
  `tools/<name>_data.py` (NumPy only, seeded random generators), which
  writes `book/figures/*.dat` and `book/figures/*.tex` (macros for the
  numbers quoted in captions). Numbers in captions come from these
  macros, never typed by hand. The continuous integration reruns every
  script and checks that the committed files are unchanged. File names
  in `book/figures` must stay distinct when case is ignored.

## Writing

- Explain before formalizing: motivation, then definition, then result
  and proof, then an example.
- A definition only defines. When a definition relies on a fact, the
  fact gets its own statement and proof.
- Every result that is stated is proved; a result that is only quoted is
  attributed.
- Nothing is copied from the textbooks: statements, proofs and exercises
  are written in our own words, and a textbook is cited where it is
  followed.
- A tuple (vector or point given by numbers) has round brackets and
  commas; a matrix, rows included, has square brackets (`bmatrix`) and no
  commas. A vector has a column, it is not one: no transposed tuple, a
  column of numbers only in a product of matrices, rows written `a_i\tp`.
- LaTeX sources are wrapped at 80 columns.
