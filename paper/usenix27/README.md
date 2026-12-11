# USENIX Security '27 submission (anonymous)

`main.tex` is the submission draft in the official USENIX Security 2027 LaTeX template.
`usenix.sty` is the unmodified style file from
<https://www.usenix.org/sites/default/files/usenixsecurity2027_latex_templates.zip>
(zip SHA-256 `7dc55fc858881a7d64a06d7c8277be25c6dcc6070b17f74ef0d8a6bed70aa38e`, fetched 2026-12-12).

`paper/main.tex` is the older working draft and is not used here.

## Build

```sh
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Tested with pdfTeX 1.40.29 (TeX Live 2026, TinyTeX). Packages added to TinyTeX-1 for this
template: `pslatex microtype cite breakurl xkeyval filecontents zapfchan courier urlbst pgf
booktabs cleveref siunitx multirow caption enumitem`. Tectonic (XeTeX) does not build the
template: `breakurl` stops with "depends on hyperref" under XeTeX.

## Rules for this folder

- Anonymous: no names, affiliations, emails, acknowledgements, repository URLs, notebook or
  kernel names, or platform usernames, in the sources or in the PDF metadata.
- Every number must be supported by `researchMemory/CLAIMS.md` for the adapter it names.
  Gaps are `\todo{}`.
- `figures/fig1_threat_model.svg` is kept only as a source to redraw; the PDF does not use it,
  because it pairs v3's numbers with the withdrawn deployment framing.
