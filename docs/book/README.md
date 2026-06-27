# Textbook Source

This directory contains the LaTeX source for the textbook-style project documentation.

## Files

- `main.tex` is the book entry point.
- `chapters/` contains one chapter per top-level folder in the repository.

## Build

A LaTeX compiler is not installed in this workspace, so the PDF is not generated here.

To build the PDF on a machine with TeX installed:

```powershell
cd docs/book
pdflatex main.tex
pdflatex main.tex
```

If you have `latexmk`, prefer:

```powershell
latexmk -pdf main.tex
```

## Scope

This book is meant to be kept in sync with the repository and updated as the codebase evolves.

The current edition assumes the default Docker Compose path starts the full stack, including the API.
