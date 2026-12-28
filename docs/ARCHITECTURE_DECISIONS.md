# Decisions

1. One record per page, so every later chunk can cite a real page.
2. Blank pages are kept, so missing text is visible and numbering is complete.
3. PyMuPDF, as requested. It is AGPL-3.0 or commercial: review before distributing
   the app or offering it as a service.
4. Only Milestone 1 dependencies are listed; others are added when first used.
5. Pinned pymupdf 2.3. Version 2 bundles layout analysis and extra dependencies.
   We currently use only plain text extraction (get_text).
6. Chunks never cross pages, so each has one page citation. Sizes are in characters
   (800, overlap 150) as a starting point, to be checked against the embedding model
   and evaluated later.
