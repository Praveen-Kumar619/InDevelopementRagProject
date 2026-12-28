# Progress

## Completed (verified on Windows, Python 3.13.9, Anaconda base)
- Page-level PDF extraction: 5 tests passed; 6 sample pages read.
- Three fictional sample PDFs.
- Project virtual environment: created, 5 tests passed inside it (Milestone 1 done).

- Text cleaning: 11 tests passed in total (Milestone 2 done).

## In progress: Milestone 3
- Chunking: written, awaiting test run on the developer machine.

## Planned
- Embeddings, similarity search, pgvector, Ollama, citations.

## Known limitations
- A split compound word outside the prefix list may lose its hyphen.
- Cleaning removes the column spacing of tables.
- No OCR, so scanned pages give empty text.
- Tables and multi-column pages may come out in an odd order.
- Page numbers are positions in the file, which can differ from printed numbers.
