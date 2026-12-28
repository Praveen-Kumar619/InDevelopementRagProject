# Learning notes

## Ingestion
Turning files into data the system can search.

## Metadata
Information about the text: here, the file name and page number. It must travel with
the text from the start, because it cannot be reliably guessed later.

## Text layer
A digital PDF stores characters and their positions. A scanned page is only a picture,
so it needs OCR.

## Check yourself
1. Why one record per page instead of one string per file?
2. Why keep blank pages?
3. Why can a scanned PDF return no text?

## Text cleaning
The same content should look the same to search. A hyphen at a line end is ambiguous,
so the cleaner uses rules of thumb that can be wrong.

## Chunking
Search works on focused pieces. Larger chunks keep more context but mix topics;
overlap protects facts near a boundary at the cost of repeated text.
