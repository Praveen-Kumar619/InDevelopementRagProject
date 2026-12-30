"""Shared exceptions for multi-format document ingestion."""


class DocumentLoadError(Exception):
    """Base exception raised when a document cannot be loaded or parsed."""


class UnsupportedFormatError(DocumentLoadError):
    """Raised when no registered loader supports the file's format."""


class EmptyDocumentError(DocumentLoadError):
    """Raised when a document file is empty (0 bytes) or contains no extractable units."""


class FileSizeLimitError(DocumentLoadError):
    """Raised when a document exceeds the configured maximum file size."""
