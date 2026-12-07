import json
from pathlib import Path
from typing import List

import joblib
import re
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import save_npz, csr_matrix
from tqdm import tqdm

from src.chunking import chunk_markdown, chunk_python
from src.models import DocumentChunk


def discover_source_files(raw_directory: Path) -> List[Path]:
    supported_extensions = {".py", ".md", ".markdown", ".txt"}

    if not raw_directory.exists():
        raise FileNotFoundError(
            f"Directory not found at path: {raw_directory}"
        )

    if not raw_directory.is_dir():
        raise NotADirectoryError(
            f"Path exists but is not a directory: {raw_directory}"
        )

    source_files: List[Path] = []

    for file in raw_directory.rglob("*"):
        if file.is_file():
            if file.suffix.lower() in supported_extensions:
                source_files.append(file)
    source_files.sort()
    if not source_files:
        raise ValueError("No supported source files were found.")
    return source_files


def chunk_source_file(
    source_path: Path,
    project_root: Path,
    max_chunk_size: int = 2000,
) -> List[DocumentChunk]:
    source_path = source_path.resolve()
    project_root = project_root.resolve()
    relative_path = source_path.relative_to(project_root).as_posix()

    with source_path.open("r", encoding="utf-8", newline="") as file:
        original_text = file.read()

    if source_path.suffix.lower() == ".py":
        return chunk_python(
            original_text,
            relative_path,
            max_chunk_size,
        )

    return chunk_markdown(original_text, relative_path, max_chunk_size)


def build_index(
    raw_directory: Path,
    processed_directory: Path,
    max_chunk_size: int = 2000,
) -> dict[str, object]:
    project_root = Path(__file__).resolve().parent.parent
    if max_chunk_size <= 0 or max_chunk_size > 2000:
        raise ValueError("Chunk size must be 1 through 2000")

    processed_directory.mkdir(parents=True, exist_ok=True)
    source_files = discover_source_files(raw_directory)

    all_chunks: List[DocumentChunk] = []
    skipped_files: List[dict[str, str]] = []

    for source_file in tqdm(source_files, desc="indexing files"):
        try:
            file_chunks = chunk_source_file(
                source_file,
                project_root,
                max_chunk_size,
            )
            all_chunks += file_chunks
        except (OSError, UnicodeDecodeError) as e:
            skipped_files.append(
                {
                    "file_path": str(source_file),
                    "error": str(e),
                }
            )
    if not all_chunks:
        raise ValueError("No chunks were created; cannot build the index.")

    for chunk in all_chunks:
        if len(chunk.text) > max_chunk_size:
            raise ValueError(
                f"Chunk exceeds max_chunk_size: {chunk.source.file_path}"
            )

    chunk_texts: List[str] = [chunk.text for chunk in all_chunks]

    vectorizer = CountVectorizer(
        tokenizer=tokenize_for_search,
        lowercase=False,
        token_pattern=None,
    )
    count_matrix = csr_matrix(vectorizer.fit_transform(chunk_texts))

    matrix_shape = count_matrix.shape

    if matrix_shape is None:
        raise ValueError("Count matrix has no shape.")

    if matrix_shape[0] != len(all_chunks):
        raise ValueError(
            "Count matrix row count does not match the chunk count"
        )

    chunk_lengths = np.asarray(count_matrix.sum(axis=1)).ravel()
    average_chunk_length = float(chunk_lengths.mean())
    document_frequencies = np.asarray(
        count_matrix.getnnz(axis=0)
    ).ravel()
    number_of_chunks = len(all_chunks)
    idf_weights = np.log1p(
        (number_of_chunks - document_frequencies + 0.5)
        / (document_frequencies + 0.5)
    )
    chunk_data = [chunk.model_dump() for chunk in all_chunks]

    chunks_path = processed_directory / "chunks.json"
    with chunks_path.open("w", encoding="utf-8") as file:
        json.dump(chunk_data, file, ensure_ascii=False)

    joblib.dump(
        vectorizer,
        processed_directory / "count_vectorizer.joblib",
    )
    save_npz(processed_directory / "count_matrix.npz", count_matrix)
    np.savez(
        processed_directory / "bm25_stats.npz",
        chunk_lengths=chunk_lengths,
        average_chunk_length=average_chunk_length,
        idf_weights=idf_weights,
    )
    metadata = {
        "max_chunk_size": max_chunk_size,
        "files_discovered": len(source_files),
        "files_skipped": len(skipped_files),
        "files_processed": len(source_files) - len(skipped_files),
        "chunks_created": len(all_chunks),
        "output_directory": str(processed_directory),
        "skipped_files": skipped_files,
    }
    metadata_path = processed_directory / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return metadata


def tokenize_for_search(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9_]+", text)
    tokens: list[str] = []

    for word in words:
        tokens.append(word.lower())

        separated = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)

        separated = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", separated)

        components = separated.replace("_", " ").split()

        if len(components) > 1:
            tokens.extend(component.lower() for component in components)

    return tokens
