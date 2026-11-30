import json
from pathlib import Path
from typing import List

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz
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

    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(chunk_texts)

    if tfidf_matrix.shape[0] != len(all_chunks):
        raise ValueError("TF-IDF row count does not match the chunk count")

    chunk_data = [chunk.model_dump() for chunk in all_chunks]

    chunks_path = processed_directory / "chunks.json"
    with chunks_path.open("w", encoding="utf-8") as file:
        json.dump(chunk_data, file, ensure_ascii=False)

    joblib.dump(
        vectorizer,
        processed_directory / "tfidf_vectorizer.joblib",
    )
    save_npz(processed_directory / "tfidf_matrix.npz", tfidf_matrix)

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
