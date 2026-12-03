import json
from sklearn.metrics.pairwise import cosine_similarity
from pathlib import Path
from typing import List

import joblib
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
from src.models import (
    DocumentChunk,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    UnansweredQuestion,
)


class Retriever:
    def __init__(self, processed_directory: Path) -> None:
        self.processed_directory = processed_directory

        if not processed_directory.exists():
            raise FileNotFoundError(
                f"Directory not found at path: {processed_directory}. "
                "Run the index command first."
            )
        if not processed_directory.is_dir():
            raise NotADirectoryError(
                f"Path exists but is not a directory: {processed_directory}"
            )

        required_files = (
            "chunks.json",
            "tfidf_vectorizer.joblib",
            "tfidf_matrix.npz",
        )

        for filename in required_files:
            file_path = processed_directory / filename

            if not file_path.is_file():
                raise FileNotFoundError(
                    "Required index is missing or is not a file: "
                    f"{file_path}. "
                    "Run the index command first."
                )

        chunks_path = processed_directory / "chunks.json"
        with chunks_path.open("r", encoding="utf-8") as file:
            chunk_data = json.load(file)

        if not isinstance(chunk_data, list):
            raise TypeError(
                "The json file structure is not a list. The index is invalid. "
                "Rebuild it using the index command."
            )

        loaded_list: List[DocumentChunk] = []
        for item in chunk_data:
            validated_chunk = DocumentChunk.model_validate(item)
            loaded_list.append(validated_chunk)

        self.chunks = loaded_list

        vectorizer_path = processed_directory / "tfidf_vectorizer.joblib"
        self.vectorizer = joblib.load(vectorizer_path)
        if not isinstance(self.vectorizer, TfidfVectorizer):
            raise TypeError(
                "The saved object is not a TF-IDF vectorizer. The index is "
                "invalid. Rebuild it using the index command."
            )

        matrix_path = processed_directory / "tfidf_matrix.npz"
        self.matrix = scipy.sparse.load_npz(matrix_path)

        if not loaded_list:
            raise ValueError(
                "No chunks were created. The index is invalid. Rebuild it "
                "using the index command."
            )
        if self.matrix.shape[0] != len(loaded_list):
            raise ValueError(
                "TF-IDF row count does not match the chunk count. The index "
                "is invalid. Rebuild it using the index command."
            )
        feature_count = len(self.vectorizer.get_feature_names_out())
        if self.matrix.shape[1] != feature_count:
            raise ValueError(
                "Matrix column count does not match vectorizer features. The "
                "index is invalid. Rebuild it using the index command."
            )
        for chunk in self.chunks:
            if not chunk.text:
                raise ValueError(
                    "Chunk text is empty. The index is invalid. Rebuild it "
                    "using the index command."
                )
            if len(chunk.text) > 2000:
                raise ValueError(
                    "Chunk exceeds the character limit. The index is invalid. "
                    "Rebuild it using the index command."
                )
            if chunk.source.first_character_index < 0:
                raise ValueError(
                    "Chunk start position is negative. The index is invalid. "
                    "Rebuild it using the index command."
                )
            if (
                chunk.source.last_character_index
                <= chunk.source.first_character_index
            ):
                raise ValueError(
                    "Chunk end must come after its start. The index is "
                    "invalid. "
                    "Rebuild it using the index command."
                )
            chunk_length = (
                chunk.source.last_character_index
                - chunk.source.first_character_index
            )
            if chunk_length != len(chunk.text):
                raise ValueError(
                    "Chunk range does not match its text length. The index is "
                    "invalid. Rebuild it using the index command."
                )

    def search_chunks(self, query: str, k: int = 5) -> List[DocumentChunk]:

        if k < 0:
            raise ValueError("K should not be a negative")
        if k == 0:
            return []
        if not query.strip():
            return []

        query_vector = self.vectorizer.transform([query])

        if query_vector.nnz == 0:
            return []

        similarities = cosine_similarity(query_vector, self.matrix)

        numbers_greater_than_zero: List[int] = []

        for row_number, score in enumerate(similarities[0]):
            if score > 0:
                numbers_greater_than_zero.append(row_number)

        sorted_highest_first = sorted(
            numbers_greater_than_zero,
            key=lambda row_number: (
                -similarities[0][row_number],
                row_number,
            ),
        )

        selected_row_numbers = sorted_highest_first[:k]
        matching_chunks: List[DocumentChunk] = []

        for row_number in selected_row_numbers:
            chunk = self.chunks[row_number]
            matching_chunks.append(chunk)
        return matching_chunks

    def search_question(
        self, question: UnansweredQuestion, k: int = 5
    ) -> MinimalSearchResults:
        chunks: List[DocumentChunk] = self.search_chunks(question.question, k)

        source_list: List[MinimalSource] = []

        for chunk in chunks:
            source_list.append(chunk.source)

        return MinimalSearchResults(
            question_id=question.question_id,
            question=question.question,
            retrieved_sources=source_list,
        )

    def search_dataset(
        self, dataset: RagDataset, k: int = 5
    ) -> StudentSearchResults:
        if k < 0:
            raise ValueError("K should not be a negative")

        results: List[MinimalSearchResults] = []

        for question in tqdm(
            dataset.rag_questions, desc="Searching questions"
        ):
            result = self.search_question(question, k)
            results.append(result)

        return StudentSearchResults(search_results=results, k=k)
