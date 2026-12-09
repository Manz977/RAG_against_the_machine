from .models import (
    AnsweredQuestion,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
)
from typing import List
from pathlib import Path
from pydantic import ValidationError


def sources_match(retrieved: MinimalSource, expected: MinimalSource) -> bool:
    if retrieved.file_path != expected.file_path:
        return False

    overlap_start = max(
        retrieved.first_character_index,
        expected.first_character_index,
    )

    overlap_end = min(
        retrieved.last_character_index,
        expected.last_character_index,
    )

    overlap_length = max(0, overlap_end - overlap_start)

    if overlap_length == 0:
        return False

    retrieved_length = (
        retrieved.last_character_index - retrieved.first_character_index
    )
    expected_length = (
        expected.last_character_index - expected.first_character_index
    )

    union_length = retrieved_length + expected_length - overlap_length

    if union_length <= 0:
        return False

    iou = overlap_length / union_length
    return iou > 0.05


def recall_for_question(
    correct_sources: List[MinimalSource],
    retrieved_sources: List[MinimalSource],
    k: int,
) -> float:
    if k < 0:
        raise ValueError("K couldn't be negative")

    if not correct_sources:
        raise ValueError(
            "The correct sources are empty, no number to divide it by"
        )

    top_results = retrieved_sources[:k]
    found_count = 0

    for correct_source in correct_sources:
        for retrieved_source in top_results:
            if sources_match(retrieved_source, correct_source):
                found_count += 1
                break
    return found_count / len(correct_sources)


def evaluate_recall_at_k(
    dataset: RagDataset,
    results: StudentSearchResults,
    k: int,
) -> float:
    if k < 0 or results.k < 0:
        raise ValueError(
            "K cannot be negative, or the saved results have an invalid k."
        )
    if k > results.k:
        raise ValueError(
            "Cannot calculate recall at k: too few results were saved."
        )
    if not dataset.rag_questions:
        raise ValueError("The reference dataset has no questions.")

    correct_by_id: dict[str, AnsweredQuestion] = {}

    for question in dataset.rag_questions:
        if not isinstance(question, AnsweredQuestion):
            raise ValueError(
                "Every reference question must have correct sources."
            )
        if question.question_id in correct_by_id:
            raise ValueError("Duplicate question ID in the reference dataset.")
        correct_by_id[question.question_id] = question

    retrieved_by_id: dict[str, MinimalSearchResults] = {}

    for result in results.search_results:
        if result.question_id in retrieved_by_id:
            raise ValueError("Duplicate question ID in search results.")
        retrieved_by_id[result.question_id] = result

    missing_ids: set[str] = set(correct_by_id) - set(retrieved_by_id)
    extra_ids: set[str] = set(retrieved_by_id) - set(correct_by_id)

    if missing_ids:
        raise ValueError("Search results are missing reference questions.")
    if extra_ids:
        raise ValueError("Search results contain unknown question IDs.")

    total_recall: float = 0.0

    for question_id, question in correct_by_id.items():
        result = retrieved_by_id[question_id]

        if result.question != question.question:
            raise ValueError("Question text does not match its question ID.")

        question_recall: float = recall_for_question(
            question.sources,
            result.retrieved_sources,
            k,
        )
        total_recall += question_recall
    return total_recall / len(correct_by_id)


def load_evaluation_inputs(
    student_search_results_path: Path,
    dataset_path: Path,
) -> tuple[StudentSearchResults, RagDataset]:
    if not student_search_results_path.is_file():
        raise FileNotFoundError(
            "Search results file is missing or is not a file."
        )
    if not dataset_path.is_file():
        raise FileNotFoundError(
            "Reference dataset file is missing or is not a file."
        )

    try:
        search_text = student_search_results_path.read_text(encoding="utf-8")
        search_results = StudentSearchResults.model_validate_json(search_text)
    except (ValidationError, UnicodeDecodeError) as exc:
        raise ValueError("Search results JSON is invalid.") from exc

    try:
        dataset_text = dataset_path.read_text(encoding="utf-8")
        dataset = RagDataset.model_validate_json(dataset_text)
    except (ValidationError, UnicodeDecodeError) as exc:
        raise ValueError("Reference dataset JSON is invalid.") from exc

    return search_results, dataset


    