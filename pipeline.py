from dataclasses import dataclass
from pathlib import Path
import time

from generator import Answer, Generator
from okf_loader import load_documents
from retriever import Retrieval, Retriever


KNOWLEDGE = Path(__file__).resolve().parent / "knowledge"


@dataclass(frozen=True)
class Result:
    retrieval: Retrieval
    answer: Answer
    generation_ms: float
    total_ms: float


def make_retriever() -> Retriever:
    return Retriever(load_documents(KNOWLEDGE))


def ask(question: str, retriever: Retriever, generator: Generator) -> Result:
    start = time.perf_counter()
    retrieval = retriever.search(question)
    generation_start = time.perf_counter()
    answer = generator.generate(question, retrieval.documents)
    end = time.perf_counter()
    return Result(retrieval, answer, (end - generation_start) * 1000, (end - start) * 1000)


def print_result(result: Result) -> None:
    sources = ", ".join(doc.source for doc in result.retrieval.documents) or "(none)"
    print(f"Retrieved (seed first): {sources}")
    if result.answer.model_version:
        print(f"Served model: {result.answer.model_version}")
    print(result.answer.text)
    print(f"Retrieval {result.retrieval.elapsed_ms:.6f} ms | "
          f"Generation {result.generation_ms:.6f} ms | "
          f"End to end {result.total_ms:.6f} ms")
