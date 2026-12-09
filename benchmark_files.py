"""Benchmark real Markdown file loading and warm retrieval on temporary corpora."""

from dataclasses import dataclass
from datetime import date
from math import ceil
from pathlib import Path
from shutil import copytree
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from generator import ABSTAIN, Generator
from okf_loader import load_documents
from pipeline import KNOWLEDGE, ask
from retriever import Retriever


@dataclass(frozen=True)
class Case:
    question: str
    sources: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    citations: tuple[str, ...] | None = None


BRAILLE_SOURCES = ("accessibility/braille.md", "accessibility/exception.md")
CASES = (
    Case(
        "What is the camera checkout loan period and weekend exception?",
        ("camera_checkout.md", "weekend_exception.md"),
        ("48 hours", "Monday at 10 a.m."),
    ),
    Case("When does the equipment desk open?", ("desk_hours.md",), ("9 a.m. to 5 p.m.",)),
    Case(
        "What is the braille display reservation period and accessibility exception?",
        BRAILLE_SOURCES,
        ("72 hours", "seven days"),
    ),
    Case("What is the braille display reservation period?", BRAILLE_SOURCES, ("72 hours",)),
    Case(
        "What is the accessibility exception for braille?",
        ("accessibility/exception.md", "accessibility/transport.md"),
        ("seven days",), ("accessibility/exception.md",),
    ),
    Case("desk", ("desk_hours.md",), ("9 a.m. to 5 p.m.",)),
    Case("What is the superseded 2022 lifetime policy?"),
    Case("What was the expired pilot?"),
    Case("What is the astrophysics tuition?"),
    Case("policy"),
)


def write_document(
    root: Path, name: str, title: str, body: str, tags: str, *, kind: str = "rule"
) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"---\ntype: {kind}\ntitle: {title}\nstatus: active\n"
        f"stale_after: 2099-12-31\ntags: [{tags}]\n---\n\n{body}\n",
        encoding="utf-8",
    )


def add_accessibility_files(root: Path) -> None:
    write_document(
        root, "accessibility/braille.md", "Braille display reservation period",
        "The braille display reservation period is 72 hours.\n\n"
        "Read the [accessibility exception](./exception.md#eligibility), "
        "the [same exception again](./exception.md#loan), and the [missing appendix](./missing.md).\n\n"
        "~~~markdown\n[Example destination](./transport.md)\n~~~",
        "braille, display, reservation, period",
    )
    write_document(
        root, "accessibility/exception.md", "Accessibility exception",
        "The accessibility exception extends a braille display reservation to seven days "
        "for students with an approved accommodation.\n\n"
        "See the [transport note](./transport.md).",
        "accessibility, exception", kind="exception",
    )
    write_document(
        root, "accessibility/transport.md", "Accessibility transport",
        "The transport note describes protective cases for braille displays.",
        "accessibility, transport", kind="note",
    )


def add_equipment_files(root: Path, start: int, end: int) -> None:
    topics = ("tripod", "microphone", "projector", "tablet", "lighting", "headphones")
    for i in range(start, end):
        topic = topics[i % len(topics)]
        write_document(
            root, f"equipment/item_{i:04d}.md", f"{topic.title()} equipment policy",
            f"Students may borrow {topic} equipment from the supply counter for one day. "
            "A staff member records the asset number, confirms its condition, and signs the receipt.\n\n"
            f"Return the {topic} in its labeled case during posted service hours. "
            "Availability depends on bookings. Report missing accessories before leaving the counter.",
            f"{topic}, equipment, checkout, hours",
        )


def p95(values: list[float]) -> float:
    return sorted(values)[ceil(len(values) * 0.95) - 1]


def run_corpus(root: Path, generator: Generator, size: int) -> bool:
    builds = []
    for _ in range(3):
        start = perf_counter()
        documents = load_documents(root)
        retriever = Retriever(documents)
        builds.append((perf_counter() - start) * 1000)
    print(f"\n{size} Markdown files | {len(documents)} indexed")
    filters_passed = (
        "legacy_2022_rules.md" not in documents and "expired_pilot.md" not in documents
    )
    print(f"{'PASS' if filters_passed else 'FAIL'} | deprecated and stale files excluded")

    passed = retrieval_passes = answer_passes = abstention_passes = 0
    answerable_count = sum(bool(case.sources) for case in CASES)
    for case in CASES:
        result = ask(case.question, retriever, generator)
        sources = tuple(doc.source for doc in result.retrieval.documents)
        retrieval_ok = sources == case.sources
        retrieval_passes += int(retrieval_ok)
        expected_citations = case.sources if case.citations is None else case.citations
        answer_ok = result.answer.citations == expected_citations
        if case.sources:
            answer_ok = answer_ok and all(fact in result.answer.text for fact in case.facts)
            answer_passes += int(answer_ok)
        else:
            answer_ok = answer_ok and result.answer.text == ABSTAIN
            abstention_passes += int(answer_ok)
        correct = retrieval_ok and answer_ok
        passed += int(correct)
        print(f"{'PASS' if correct else 'FAIL'} | {case.question}")
        if not correct:
            print(f"  Expected files {case.sources}, retrieved {sources}")
            print(f"  Expected citations {expected_citations}, cited {result.answer.citations}")
            print(f"  {result.answer.text}")

    retrieval, generation, total = [], [], []
    for _ in range(100):
        for case in CASES:
            result = ask(case.question, retriever, generator)
            retrieval.append(result.retrieval.elapsed_ms)
            generation.append(result.generation_ms)
            total.append(result.total_ms)

    retrieval_p95 = p95(retrieval)
    print(f"Quality {passed}/{len(CASES)} | {len(retrieval)} timed queries | "
          f"load + build median {median(builds):.6f} ms")
    print(f"Retrieval {retrieval_passes}/{len(CASES)} | "
          f"Answer facts and citations {answer_passes}/{answerable_count} | "
          f"Abstention {abstention_passes}/{len(CASES) - answerable_count}")
    print(f"Retrieval median {median(retrieval):.6f} ms | "
          f"p95 {retrieval_p95:.6f} ms | max {max(retrieval):.6f} ms")
    print(f"Offline generation p95 {p95(generation):.6f} ms | "
          f"offline end-to-end p95 {p95(total):.6f} ms")
    return filters_passed and passed == len(CASES) and retrieval_p95 < 10


def main() -> int:
    generator = Generator(offline=True)
    with TemporaryDirectory(prefix="tiny-rag-file-benchmark-") as tmp:
        root = Path(tmp) / "knowledge"
        copytree(KNOWLEDGE, root)
        filter_check = (
            "legacy_2022_rules.md" not in load_documents(root, as_of=date(2022, 12, 31))
            and "expired_pilot.md" in load_documents(root, as_of=date(2023, 12, 31))
            and "expired_pilot.md" not in load_documents(root, as_of=date(2024, 1, 1))
        )
        print(f"{'PASS' if filter_check else 'FAIL'} | "
              "deprecation and freshness boundary on independent dates")
        add_accessibility_files(root)
        small_size = len(list(root.rglob("*.md")))
        results = [filter_check]
        previous_size = small_size
        for size in sorted({small_size, max(small_size, 100), max(small_size, 1000)}):
            add_equipment_files(root, previous_size, size)
            results.append(run_corpus(root, generator, size))
            previous_size = size
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
