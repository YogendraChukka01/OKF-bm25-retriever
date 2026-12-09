import argparse
from math import ceil
from statistics import median
import time

from generator import Generator
from pipeline import ask, make_retriever, print_result


CASES = (
    ("What is the camera checkout loan period and weekend exception?",
     ("camera_checkout.md", "weekend_exception.md"),
     {"camera_checkout.md", "weekend_exception.md"}),
    ("When does the equipment desk open?",
     ("desk_hours.md",), {"desk_hours.md"}),
    ("What is the superseded 2022 lifetime policy?", (), set()),
    ("What is the astrophysics tuition?", (), set()),
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark the sample OKF corpus.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="use the offline mock")
    mode.add_argument("--live", action="store_true", help="require Gemini and prompt for a key if needed")
    parser.add_argument("--iterations", type=int, default=50,
                        help="timed retrieval runs per question (default: 50)")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")

    generator = None
    try:
        start = time.perf_counter()
        retriever = make_retriever()
        build_ms = (time.perf_counter() - start) * 1000
        generator = Generator(offline=args.offline, live=args.live)
        print(f"Mode: {generator.mode} | Corpus and index build {build_ms:.6f} ms")

        samples = []
        failures = 0
        for question, expected_sources, expected_citations in CASES:
            for _ in range(args.iterations):
                samples.append(retriever.search(question).elapsed_ms)
            result = ask(question, retriever, generator)
            sources = tuple(doc.source for doc in result.retrieval.documents)
            citations = set(result.answer.citations)
            passed = sources == expected_sources and citations == expected_citations
            failures += int(not passed)
            print(f"\n{'PASS' if passed else 'FAIL'} | {question}")
            print_result(result)
            if not passed:
                print(f"Expected sources {expected_sources}, citations {sorted(expected_citations)}")

        ordered = sorted(samples)
        p95 = ordered[ceil(len(ordered) * 0.95) - 1]
        print(f"\nRetrieval over {len(samples)} samples | median {median(samples):.6f} ms | "
              f"p95 {p95:.6f} ms | max {ordered[-1]:.6f} ms")
        print(f"Retrieval p95 < 10 ms: {'PASS' if p95 < 10 else 'FAIL'}")
        return int(bool(failures) or p95 >= 10)
    except (EOFError, KeyboardInterrupt):
        print()
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if generator is not None:
            generator.close()


if __name__ == "__main__":
    raise SystemExit(main())
