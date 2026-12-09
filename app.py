import argparse

from generator import Generator
from pipeline import ask, make_retriever, print_result


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the Tiny RAG + OKF knowledge base.")
    parser.add_argument("question", nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="use the offline mock")
    mode.add_argument("--live", action="store_true", help="require Gemini and prompt for a key if needed")
    args = parser.parse_args()
    generator = None
    try:
        retriever = make_retriever()
        generator = Generator(offline=args.offline, live=args.live)
        print(f"Mode: {generator.mode}")
        if args.question is not None:
            print_result(ask(args.question, retriever, generator))
            return 0
        print("Ask a question about the fictional student equipment desk. Type /quit to exit.")
        while True:
            question = input("> ").strip()
            if question == "/quit":
                return 0
            if question:
                try:
                    print_result(ask(question, retriever, generator))
                except RuntimeError as exc:
                    print(exc)
    except EOFError:
        print()
        return 0
    except KeyboardInterrupt:
        print()
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if generator is not None:
            generator.close()


if __name__ == "__main__":
    raise SystemExit(main())
