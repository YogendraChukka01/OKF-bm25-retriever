# Tiny RAG + OKF

**Ask a question about a folder of Markdown files and get an answer with file citations.**

Tiny RAG + OKF is a Python research prototype for **retrieval-augmented generation (RAG)**. It uses an **OKF-style Markdown format** with project-specific YAML fields and explicit links. BM25+ keyword ranking finds the best starting file, and one-hop link traversal brings in directly connected rules or exceptions. The index lives in memory and needs no vector database.

**Offline example:** Ask the included fictional equipment desk about a Friday camera checkout. The [standard rule](knowledge/camera_checkout.md) allows 48 hours; the [linked exception](knowledge/weekend_exception.md) changes the deadline to Monday at 10 a.m. The example shows why following a link can matter more than ranking the first result alone.

## Quick start

Use Python **3.10 or newer**. With `setup_project.py` in your working folder, run the four commands below. The installer creates the project beside itself and preserves existing regular files.

```sh
python setup_project.py
python -m pip install -r requirements.txt
python benchmark.py --offline
python app.py --offline
```

At the app prompt, try **“What is the camera checkout loan period and weekend exception?”** Type `/quit` to exit. Offline mode runs locally without a Gemini account or API key once the dependencies are installed.

<details>
<summary>Windows PowerShell with the Codex Python bundle</summary>

If you already have this project open in Codex and its local dependencies are installed, launch the app with `.\run-python.cmd app.py --offline`. If the bundled interpreter needs the dependencies, run these commands from the project folder.

```powershell
.\run-python.cmd -m pip install -r requirements.txt --target .tiny-rag-deps
.\run-python.cmd app.py --offline
```

To choose your own Python executable, set `TINY_RAG_PYTHON` to its path. Install the requirements into that interpreter’s environment.

</details>

## How it works

![Tiny RAG + OKF flow. On startup, eligible Markdown files become an in-memory index. Each question retrieves one starting file and follows its direct links. Gemini or the offline mock selects passages, then the CLI prints citations and timings.](architecture.svg)

1. **Load eligible files.** The loader validates YAML frontmatter and indexes files with `status: active` through their `stale_after` date, inclusive.
2. **Rank the question.** BM25+ scores informative keyword matches and gives a boost when a file’s title appears as a phrase in the question. The top-ranked file is the **seed**.
3. **Follow direct links.** The retriever keeps the seed and follows its outgoing Markdown links to other eligible files. A link to an exception can bring in evidence even when that exception ranks lower on its own.
4. **Select and cite passages.** Gemini returns passage IDs. The app validates the IDs and prints the corresponding source text with filenames. The offline mock selects passages by keyword overlap. When no passages are retrieved, the app abstains without calling Gemini.

The sample camera query retrieves [`camera_checkout.md`](knowledge/camera_checkout.md) first. Its link brings in [`weekend_exception.md`](knowledge/weekend_exception.md). The answer cites both files for the standard **48-hour** loan and the **Monday at 10 a.m.** deadline for Friday checkouts.

## Use live Gemini

1. Create a key in [Google AI Studio](https://aistudio.google.com/apikey).
2. In the project’s Git-ignored `.env` file, add the key after `GEMINI_API_KEY=`.
3. Run one question to confirm the setup.

```sh
python app.py --live "When does the equipment desk open?"
```

With the Windows launcher, use `.\run-python.cmd app.py --live "When does the equipment desk open?"`. A successful response prints the cited answer and the served model when Gemini supplies it.

The default model is `gemini-3.5-flash-lite`. Set `GEMINI_MODEL` in `.env` to override it. Shell environment variables take precedence over `.env`. Without a configured key, `--live` prompts for one with hidden input and the default mode uses the offline mock. Use `--offline` to force the mock even when a key is configured.

## Add your own knowledge

Create a `.md` file in [`knowledge/`](knowledge/) and restart the CLI so it rebuilds the index. Use the five frontmatter fields shown below. To connect a rule and its exception, use a relative Markdown link. The target can include a heading fragment. Linked files still need to be active and fresh.

```markdown
---
type: rule
title: Camera checkout
status: active
stale_after: 2099-12-31
tags: [camera, checkout]
---

The standard camera loan lasts 48 hours.

See the [weekend exception](./weekend_exception.md#weekend-exception).
```

In live mode, the app sends the question and retrieved passages to Gemini. Use offline mode for files you want to keep local.

## Benchmarks

| Command | What it measures |
| --- | --- |
| `python benchmark.py --offline` | Four questions on the original sample corpus, using the local mock |
| `python benchmark.py --live` | The same questions with live Gemini for cases that retrieve evidence |
| `python benchmark_files.py` | Retrieval, answer facts and citations, and abstention on temporary Markdown corpora of 9, 100, and 1,000 files |

On Windows, you can replace `python` in these commands with `.\run-python.cmd`.

### Verified results

Local Windows run on the fictional sample corpus and synthetic scale-test files.

| Test | Cases passed | Warm retrieval p95 |
| --- | ---: | ---: |
| Standard offline benchmark | 4/4 | 0.042 ms |
| File benchmark, 9 files | 10/10 | 0.048 ms |
| File benchmark, 100 files | 10/10 | 0.100 ms |
| File benchmark, 1,000 files | 10/10 | 0.062 ms |
| Live Gemini benchmark | 4/4 | 0.089 ms |

- **Warm retrieval p95** is the time within which 95% of measured lookups finished after the index had been built. The target is **under 10 ms**.
- **Load and build** is a startup cost. In the 1,000-file run, the median was about **693 ms**.
- **Live generation** is measured separately. The two Gemini requests in that run took **2.73 s** and **5.65 s**. Cases with no retrieved evidence abstained locally.

The timing loops repeat a fixed set of questions. The pass counts describe this test suite. Accuracy on new documents and questions is unmeasured, and selecting a source passage can still miss relevant evidence.

## Project map

| File | Purpose |
| --- | --- |
| [`setup_project.py`](setup_project.py) | Recreates the project files in a fresh folder |
| [`app.py`](app.py) and [`pipeline.py`](pipeline.py) | Command-line app and per-stage timing |
| [`okf_loader.py`](okf_loader.py) and [`retriever.py`](retriever.py) | File filtering, keyword ranking, and direct links |
| [`generator.py`](generator.py) | Gemini and offline passage selection with citations |
| [`benchmark.py`](benchmark.py) and [`benchmark_files.py`](benchmark_files.py) | Standard and larger-corpus tests |
| [`architecture.svg`](architecture.svg) | Downloadable pipeline diagram |
