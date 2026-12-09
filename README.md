# Tiny RAG + OKF

A Python 3.10+ research prototype with a fictional student equipment desk corpus.
The startup loader admits active files through their stale_after date, inclusive.
Restart the CLI to pick up corpus edits. Each query ranks matching files
with in-memory BM25+ and boosts titles that occur as a phrase in the question.
A term present in at least 80% of the corpus and at least ten documents
cannot qualify a file on its own. The retriever chooses one seed and follows
its explicit outgoing relative Markdown links to eligible documents.

Run these commands from the directory containing setup_project.py.

    python setup_project.py
    python -m pip install -r requirements.txt
    python benchmark.py
    python app.py

On Windows, run-python.cmd can use the installed Codex Python bundle or an
installed Python from PATH. Set TINY_RAG_PYTHON to a Python executable path
to choose it explicitly. Install the requirements for that interpreter
if using your own Python.

For Gemini, fill in GEMINI_API_KEY in the project's gitignored .env file.
An environment variable takes precedence over a value in .env. If no key
is configured, the app uses the deterministic keyword mock by default.
Use --live for a hidden key prompt or --offline to force the mock.
The default requested model is gemini-3.5-flash-lite.
GEMINI_MODEL can override the requested ID. The CLI displays the served
model version when Gemini returns it.

Gemini selects evidence passages using structured output. The app checks
every selected ID before displaying the source text with its filename.
Grounding here guarantees the provenance of the displayed text. Passage
selection can still omit relevant evidence or include irrelevant text.
Offline output exercises retrieval and citations through keyword overlap.
For queries with multiple keywords, a linked passage needs at least two
shared terms to be cited by the mock.

The benchmark prints timings in milliseconds to six decimal places.
It reports the one-time build, per-question retrieval and generation,
end-to-end latency, and retrieval median, p95 and maximum. The 10 ms
target applies to warm retrieval p95 for this sample corpus.

Run benchmark_files.py to test temporary corpora at multiple sizes. Its
quality summary reports retrieval, facts and citations, and abstention
separately. The file benchmark uses the offline mock.
