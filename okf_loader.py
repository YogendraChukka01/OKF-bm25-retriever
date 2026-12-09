from dataclasses import dataclass
from datetime import date
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
import yaml


LINK = re.compile(r"(?<!!)\[[^\]\n]+\]\(\./[^\s()?#\\]+\.md(?:#[^\s()]*)?\)")
MARKDOWN = MarkdownIt("commonmark")
SAFE_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    kind: str
    tags: tuple[str, ...]
    body: str
    links: tuple[str, ...]


def linked_files(source: str, body: str) -> tuple[str, ...]:
    if "./" not in body:
        return ()
    directory = posixpath.dirname(source)
    targets = {}
    for block in MARKDOWN.parse(body):
        for token in block.children or ():
            if token.type != "link_open":
                continue
            href = token.attrGet("href") or ""
            if not href.startswith("./"):
                continue
            destination = urlsplit(href)
            path = unquote(destination.path)
            if not destination.query and path.endswith(".md"):
                target = posixpath.normpath(posixpath.join(directory, path))
                targets[target] = None
    return tuple(targets)


def load_documents(root: Path, *, as_of: date | None = None) -> dict[str, Document]:
    if not root.is_dir():
        raise ValueError(f"Missing OKF directory: {root}")
    root = root.resolve()
    as_of = as_of or date.today()
    documents = {}
    for path in sorted(root.rglob("*.md")):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            continue
        source = path.relative_to(root).as_posix()
        try:
            opening, yaml_text, body = re.split(
                r"(?m)^---[ \t]*\n", path.read_text(encoding="utf-8-sig"), maxsplit=2
            )
            metadata = yaml.load(yaml_text, Loader=SAFE_LOADER)
            if opening or not isinstance(metadata, dict):
                raise ValueError("expected YAML frontmatter at the start")
            kind, title, status = (metadata[key] for key in ("type", "title", "status"))
            if not all(isinstance(value, str) and value.strip() for value in (kind, title, status)):
                raise ValueError("type, title and status must be nonempty text")
            expires = date.fromisoformat(str(metadata["stale_after"]))
            tags = metadata["tags"]
            if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
                raise ValueError("tags must be a list of strings")
        except (KeyError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"{source}: invalid OKF frontmatter ({exc})") from exc

        if status.strip().casefold() != "active" or as_of > expires:
            continue
        documents[source] = Document(source, title, kind, tuple(tags), body.strip(), linked_files(source, body))
    return documents
