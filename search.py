"""Turns policy documents into passages and finds the closest ones to a claim."""

import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import zip_longest
from pathlib import Path

import numpy as np
import onnxruntime
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# SHA-256 of each model file at the pinned revision. A file that does not match is refused.
CHECKSUMS = {
    ("sentence-transformers/all-MiniLM-L6-v2", "tokenizer.json"):
        "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model.onnx"):
        "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
    ("cross-encoder/nli-deberta-v3-xsmall", "tokenizer.json"):
        "5124ef2ead1a10a717703bc436de7f353da76d6340e4587719b42b1693707964",
    ("cross-encoder/nli-deberta-v3-xsmall", "onnx/model.onnx"):
        "7105da41f625c42eca24e9465ec99150d02a80e644659d7a1daa93a6357155d4",
}

# Where the passage index is saved. Set POLICY_CHECKER_CACHE to move it, or pass
# use_cache=False (the --no-cache flag) to keep the policy text off the disk.
INDEX_FOLDER = Path(os.environ.get("POLICY_CHECKER_CACHE", Path(__file__).parent / ".index"))
INDEX_FORMAT = "2"  # raise this when split_passages changes, so old indexes are rebuilt

MAX_PDF_BYTES = 50 * 1024 * 1024
MAX_PDF_PAGES = 500

BULLET = re.compile(r"^\s*(?:[-*•\u25cf\uf0b7\ufffd]|\d{1,3}[.)]|[a-z][.)])\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘(])")
ABBREVIATIONS = re.compile(
    r"\b(?:Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|vs|etc|approx|dept|est|inc|ltd|e\.g|i\.e)\.",
    re.IGNORECASE,
)
MARKDOWN = [
    (re.compile(r"^\s{0,3}#{1,6}\s+"), ""),  # heading marker
    (re.compile(r"^\s{0,3}>\s?"), ""),  # blockquote marker
    (re.compile(r"!?\[([^\]]*)\]\([^)]*\)"), r"\1"),  # [text](url) -> text
    (re.compile(r"`([^`]*)`"), r"\1"),  # inline code
    (re.compile(r"(\*\*|__)(.+?)\1"), r"\2"),  # bold
    (re.compile(r"(?<![A-Za-z0-9])[*_](?=\S)(.+?)(?<=\S)[*_](?![A-Za-z0-9])"), r"\1"),  # italic
]


@dataclass
class Passage:
    text: str
    section: str
    source: str


class OnnxModel:
    """A tokenizer and an ONNX model, downloaded once and then read from the local cache."""

    def __init__(self, repo: str, revision: str):
        def fetch(name: str) -> str:
            try:
                path = hf_hub_download(repo, name, revision=revision, local_files_only=True)
            except FileNotFoundError:
                path = hf_hub_download(repo, name, revision=revision)
            expected = CHECKSUMS.get((repo, name))
            if expected:
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                if digest != expected:
                    raise ValueError(f"{repo}/{name} does not match its pinned checksum; refusing to load it")
            return path

        self.tokenizer = Tokenizer.from_file(fetch("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding()
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)  # more was slower when measured
        self.session = onnxruntime.InferenceSession(
            fetch("onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    def run(self, texts: list) -> tuple[np.ndarray, np.ndarray]:
        """Takes strings or (first, second) pairs. Returns the raw output and the token mask."""
        encoded = self.tokenizer.encode_batch(texts)
        mask = np.array([e.attention_mask for e in encoded], dtype=np.int64)
        inputs = {
            "input_ids": np.array([e.ids for e in encoded], dtype=np.int64),
            "attention_mask": mask,
            "token_type_ids": np.array([e.type_ids for e in encoded], dtype=np.int64),
        }
        inputs = {name: value for name, value in inputs.items() if name in self.input_names}
        return self.session.run(None, inputs)[0], mask


class Embedder:
    def __init__(self):
        self.model = OnnxModel(EMBEDDING_MODEL, EMBEDDING_REVISION)

    def embed(self, texts: list[str]) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), 32):
            tokens, mask = self.model.run(texts[start : start + 32])
            mask = mask[:, :, None]
            mean = (tokens * mask).sum(axis=1) / mask.sum(axis=1)
            batches.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.vstack(batches).astype(np.float32)


def read_document(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        size = path.stat().st_size
        if size > MAX_PDF_BYTES:
            raise ValueError(f"{path} is {size // 1024 // 1024} MB; the limit is {MAX_PDF_BYTES // 1024 // 1024} MB")
        reader = PdfReader(path)
        if len(reader.pages) > MAX_PDF_PAGES:
            raise ValueError(f"{path} has {len(reader.pages)} pages; the limit is {MAX_PDF_PAGES}")
        text = "\n".join(page.extract_text() for page in reader.pages)
    else:
        text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{path} has no readable text (a scanned PDF needs OCR first)")
    return text


def strip_markdown(line: str) -> str:
    for pattern, replacement in MARKDOWN:
        line = pattern.sub(replacement, line)
    return line


def split_sentences(text: str) -> list[str]:
    """Splits on sentence-ending punctuation. "Dr. Smith" and "e.g. this" stay whole."""
    guarded = ABBREVIATIONS.sub(lambda m: m.group().replace(".", "\x00"), text)
    return [s.replace("\x00", ".").strip() for s in SENTENCE_END.split(guarded) if s.strip()]


def split_passages(text: str, source: str) -> list[Passage]:
    """One passage per sentence. A bullet is joined to the sentence that introduces it."""
    blocks: list[list[str]] = []  # [kind, text], kind is heading, bullet or text
    for line in text.splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        ended = not blocks or blocks[-1][0] == "heading" or blocks[-1][1][-1:] in ".!?:;"
        if not line:
            if blocks and blocks[-1][0] == "text" and ended:
                blocks.append(["text", ""])
        elif line.startswith("#"):
            blocks.append(["heading", line.lstrip("# ")])
        elif BULLET.match(line):
            blocks.append(["bullet", BULLET.sub("", line)])
        elif ended and len(line) < 60 and line[-1] not in ".!?:;,":
            blocks.append(["heading", line])
        elif blocks and blocks[-1][0] == "text":
            blocks[-1][1] = f"{blocks[-1][1]} {line}".strip()
        elif blocks and blocks[-1][0] == "bullet" and not ended:
            blocks[-1][1] += f" {line}"
        else:
            blocks.append(["text", line])

    passages, section, lead_in = [], "", ""
    for kind, content in blocks:
        if not content:
            continue
        if kind == "heading":
            section, lead_in = content, ""
        elif kind == "bullet":
            item = content.rstrip(";.")
            passages.append(Passage(f"{lead_in} {item}.".strip(), section, source))
        else:
            sentences = split_sentences(content)
            lead_in = sentences[-1] if sentences[-1].endswith(":") else ""
            passages += [Passage(s, section, source) for s in sentences if s != lead_in]
    return passages


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class PolicyIndex:
    """Finds passages by meaning (embeddings) and by exact words (BM25)."""

    def __init__(self, passages: list[Passage], vectors: np.ndarray):
        self.passages = passages
        self.vectors = vectors
        counts = [Counter(words(p.text)) for p in passages]
        self.vocabulary = {w: i for i, w in enumerate(sorted({w for c in counts for w in c}))}
        # term frequency matrix, passages x words, so a query is a few vector operations
        self.frequency = np.zeros((len(passages), len(self.vocabulary)), dtype=np.float32)
        for row, count in enumerate(counts):
            for word, n in count.items():
                self.frequency[row, self.vocabulary[word]] = n
        self.lengths = self.frequency.sum(axis=1)
        self.document_frequency = (self.frequency > 0).sum(axis=0)

    @classmethod
    def build(cls, paths: list[Path], embedder, use_cache: bool = True) -> "PolicyIndex":
        documents = [(path.name, read_document(path)) for path in paths]
        fingerprint = json.dumps([INDEX_FORMAT, EMBEDDING_REVISION, documents])
        saved = INDEX_FOLDER / f"{hashlib.sha256(fingerprint.encode()).hexdigest()[:16]}.npz"
        if use_cache and saved.exists():
            with np.load(saved) as data:
                passages = [Passage(**p) for p in json.loads(str(data["passages"]))]
                return cls(passages, data["vectors"])
        passages = [p for name, text in documents for p in split_passages(text, name)]
        vectors = embedder.embed([p.text for p in passages])
        if use_cache:
            INDEX_FOLDER.mkdir(parents=True, exist_ok=True)
            np.savez(saved, vectors=vectors, passages=json.dumps([asdict(p) for p in passages]))
        return cls(passages, vectors)

    def keyword_scores(self, query: str) -> np.ndarray:
        """BM25, k1 = 1.5 and b = 0.75, vectorised over all passages."""
        columns = [self.vocabulary[w] for w in set(words(query)) if w in self.vocabulary]
        total = len(self.passages)
        if not columns or not total:
            return np.zeros(total)
        found = self.document_frequency[columns]
        rarity = np.log(1 + (total - found + 0.5) / (found + 0.5))
        count = self.frequency[:, columns]
        length = 1.5 * (0.25 + 0.75 * self.lengths / self.lengths.mean())
        return (rarity * count * 2.5 / (count + length[:, None])).sum(axis=1)

    def search(self, query: str, query_vector: np.ndarray, limit: int | None = 10):
        """Returns (passage, similarity) pairs. limit=None returns every passage.

        Takes turns between the best passages by meaning and the best by keyword, so a
        strong match in one list cannot be outvoted by weak matches in both.
        """
        similarity = self.vectors @ query_vector
        keywords = self.keyword_scores(query)
        by_meaning = [int(i) for i in np.argsort(-similarity, kind="stable")]
        by_keyword = [int(i) for i in np.argsort(-keywords, kind="stable") if keywords[i] > 0]
        turns = [i for pair in zip_longest(by_meaning, by_keyword) for i in pair if i is not None]
        best = list(dict.fromkeys(turns))[:limit]
        return [(self.passages[i], float(similarity[i])) for i in best]
