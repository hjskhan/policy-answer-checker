"""Turns policy documents into passages and finds the closest ones to a claim."""

import hashlib
import json
import math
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
INDEX_FOLDER = Path(__file__).parent / ".index"
INDEX_FORMAT = "1"  # raise this when split_passages changes, so old indexes are rebuilt

BULLET = re.compile(r"^\s*[-*•\u25cf\uf0b7\ufffd]\s+")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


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
                return hf_hub_download(repo, name, revision=revision, local_files_only=True)
            except FileNotFoundError:
                return hf_hub_download(repo, name, revision=revision)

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

        text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    else:
        text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"{path} has no readable text (a scanned PDF needs OCR first)")
    return text


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_END.split(text) if s.strip()]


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
        self.counts = [Counter(words(p.text)) for p in passages]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.document_frequency = Counter(w for c in self.counts for w in c)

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
            INDEX_FOLDER.mkdir(exist_ok=True)
            np.savez(saved, vectors=vectors, passages=json.dumps([asdict(p) for p in passages]))
        return cls(passages, vectors)

    def keyword_scores(self, query: str) -> np.ndarray:
        total, average = len(self.passages), sum(self.lengths) / len(self.passages)
        scores = np.zeros(total)
        for word in set(words(query)):
            found = self.document_frequency[word]
            if not found:
                continue
            rarity = math.log(1 + (total - found + 0.5) / (found + 0.5))
            for i, count in enumerate(self.counts):
                length = 1.5 * (0.25 + 0.75 * self.lengths[i] / average)
                scores[i] += rarity * count[word] * 2.5 / (count[word] + length)
        return scores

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
