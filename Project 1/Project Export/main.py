#!/usr/bin/env python3
"""Deterministic RAG pipeline for CSE/DSC 234 Project 1.

Usage:
    python3 main.py --input input_filename --output output_filename

Input JSON schema:
    [{"question_id": int, "question": str}, ...]

Output JSON schema:
    [{"question_id": int, "answer": str, "retrieved_context": str,
      "sources": [{"file": str, "lines": [start, end]}, ...]}, ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

try:
    import tiktoken

    _ENCODER = tiktoken.get_encoding("gpt2")
except Exception:
    _ENCODER = None

try:
    from sentence_transformers import CrossEncoder
except Exception:
    CrossEncoder = None


# -----------------------------
# Fixed final pipeline config
# -----------------------------

CORPUS_DIR = Path(os.environ.get("CORPUS_DIR", "sourcedocs"))
MAX_INPUT_TOKENS = int(os.environ.get("MAX_INPUT_TOKENS", "2000"))

# Chosen from the 8-config notebook search space:
# 2 chunk sizes x 4 retrieval configs.  This final script fixes one config
# because the submitted main.py must be deterministic.
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "32"))
SEARCH_TYPE = os.environ.get("SEARCH_TYPE", "similarity")  # "mmr" or "similarity"
K = int(os.environ.get("K", "5"))
FETCH_K = int(os.environ.get("FETCH_K", "20"))
MMR_LAMBDA = float(os.environ.get("MMR_LAMBDA", "0.5"))
RERANK_TOP_N = int(os.environ.get("RERANK_TOP_N", "5"))

EMBEDDING_MODEL = os.environ.get(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
RERANKER_MODEL = os.environ.get(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2"
)
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", "api-mistral-small-3.2-2506")
TRITON_BASE_URL = os.environ.get("TRITON_BASE_URL", "https://tritonai-api.ucsd.edu")

INSTRUCTIONS = """You are a careful technical-documentation QA assistant.
Answer the user's question using only the provided RapidFire AI documentation context.
If the context does not contain enough evidence, say that the provided context is insufficient.
Do not invent APIs, parameters, or behavior. Keep the answer concise and directly grounded in the context.
"""


# -----------------------------
# Token budget helpers
# -----------------------------

def count_tokens(text: str) -> int:
    """Count tokens using the project definition: whitespace-separated words."""
    return len(text.split())


def trim_to_tokens(text: str, max_tokens: int) -> str:
    """Trim text to at most max_tokens whitespace-separated tokens."""
    if max_tokens <= 0:
        return ""

    words = text.split()
    if len(words) <= max_tokens:
        return text

    return " ".join(words[:max_tokens])


def build_user_prompt(question: str, context: str) -> str:
    return f"Question: {question}\n\nContext:\n{context}\n\nYour response:"



def fit_context_to_budget(question: str, context: str) -> str:
    """
    Keep system prompt + user prompt + retrieved context within MAX_INPUT_TOKENS.
    The project defines tokens using whitespace separation, not a model tokenizer.
    """
    empty_prompt = build_user_prompt(question, "")
    used = count_tokens(INSTRUCTIONS) + count_tokens(empty_prompt)

    # Small safety buffer for formatting/newlines/prompt wrapping.
    remaining = MAX_INPUT_TOKENS - used - 50

    return trim_to_tokens(context, remaining)

def normalize_source_name(path: str) -> str:
    # Handles uploaded names like configs(1).rst or ragspecs(2).rst.
    name = os.path.basename(path)
    return re.sub(r"\(\d+\)(?=\.rst$)", "", name)

def doc_to_source_evidence(doc: Document) -> Dict[str, listtype[int]]:
    """Recover an approximate source line span for a retrieved LangChain Document."""
    source_path = doc.metadata.get("source", "")
    file_name = normalize_source_name(source_path)
    content = doc.page_content.strip()

    if not source_path or not content:
        return {"file": file_name, "lines": [1, 1]}

    try:
        full_text = read_source_file(source_path)
    except Exception:
        return {"file": file_name, "lines": [1, 1]}

    start_char = full_text.find(content)

    if start_char == -1:
        # Fallback: use a smaller exact anchor from the first non-empty line.
        non_empty = [line.strip() for line in content.splitlines() if line.strip()]
        anchor = non_empty[0][:120] if non_empty else content[:120]
        start_char = full_text.find(anchor)

    if start_char == -1:
        return {"file": file_name, "lines": [1, 1]}

    end_char = min(len(full_text), start_char + len(content))
    start_line = full_text[:start_char].count("\n") + 1
    end_line = full_text[:end_char].count("\n") + 1

    return {"file": file_name, "lines": [start_line, end_line]}

def docs_to_source_evidence(docs: listtype[Document]) -> listtype[Dict[str, listtype[int]]]:
    evidence = []
    seen = set()

    for doc in docs:
        item = doc_to_source_evidence(doc)
        key = (item["file"], item["lines"][0], item["lines"][1])

        if key not in seen:
            seen.add(key)
            evidence.append(item)

    return evidence


def unique_sources(docs: Iterable[Document]) -> List[Dict[str, Any]]:
    evidence: List[Dict[str, Any]] = []
    seen: set[Tuple[str, int, int]] = set()
    for doc in docs:
        item = doc_to_source_evidence(doc)
        lines = item.get("lines", [1, 1])
        key = (item.get("file", ""), int(lines[0]), int(lines[1]))
        if key not in seen:
            seen.add(key)
            evidence.append(item)
    return evidence


def document_to_context(doc: Document) -> str:
    file_name = normalize_source_name(doc.metadata.get("source", ""))
    return f"{file_name}: {doc.page_content.strip()}"


def build_budgeted_context(question: str, docs: List[Document]) -> Tuple[str, List[Document]]:
    """Include retrieved docs until the 2,000-token input budget is reached."""
    budget = context_budget_for(question)
    pieces: List[str] = []
    included_docs: List[Document] = []

    for doc in docs:
        piece = document_to_context(doc)
        candidate = "\n\n---\n\n".join(pieces + [piece])
        if count_tokens(candidate) <= budget:
            pieces.append(piece)
            included_docs.append(doc)
            continue

        used = count_tokens("\n\n---\n\n".join(pieces)) if pieces else 0
        separator_tokens = count_tokens("\n\n---\n\n") if pieces else 0
        remaining = budget - used - separator_tokens
        trimmed = trim_to_tokens(piece, remaining)
        if trimmed.strip():
            pieces.append(trimmed)
            included_docs.append(doc)
        break

    return "\n\n---\n\n".join(pieces), included_docs


# -----------------------------
# API / model helpers
# -----------------------------

def load_api_key() -> str:
    key = os.environ.get("TRITON_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()

    key_file = Path.home() / "api-key.txt"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()

    raise RuntimeError(
        "Missing Triton API key. Set TRITON_API_KEY or place api-key.txt in your home directory."
    )


def generate_answer(client: OpenAI, question: str, context: str) -> str:
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": build_user_prompt(question, context)},
    ]

    try:
        response = client.chat.completions.create(
            model=GENERATOR_MODEL,
            messages=messages,
            max_completion_tokens=512,
            temperature=0.0,
        )
    except TypeError:
        # Some OpenAI-compatible gateways expect max_tokens instead.
        response = client.chat.completions.create(
            model=GENERATOR_MODEL,
            messages=messages,
            max_tokens=512,
            temperature=0.0,
        )

    return (response.choices[0].message.content or "").strip()


# -----------------------------
# RAG setup and execution
# -----------------------------

def ensure_corpus_dir() -> None:
    """Use sourcedocs/ if present; otherwise unzip sourcedocs.zip when available."""
    if CORPUS_DIR.exists():
        return

    zip_path = Path("sourcedocs.zip")
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(".")

    if not CORPUS_DIR.exists():
        raise FileNotFoundError(
            f"Corpus directory not found: {CORPUS_DIR}. Put sourcedocs/ in the repo root "
            "or include sourcedocs.zip."
        )


def load_and_split_documents() -> List[Document]:
    ensure_corpus_dir()
    loader = DirectoryLoader(
        str(CORPUS_DIR),
        glob="*.rst",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        sample_seed=1337,
    )
    raw_docs = loader.load()

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="gpt2", chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    return splitter.split_documents(raw_docs)


def build_vector_store(docs: List[Document]) -> FAISS:
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True, "batch_size": 32},
    )
    return FAISS.from_documents(docs, embeddings)


def build_reranker() -> Optional[Any]:
    if RERANK_TOP_N <= 0 or CrossEncoder is None:
        return None
    try:
        return CrossEncoder(RERANKER_MODEL, device="cpu")
    except Exception:
        return None


def rerank_docs(question: str, docs: List[Document], reranker: Optional[Any]) -> List[Document]:
    if not docs:
        return docs
    if reranker is None:
        return docs[:RERANK_TOP_N] if RERANK_TOP_N > 0 else docs

    try:
        pairs = [(question, doc.page_content) for doc in docs]
        scores = reranker.predict(pairs)
        ranked = [doc for _, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)]
        return ranked[:RERANK_TOP_N]
    except Exception:
        return docs[:RERANK_TOP_N]


def retrieve_docs(vector_store: FAISS, question: str, reranker: Optional[Any]) -> List[Document]:
    if SEARCH_TYPE == "mmr":
        docs = vector_store.max_marginal_relevance_search(
            question, k=K, fetch_k=FETCH_K, lambda_mult=MMR_LAMBDA
        )
    else:
        docs = vector_store.similarity_search(question, k=K)
    return rerank_docs(question, docs, reranker)


def read_input_questions(input_path: Path) -> List[Dict[str, Any]]:
    questions = json.loads(input_path.read_text(encoding="utf-8"))
    if not isinstance(questions, list):
        raise ValueError("Input JSON must be a list of question objects.")
    for i, item in enumerate(questions):
        if not isinstance(item, dict) or "question_id" not in item or "question" not in item:
            raise ValueError(f"Input item {i} must contain question_id and question.")
    return questions


def run_pipeline(input_path: Path, output_path: Path) -> None:
    print("reading questions: ")
    questions = read_input_questions(input_path)
    print("loading documents: ")
    split_docs = load_and_split_documents()
    print("building vector store: ")
    vector_store = build_vector_store(split_docs)
    print("building reranker: ")
    reranker = build_reranker()
    client = OpenAI(api_key=load_api_key(), base_url=TRITON_BASE_URL, max_retries=2)
    print("generating output: ")
    from tqdm import tqdm
    outputs: List[Dict[str, Any]] = []
    for item in tqdm(questions):
        question_id = int(item["question_id"])
        question = str(item["question"])

        retrieved_docs = retrieve_docs(vector_store, question, reranker)
        retrieved_context, included_docs = build_budgeted_context(question, retrieved_docs)
        answer = generate_answer(client, question, retrieved_context)
        sources = unique_sources(included_docs)

        outputs.append(
            {
                "question_id": question_id,
                "answer": answer,
                "retrieved_context": retrieved_context,
                "sources": sources,
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(outputs, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the final deterministic RAG pipeline.")
    parser.add_argument("--input", required=True, help="Input JSON file containing question_id/question.")
    parser.add_argument("--output", required=True, help="Output JSON file to write predictions.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        run_pipeline(Path(args.input), Path(args.output))
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
