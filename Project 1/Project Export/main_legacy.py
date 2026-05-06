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
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from openai import OpenAI


# -----------------------------
# Fixed final pipeline config
# -----------------------------

CORPUS_DIR = Path(os.environ.get("CORPUS_DIR", "sourcedocs"))
MAX_INPUT_TOKENS = int(os.environ.get("MAX_INPUT_TOKENS", "2000"))

# Chosen from the 8-config notebook search space:
# 2 chunk sizes x 4 retrieval configs.  This final script fixes one config
# because the submitted main.py must be deterministic.
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "128"))
SEARCH_TYPE = os.getenv("SEARCH_TYPE", "similarity_score_threshold")
K = int(os.environ.get("K", "50"))

SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.3"))

# Used only when SEARCH_TYPE == "mmr"
FETCH_K = int(os.environ.get("FETCH_K", "50"))
MMR_LAMBDA = float(os.environ.get("MMR_LAMBDA", "0.25"))

RERANK_TOP_N = int(os.environ.get("RERANK_TOP_N", "3"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")

RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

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
    """Project token count definition: whitespace-separated tokens."""
    return len(text.split())


def trim_to_tokens(text: str, max_tokens: int) -> str:
    """Trim text using whitespace-separated tokens, not a model tokenizer."""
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
    Keep system prompt + user prompt + retrieved context within MAX_INPUT_TOKENS
    Concat prompts and retrieved context, directly trim to 2000 words, consistent to experiment notebook
    PROJECT DEFINES TOKENS USING WHITESPACE SEPARATION INSTEAD OF TOKENIZER TOKENS
    """
    empty_prompt = build_user_prompt(question, "")
    used = count_tokens(INSTRUCTIONS) + count_tokens(empty_prompt)

    # Small safety buffer for formatting/newlines/prompt wrapping.
    remaining = MAX_INPUT_TOKENS - used - 50

    return trim_to_tokens(context, remaining)


# -----------------------------
# Source / line-span helpers
# -----------------------------

def normalize_source_name(path: str) -> str:
    # Handles uploaded names like configs(1).rst or ragspecs(2).rst.
    name = os.path.basename(path)
    return re.sub(r"\(\d+\)(?=\.rst$)", "", name)


def read_source_file(path: str) -> str:
    return Path(path).read_text(encoding="utf-8", errors="ignore")


def doc_to_source_evidence(doc: Document) -> Dict[str, Any]:
    """Recover an approximate source line span for a retrieved LangChain Document."""
    source_path = doc.metadata.get("source", "")
    file_name = normalize_source_name(source_path)
    content = doc.page_content.strip()

    # fallbacks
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


def docs_to_source_evidence(docs: List[Document]) -> List[Dict[str, Any]]:
    evidence = []
    seen = set()

    for doc in docs:
        item = doc_to_source_evidence(doc)
        key = (item["file"], item["lines"][0], item["lines"][1])

        if key not in seen:
            seen.add(key)
            evidence.append(item)

    return evidence


def document_template_fn(doc: Document) -> str:
    file = os.path.basename(doc.metadata.get("source", ""))
    content = doc.page_content
    return f"{file}: {content}\n"


def serialize_documents(all_context: List[List[Document]]) -> List[str]:
    return ["".join(document_template_fn(doc) for doc in docs) for docs in all_context]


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

    # Use the regular recursive character splitter so this script does not depend on
    # any model tokenizer. The 2,000-token budget is enforced separately with
    # whitespace-based counting, matching the instructor clarification.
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


def build_reranker() -> Optional[CrossEncoderReranker]:
    if RERANK_TOP_N <= 0:
        return None
    try:
        return CrossEncoderReranker(
            model_name=RERANKER_MODEL, top_n=RERANK_TOP_N, model_kwargs={"device": "cpu"}
        )
    except Exception:
        return None


def rerank_docs(question: str, docs: List[Document], reranker: Optional[CrossEncoderReranker]) -> List[Document]:
    if not docs:
        return docs
    if reranker is None:
        return docs[:RERANK_TOP_N] if RERANK_TOP_N > 0 else docs

    try:
        return reranker.compress_documents(docs, question)
    except Exception:
        return docs[:RERANK_TOP_N]


def retrieve_docs(vector_store: FAISS, question: str, reranker: Optional[Any]) -> List[Document]:
    if SEARCH_TYPE == "mmr":
        docs = vector_store.max_marginal_relevance_search(
            question, k=K, fetch_k=FETCH_K, lambda_mult=MMR_LAMBDA
        )
    elif SEARCH_TYPE == "similarity_score_threshold":
        print("using similarity score threshold")
        # Aligns with notebook search_cfg similarity_score_threshold (k + score_threshold).
        pairs = vector_store.similarity_search_with_relevance_scores(
            question, k=K, score_threshold=SCORE_THRESHOLD
        )
        docs = [doc for doc, _ in pairs]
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

        raw_serialized_context = "".join(
            document_template_fn(doc) for doc in retrieved_docs
        )
        serialized_context = fit_context_to_budget(question, raw_serialized_context)

        answer = generate_answer(client, question, serialized_context)
        sources = docs_to_source_evidence(retrieved_docs)

        outputs.append(
            {
                "question_id": question_id,
                "answer": answer,
                "retrieved_context": serialized_context,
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
