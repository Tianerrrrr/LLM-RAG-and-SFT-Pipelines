# %%
# 4/30 7pm
#import getpass
#TRITON_API_KEY = getpass.getpass("Enter your Triton API key: ")

# %%
# UPDATED
import os, getpass
import argparse

# Prefer environment variables so the notebook can run non-interactively.

TRITON_BASE_URL = os.environ.get("TRITON_BASE_URL", "https://tritonai-api.ucsd.edu")
GENERATOR_MODEL = os.environ.get("GENERATOR_MODEL", "api-mistral-small-3.2-2506")
# JUDGE_MODEL = os.environ.get("JUDGE_MODEL", GENERATOR_MODEL)
# os.environ["JUDGE_MODEL"] = JUDGE_MODEL
# os.environ["JUDGE_BASE_URL"] = os.environ.get("JUDGE_BASE_URL", TRITON_BASE_URL)

CORPUS_DIR = os.environ.get("CORPUS_DIR", "sourcedocs/")
APIKEY_DIR = os.environ.get("APIKEY_DIR", os.path.expanduser("~/api-key.txt"))
VALIDATION_SET_PATH = os.environ.get("VALIDATION_SET_PATH", "./validation-set-golden-qa-pairs.json")
MAX_INPUT_TOKENS = int(os.environ.get("MAX_INPUT_TOKENS", "2000"))

# Allow overriding input/output paths from CLI while keeping current defaults.
# parse_known_args() keeps this runnable in notebook-style contexts that inject extra argv.
_parser = argparse.ArgumentParser()
_parser.add_argument("--input", default=VALIDATION_SET_PATH, help="Path to validation set JSON.")
_parser.add_argument("--output", default="rag-result-main.json", help="Path to write rag results JSON.")
_parser.add_argument("--apikey-dir", default=APIKEY_DIR)
_parser.add_argument("--corpus-dir", default=CORPUS_DIR)
_parser.add_argument("--generation-model", default=GENERATOR_MODEL)
_args, _unknown = _parser.parse_known_args()
validation_set_path = _args.input
rag_results_path = _args.output

# first line of apikey.txt
TRITON_API_KEY = open(_args.apikey_dir, "r").readlines()[0].strip()

# %%
# import libraries
from rapidfireai.automl import (
    List,
    RFLangChainRagSpec,
    RFOpenAIAPIModelConfig,
    RFPromptManager,
    RFGridSearch,
)
###################### Import before Experiment
# from Discussion.rapidfireai_datahub_compat import (
#     patch_rapidfireai_for_datahub
# )
# print(patch_rapidfireai_for_datahub())
######################
from rapidfireai import Experiment

import re, json, os
from typing import List as listtype, Dict, Any

from Metrics.project1_eval import to_spans

# %%
from datasets import Dataset
import pandas as pd

# Collect per-question RAG outputs in the same schema as rag-result.json
RAG_RESULTS: list[dict] = []

dataset_pd = pd.read_json(validation_set_path)
dataset_hf = Dataset.from_pandas(dataset_pd)
print(dataset_hf)
print("----------------------")
print(dataset_hf[0])
print("----------------------")
print(dataset_pd.head())

# %%
from rapidfireai import Experiment
experiment = Experiment(experiment_name="main-pipeline", mode="evals")

# %%
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings
from typing import Dict

def document_template_fn(doc: Document) -> str:
    file = os.path.basename(doc.metadata["source"])
    content = doc.page_content
    return f"{file}: {content}\n"

batch_size = 32
rag_cpu = RFLangChainRagSpec(
    document_loader = DirectoryLoader(
        path=_args.corpus_dir,
        glob="*.rst",
        loader_cls=TextLoader,
        loader_kwargs={
            "encoding": "utf-8"
        },
        sample_seed=1337,
    ),
    text_splitter=List([
    # RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    #     encoding_name="gpt2", chunk_size=384, chunk_overlap=0
    # ),
    # RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    #     encoding_name="gpt2", chunk_size=384, chunk_overlap=32
    # ),
    # RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    #     encoding_name="gpt2", chunk_size=512, chunk_overlap=32
    # ),
    RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="gpt2", chunk_size=512, chunk_overlap=128
    ),
    ]),
    embedding_cfg=List([
        # {
        #     "class": HuggingFaceEmbeddings,
        #     "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        #     "model_kwargs": {"device": "cpu"},
        #     "encode_kwargs": {"normalize_embeddings": True, "batch_size": batch_size},
        # },
        {
            "class": HuggingFaceEmbeddings,
            "model_name": "BAAI/bge-base-en-v1.5",
            "model_kwargs": {"device": "cpu"},
            "encode_kwargs": {"normalize_embeddings": True, "batch_size": batch_size},
        },
    ]),
    vector_store_cfg={
        
    },
    search_cfg=List([
        # {"type": "similarity", "k": 5},
        # {"type": "similarity", "k": 10},
        # {"type": "similarity", "k": 15},
        # {"type": "mmr", "k": 5, "fetch_k": 50, "lambda_mult": 0.25}, # more diverse
        # {"type": "mmr", "k": 5, "fetch_k": 20, "lambda_mult": 0.5},
        # {"type": "mmr", "k": 5, "fetch_k": 10, "lambda_mult": 0.75}, # less diverse
        # {"type": "similarity_score_threshold", "k": 20, "score_threshold": 0.3},
        {"type": "similarity_score_threshold", "k": 50, "score_threshold": 0.3},
        # {"type": "similarity_score_threshold", "k": 100, "score_threshold": 0.3},
    ]),
  
    reranker_cfg=List([
        # {
        #     "class": CrossEncoderReranker,
        #     "model_name": "cross-encoder/ms-marco-MiniLM-L6-v2",
        #     "model_kwargs": {"device": "cpu"},
        #     "top_n": 5,
        # },
        # {
        #     "class": CrossEncoderReranker,
        #     "model_name": "cross-encoder/ms-marco-MiniLM-L12-v2",
        #     "model_kwargs": {"device": "cpu"},
        #     "top_n": 3,
        # },
        # {
        #     "class": CrossEncoderReranker,
        #     "model_name": "BAAI/bge-reranker-base",
        #     "model_kwargs": {"device": "cpu"},
        #     "top_n": 3,
        # },
        {
            "class": CrossEncoderReranker,
            "model_name": "BAAI/bge-reranker-v2-m3",
            "model_kwargs": {"device": "cpu"},
            "top_n": 3,
        },
    ]),
    enable_gpu_search=False,
    document_template=document_template_fn
)

# %%
# Data Processing and Postprocessing Functions

# UPDATED
# system prompt, 2000-token budget, retrieved_spans
import os
import re
from typing import Dict
from pathlib import Path
from utils import read_source_file

INSTRUCTIONS = """You are a careful technical-documentation QA assistant.
Answer the user's question using only the provided RapidFire AI documentation context.
If the context does not contain enough evidence, say that the provided context is insufficient.
Do not invent APIs, parameters, or behavior. Keep the answer concise and directly grounded in the context.
"""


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

    
def openai_sample_preprocess_fn(
    batch: Dict[str, listtype], rag: RFLangChainRagSpec, prompt_manager: RFPromptManager
) -> Dict[str, listtype]:
    """Function to prepare the final inputs given to the generator model."""
    all_context = rag.get_context(batch_queries=batch["question"], serialize=False)

    retrieved_documents = [
        [normalize_source_name(doc.metadata.get("source", "")) for doc in docs]
        for docs in all_context
    ]

    raw_serialized_context = rag.serialize_documents(all_context)

    serialized_context = [
        fit_context_to_budget(question, context)
        for question, context in zip(batch["question"], raw_serialized_context)
    ]

    retrieved_source_evidence = [
        docs_to_source_evidence(docs)
        for docs in all_context
    ]

    batch["serialized_context"] = serialized_context
    batch["retrieved_source_evidence"] = retrieved_source_evidence
    batch["question_id"] = [
        int(question_id)
        for question_id in batch["question_id"]
    ]

    return {
        "prompts": [
            [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": build_user_prompt(question, context)},
            ]
            for question, context in zip(batch["question"], serialized_context)
        ],
        "retrieved_documents": retrieved_documents,
        **batch,
    }

def extract_solution(answer):

    # The generation itself is the whole answer
    return answer

def sample_postprocess_fn(
    batch: Dict[str, listtype]
) -> Dict[str, listtype]:

    # nothing to postprocess
    return batch

# %%
def sample_compute_metrics_fn(batch: Dict[str, listtype]) -> Dict[str, Dict[str, Any]]:
    # Minimal metrics
    return {
        "Total": {"value": len(batch.get("question", []))},
        # "Batch": {"value": 1, "batch": record},
    }


def sample_accumulate_metrics_fn(aggregated: Dict[str, listtype]) -> Dict[str, Dict[str, Any]]:
    # Minimal aggregation: sum totals across batches.
    totals = [m.get("value", 0) for m in aggregated.get("Total", [])]
    return {"Total": {"value": sum(totals)}}


# %%
# 2 generator configs with different sizes of generator models and different reasoning levels
openai_config = RFOpenAIAPIModelConfig(
    client_config={
    "api_key": TRITON_API_KEY,
    "base_url": TRITON_BASE_URL,
    "max_retries": 2,
    },

    # UPDATED
    model_config={
        "model": _args.generation_model,
        "max_completion_tokens": 512,
        "temperature": 0.0,
    },
    
    rpm_limit=120, # Request per minute (RPM) needs to be set based on your account tier and the specific model used
    tpm_limit=1_000_000, # Token per minute (TPM) needs to be set based on your account tier and the specific model used
    rag=rag_cpu,
    prompt_manager=None,
)


config_set = List([{
        "openai_config": openai_config,
        "batch_size": batch_size,
        "preprocess_fn": openai_sample_preprocess_fn,
        "postprocess_fn": sample_postprocess_fn,
        "compute_metrics_fn": sample_compute_metrics_fn,
        "accumulate_metrics_fn": sample_accumulate_metrics_fn,
        "online_strategy_kwargs": {
            "strategy_name": "normal",
            "confidence_level": 0.95,
            "use_fpc": True,
        },
    },
])

# %%
# Simple grid search across all sets of config knob values = 4 combinations in total
config_group = RFGridSearch(config_set)

# %%

results = experiment.run_evals(
    config_group=config_group,
    dataset=dataset_hf,
    num_shards=4,
    seed=42,
)

# extract batch from results
batch = results[1][0]
if "generated_text" in batch:
    for i in range(len(batch.get("question_id", []))):
        record = {
            "question_id": int(batch["question_id"][i]),
            "answer": batch["generated_text"][i],
            "retrieved_context": batch["serialized_context"][i],
            "sources": batch["retrieved_source_evidence"][i],
        }
        RAG_RESULTS.append(record)

# save extracted dicts to json
with open(rag_results_path, "w", encoding="utf-8") as f:
    json.dump(RAG_RESULTS, f, ensure_ascii=False, indent=2)

# %%
# Convert results dict to DataFrame
# results_df = pd.DataFrame([
#     {k: v['value'] if isinstance(v, dict) and 'value' in v else v for k, v in {**metrics_dict, 'run_id': run_id}.items()}
#     for run_id, (_, metrics_dict) in results.items()
# ])

# results_df

# %%
experiment.end()
# print("enter breakpoint")
# import pdb; pdb.set_trace()
# %%
# # Get the experiment-specific log file
# log_file = experiment.get_log_file_path()

# print(f"📄 Log File: {log_file}")
# print()

# if log_file.exists():
#     print("=" * 80)
#     print(f"Last 30 lines of {log_file.name}:")
#     print("=" * 80)
#     with open(log_file, 'r', encoding='utf-8') as f:
#         lines = f.readlines()
#         for line in lines[-30:]:
#             print(line.rstrip())
#     !cp -r ~/rapidfireai/logs ~/CSE234-Group-Project-Repository/Project\ 1/Project\ Export/
# else:
#     print(f"❌ Log file not found: {log_file}")

# %%



