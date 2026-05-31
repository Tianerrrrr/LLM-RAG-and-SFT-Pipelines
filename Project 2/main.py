"""
main.py -- Schema linking inference for Project 2 (exp5.2 champion).

Pipeline: fine-tuned SLM generates SQL -> sql_to_schema_links extracts schema_links.

    python3 main.py --input validation_input.json --output preds.json
"""
import argparse
import json
import os
import re

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from sql_to_schema_links import extract_schema_links, load_schema

SYSTEM_PROMPT = """You are an expert Text-to-SQL assistant for Microsoft SQL Server (T-SQL).

Your job: given a natural-language question and a database schema, write ONE correct SQL query that answers the question.

Downstream, schema_links (which tables/columns the query uses) are extracted from your SQL automatically—so write SQL that explicitly references every table and column you need.

Rules:
1. Output ONLY the SQL statement. No markdown, no code fences, no explanation, no comments.
2. Use ONLY table and column names that appear in the provided schema. Do not invent identifiers.
3. Match the schema's identifier spelling and casing exactly (e.g. INJURY, tbl_Stations).
4. Use T-SQL syntax as in the training data: SELECT ... FROM ... [JOIN ...] [WHERE ...] [GROUP BY ...] [ORDER BY ...].
5. Include every table needed in FROM or JOIN. For multi-table questions, join on keys when the schema implies relationships.
6. List every column you filter, group by, order by, or return (except bare COUNT(*) / SELECT * wildcards—still include the FROM table).
7. When the same column name exists in multiple tables, qualify with table name or alias (e.g. T.CASEID).
8. Prefer readable SQL over unnecessary subqueries; keep aliases short if used.

Do not output schema_links JSON—only SQL."""

MAX_INPUT_LENGTH = 8192
MAX_NEW_TOKENS = 256


def serialize_schema(schemas_dir, db_id):
    fname = db_id.replace(" ", "_").replace("/", "_") + ".json"
    with open(os.path.join(schemas_dir, fname)) as f:
        s = json.load(f)
    table_names = s["table_names_original"]
    column_names = s["column_names_original"]
    column_types = s.get("column_types", ["text"] * len(column_names))
    schema = {t: [] for t in table_names}
    for (tidx, cname), ctype in zip(column_names, column_types):
        if tidx == -1:
            continue
        col_type = (ctype or "text").lower()
        schema[table_names[tidx]].append(f"{cname} ({col_type})")
    return "\n".join(
        f"{table_name}: {', '.join(cols)}" for table_name, cols in schema.items()
    )


def build_messages(question, db_id, schemas_dir):
    serialized_schema = serialize_schema(schemas_dir, db_id)
    user_content = (
        f"Question: {question}\n\n"
        f"Database: {db_id}\n\n"
        f"Schema (tables, columns, and types):\n{serialized_schema}\n\n"
        f"SQL:"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def extract_sql_text(text):
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""
    s = re.sub(r"<\s*think[^>]*>[\s\S]*?<\s*/\s*think\s*>", "", s, flags=re.IGNORECASE).strip()
    fence = re.search(r"```(?:sql)?\s*([\s\S]*?)```", s, re.IGNORECASE)
    if fence:
        s = fence.group(1).strip()
    if s.lower().startswith("sql:"):
        s = s[4:].strip()
    return s.strip().rstrip(";")


def sql_output_to_schema_links(text, db_id, schemas_dir):
    sql = extract_sql_text(text)
    if not sql:
        return {}
    schema = load_schema(schemas_dir, db_id)
    links, _err = extract_schema_links(sql, schema, dialect="tsql")
    return links if links is not None else {}


def load_model(adapter_dir):
    with open(os.path.join(adapter_dir, "adapter_config.json")) as f:
        base_name = json.load(f)["base_model_name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_name,
        device_map="auto",
        torch_dtype="auto",
        use_cache=True,
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_sql_batch(model, tokenizer, items, schemas_dir):
    prompt_texts = []
    for item in items:
        messages = build_messages(item["question"], item["db_id"], schemas_dir)
        try:
            pt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            pt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        prompt_texts.append(pt)

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        inputs = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_LENGTH,
        )
    finally:
        tokenizer.padding_side = prev_side

    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        repetition_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id,
    )
    return [
        tokenizer.decode(outputs[i, prompt_len:], skip_special_tokens=True)
        for i in range(len(items))
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--schemas_dir", default="./schemas")
    ap.add_argument("--adapter_path", default="./adapter")
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    schemas_dir = os.path.abspath(args.schemas_dir)
    adapter_dir = os.path.abspath(args.adapter_path)

    with open(args.input) as f:
        items = json.load(f)

    model, tokenizer = load_model(adapter_dir)
    preds = []
    batch_size = max(1, args.batch_size)
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        outputs = generate_sql_batch(model, tokenizer, batch, schemas_dir)
        for item, raw in zip(batch, outputs):
            links = sql_output_to_schema_links(raw, item["db_id"], schemas_dir)
            preds.append({"question_id": item["question_id"], "schema_links": links})

    with open(args.output, "w") as f:
        json.dump(preds, f, indent=2)
    print(f"Wrote {len(preds)} predictions to {args.output}")


if __name__ == "__main__":
    main()
