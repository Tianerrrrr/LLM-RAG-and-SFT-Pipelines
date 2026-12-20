# Schema Linking with Supervised Fine-Tuning

Given a natural-language question and a database schema, predict the tables and columns the underlying SQL would reference, as JSON:

```json
{"TableName1": ["Col1", "Col2"], "TableName2": ["Col3"]}
```

**Approach:** a LoRA adapter on `Qwen/Qwen3-0.6B` generates SQL with greedy decoding; `sql_to_schema_links.py` then parses the SQL and deterministically extracts the table- and column-level schema links. Full write-up: [Project 2 report](../reports/Project2_Schema_Linking_SFT_Report.pdf).

## Files

| Path | What it is |
| --- | --- |
| `main.py` | Inference: loads the adapter, generates SQL, writes schema-link predictions |
| `adapter/` | Final LoRA adapter (r = 32, α = 64, q/k/v/o projections, 3 epochs) |
| `sql_to_schema_links.py` | SQL → schema-link converter |
| `eval.py` | Table- and column-level precision / recall / F1 scorer |
| `experiment*.ipynb` | Training notebooks for each experiment stage |
| `logs/` | Training logs for every run |
| `train.json`, `validation*.json`, `schemas/` | SNAILS data: 301 training and 101 validation questions over 17 databases |
| `preds.json` | Predictions of the final model on the validation set |

## Run

```bash
python3 main.py --input validation_input.json --output preds.json
python3 eval.py --predictions preds.json --gold validation_gold_schema_links.json \
  --schemas_dir schemas --questions_input validation_input.json
```
