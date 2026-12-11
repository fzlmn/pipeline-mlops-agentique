# Contracts: how the agents hand work to each other

These files are the agreement between Aya's agents and Fatima Zahra's orchestrator, quality gate and release. As long as both sides respect them, each of us can code separately and the parts fit together. **If you need to change a field name or format, tell the other person the same day.**

| File | What it shows |
| --- | --- |
| `pipeline_state.example.json` | The whole shared state after one run (produced by `scripts/try_contracts.py` with the fake agents) |
| `qa_report.example.json` | The exact format Agent QA must return under `qa_report` |
| `gate_decision.example.json` | What the quality gate writes under `gate_decision` |
| `../quality_gate/policy.yaml` | The declarative rules the gate applies to the QA report |
| `../dataset.yaml` | Dataset settings: target column, sensitive column, expected columns, seed |

## The four rules every agent follows

1. **One function:** each agent file exposes `run(state: dict) -> dict`.
2. **Return only your own keys.** The orchestrator merges them into the shared state. Never modify or return another agent's keys: the orchestrator checks it, and an agent that returns a key it doesn't own stops the run.
3. **Explain your choices.** Return a list under `"decisions"`, built with `decision(agent, what, why)` from `agents/common.py`. The orchestrator appends them to one log, which the IHM shows. This is the statement's "traceability of each decision".
4. **Fail loudly.** If the agent cannot do its job, `raise AgentError("clear message")`. The pipeline stops and notifies. A model that fails a quality check is *not* an error: Agent QA reports it and the quality gate decides.
5. **Use your own accounts.** For MinIO, use `s3_client("<agent>")`. For MLflow, call `use_mlflow_account("<agent>")` at the start of `run()`, before any `mlflow.*` call. Both come from `agents/common.py`. Each account can only do its agent's job, so a call that worked with the admin login can fail with your agent's account: that is the security rule working, not a bug.

| Agent | MinIO | MLflow (experiment `adult-income`, model `adult-income-classifier`) |
| --- | --- | --- |
| Data | read `raw-data`, write `processed-data` | no account |
| Training | read `processed-data` | log runs, register model versions, set alias `staging` |
| QA | read `processed-data` | read only: load models, read runs |
| Release | read `mlflow-artifacts`, write `mlflow-artifacts/release-reports/` | download models, set alias `production` |

## Keys in the shared state, in order

| Key | Written by | Content |
| --- | --- | --- |
| `run_id`, `trigger` | Orchestrator | Run id; the raw file that started the run: `{"bucket": "raw-data", "key": "..."}` |
| `started_at`, `finished_at` | Orchestrator | When the run started and ended (UTC) |
| `error` | Orchestrator | Only when a run failed: `agent`, `message`, `at` |
| `processed_uri` | Agent Data | `s3://processed-data/<dataset name>/<first 12 chars of hash>/data.parquet` |
| `dataset_hash` | Agent Data | `"sha256:"` + 64 hex characters, computed on the clean Parquet file |
| `row_count` | Agent Data | Rows after cleaning |
| `data_report` | Agent Data | `rows_in`, `rows_out`, `missing_values` per column, `duplicates_removed`, `anomalies_removed`, `validation` (`success`, `checks_passed`, `checks_failed`) |
| `mlflow_run_id` | Agent Training | Id of the MLflow run |
| `model_name` | Agent Training | `model_name` from `dataset.yaml` |
| `model_version` | Agent Training | Registry version as a string, e.g. `"3"`; this version gets the alias `staging` |
| `model_uri` | Agent Training | `models:/<model_name>/<model_version>` |
| `metrics` | Agent Training | At least `accuracy` and `f1` on the test split |
| `qa_report` | Agent QA | Format of `qa_report.example.json` |
| `gate_decision` | Quality gate | `decision` is `pass` or `reject`, plus `failed_rules`, `warnings`, `checked_rules` |
| `approval` | IHM (human) | `approved` (true/false), `by`, `at`, `comment` |
| `release` | Agent Release | `image`, `deployment`, `status`, `rolled_back`, `report_uri` |
| `decisions` | Every agent | The ordered log of decisions |
| `status` | Orchestrator | `running`, `waiting_approval`, `rejected`, `failed` or `succeeded` |

## Model registry metadata (required by the statement)

Agent Training must set these MLflow tags on its run, so every model records its dataset, code, metrics and author:

- `dataset_hash` and `processed_uri`, from the state
- `git_commit` and `author`, from `run_metadata()` in `agents/common.py`

The metrics are logged with `mlflow.log_metric`.

Agent Training also saves these four values and the metrics as `metadata.json` with `mlflow.log_dict(...)`. MLflow stores that file in the `mlflow-artifacts` bucket, so the metadata is in MinIO as the statement asks. Tags alone stay in MLflow's own database.

## QA report: field notes

- `production` and `accuracy_delta_vs_production` are `null` on the first run, when no model has the alias `production` yet. The gate then skips the comparison rule.
- `drift.drift_share` is the share of columns Evidently flags as drifted (0 to 1).
- `fairness.demographic_parity_difference` is computed on `sensitive_column` from `dataset.yaml`.
- `tests.failed` counts failed pytest tests; `failed_names` lists them.
