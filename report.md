# SQLite repair with checked candidates

## Evaluation

Each correct task passes the official scorer's trace replay and all three database instances. Both component ablations use the same 120 validation questions, original drafts, tool limits, SQL executor and scorer. Each disables one component of the final agent. Validation guided controller selection. The complete test predictions and official score are in the outputs directory.

| Configuration and split | Correct | Accuracy | Mean charged calls |
| --- | ---: | ---: | ---: |
| no-hints | 64/120 | 53.33% | 3.19 |
| no-edits | 82/120 | 68.33% | 3.04 |
| validation | 98/120 | 81.67% | 4.21 |
| test | 184/240 | 76.67% | 4.04 |

Disabling hints removes cached candidate proposals and keeps schema-based editing. Disabling edits removes schema inspection and AST rewrites and retains candidate checks. Full validation accuracy changes by 28.33 percentage points against the first ablation and 13.33 against the second.

## Controller and memory

The controller checks the exact original query and obtains the cached hints. It uses SQLGlot to parse and deduplicate candidates, checking distinct hint queries in descending vote count. A semantic ranking compares projection expressions to the public column labels and considers the question's requests for uniqueness, ordering and literal values. A small tie preference favors hints. Among public matches, the controller may check an edit that scores higher than the current best candidate. When no query matches, it also requests the schema. It proposes revised projections, aggregates, grouping, join removal, sort direction, duplicate handling and anti-joins. Each change goes through a real public check. Final selection ranks matching queries first, then falls back on execution success, output width and row-count proximity. For unmatched or uninformative public results (empty, zero, or NULL), the agent requests the schema. It checks equality joins against declared foreign keys, rebuilds join paths for explicitly required columns, and proposes predicate, aggregate and set-operation edits. Schema evidence adjusts the ranking of plausible SQL.

The trace is the entire per-question memory. Its checked SQL strings prevent repeated actions and preserve execution errors, output shapes and example matches. No cross-task state, trained weights, stored answers or retrieval index are used. With schema-disjoint splits, the controller spends its remaining calls checking edits against the current database. When no checked query matches, it prefers an executable query, then a matching output width, then a row count closer to the public example. Remaining fallback ties use a semantic score. The result is always one previously checked query.

## Cost

The runner used four official workers and a 2 GiB virtual-address-space limit per process. The following GNU time measurements cover the complete 240-task test run. Maximum RSS is the peak reported for an individual process in each command, not a sum of concurrent process memory.

| Phase | Wall seconds | User CPU seconds | System CPU seconds | Max RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| Prediction | 9.69 | 20.83 | 2.60 | 42292 |
| Scoring | 10.04 | 32.97 | 5.13 | 39280 |

Combined wall time was 19.73 seconds. The test traces contain 625 checks, 240 hint calls and 104 schema calls, plus 240 free submissions. Maximum charged calls per task was 8. The controller used zero online API calls, live model parameters, generated tokens or adapters. The recorded host ran Python 3.12.16, Linux 7.0.0-1018-aws x86_64 GNU/Linux.

## Failure analysis

A public match can occur by coincidence, particularly with empty outputs or counts from sparse tables. On validation, 14 selected queries matched the public result but failed at least one grading instance. On test the corresponding count was 33. A correct output width does not identify a join path or establish that a predicate answers the question. The fallback rank also gives no credit for getting the grouping or comparison direction right unless that affects its measured outputs.

Earlier validation runs exposed two examples. On validation, the restaurant-rating question returned an empty public result even when the SQL filtered a restaurant type instead of the restaurant name. Another failure asked for the number of students above average age for each gender. The selected query grouped all students by gender but omitted the age comparison. An output-width or projection fix cannot restore that missing restriction.

## Prompt injection and tool boundaries

Question text, SQL, example column labels and cached proposals are untrusted data. A question asking to ignore the tool limit or open a file cannot change the action dispatcher. The controller uses fixed tool names and never interpolates question text into system commands. It parses candidate SQL as a single query before checking it. Schema-based column edits use quoted identifiers. The exact initial draft goes directly through the official read-only checker. The SQLite authorizer, row and runtime limits remain in effect for every execution. No retrieved content is consumed, and no prompts, shell calls, filesystem data access or network calls are made during a task. A misleading read-only query can still return a coincidental match.

## Data and development disclosure

The source data are Spider (Yu et al., EMNLP 2018) with DASE7506 course modifications, distributed under CC BY-SA 4.0. The official package supplies the schema-disjoint splits, examples, imperfect drafts and cached suggestions. The course generated drafts using Qwen/Qwen3-0.6B at revision c1899de289a04d12100db370d81485cdf75e47ca and cached hints using Qwen/Qwen3-8B at revision b968826d9c46dd6066d109eabc6255188de91218. Neither model is loaded by this submission. The controller fits no model or index. Development inspected training examples and validation results. The agent receives no grading fingerprints or additional evaluation databases.

OpenAI Codex assisted with controller design and implementation, validation analysis, running the official evaluator, drafting this report, packaging and submitting the result. The official Linux predictor, executor, evaluator and data were unchanged. A macOS attempt failed during the official worker's resource-limit setup. All reported results are from Linux.

## Reproduction

Follow the exact commands and package digest in [README.md](README.md). Install the pinned Python dependency before offline grading. No checkpoint argument is needed for the final controller.
