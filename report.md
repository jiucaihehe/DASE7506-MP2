# SQLite repair with checked candidates

## Evaluation

Each correct task passes the official scorer's trace replay and all three database instances. Both component ablations use the same 120 validation questions, original drafts, tool limits, SQL executor and scorer. Each disables one component of the final agent. Validation guided controller selection. The complete test predictions and official score are in the outputs directory.

| Configuration and split | Correct | Accuracy | Mean charged calls |
| --- | ---: | ---: | ---: |
| no-hints | 56/120 | 46.67% | 2.68 |
| no-edits | 83/120 | 69.17% | 3.08 |
| validation | 93/120 | 77.50% | 3.83 |
| test | 177/240 | 73.75% | 3.76 |

Disabling hints removes cached candidate proposals and keeps schema-based editing. Disabling edits removes schema inspection and AST rewrites and retains candidate checks. Full validation accuracy changes by 30.83 percentage points against the first ablation and 8.33 against the second.

## Controller and memory

Each episode checks the byte-for-byte original SQL first. The controller then obtains the four course-supplied cached hints. It deduplicates them, checks parsable suggestions in descending vote count, and prefers the first public match in hint-list order over a coincidentally matching draft. It falls back to a checked original when appropriate. This design raised validation performance from 77/120 for the earlier controller (which accepted the first matching draft and used simpler projections) to 93/120. This comparison changes multiple features; the two single-component ablations above isolate the hint and edit stages.

If no candidate matches, the controller requests the schema. SQLGlot edits the strongest checked query first. The editor aligns projections with public column labels, recognizes five common aggregates and their DISTINCT arguments, and can introduce a missing table through one unambiguous foreign-key edge. It also proposes grouping non-aggregate outputs, toggling DISTINCT, reversing sort direction and counting rows for count questions. Each proposed edit must pass through the official checker before selection. The initial candidates and schema edits share the same eight-call budget.

The trace is the entire per-question memory. Its checked SQL strings prevent repeated actions and preserve execution errors, output shapes and example matches. No cross-task state, trained weights, stored answers or retrieval index are used. With schema-disjoint splits, the controller spends its remaining calls checking edits against the current database. When no checked query matches, it prefers an executable query, then a matching output width, then a row count closer to the public example. Ties retain check order. The result is always one previously checked query.

## Cost

The runner used four official workers and a 2 GiB virtual-address-space limit per process. The following GNU time measurements cover the complete 240-task test run. Maximum RSS is the peak reported for an individual process in each command, not a sum of concurrent process memory.

| Phase | Wall seconds | User CPU seconds | System CPU seconds | Max RSS KiB |
| --- | ---: | ---: | ---: | ---: |
| Prediction | 8.15 | 22.92 | 5.28 | 39724 |
| Scoring | 16.24 | 48.61 | 11.53 | 38048 |

Combined wall time was 24.39 seconds. The test traces contain 614 checks, 240 hint calls and 48 schema calls, plus 240 free submissions. Maximum charged calls per task was 8. The controller used zero online API calls, live model parameters, generated tokens or adapters. The recorded host ran Python 3.12.16, Linux 7.0.0-1020-azure x86_64 GNU/Linux.

## Failure analysis

A public match can occur by coincidence, particularly with empty outputs or counts from sparse tables. On validation, 13 selected queries matched the public result but failed at least one grading instance. On test the corresponding count was 32. A correct output width does not identify a join path or establish that a predicate answers the question. The fallback rank also gives no credit for getting the grouping or comparison direction right unless that affects its measured outputs.

Two validation failures illustrate different limits. For the headquarters question, the SQL counted employment rows by company ID. The question required grouping companies by headquarters. No tested projection edit fixed the grouping, and the final query failed all three instances. For the journal committee question, the agent returned distinct editor names for journals with sales over 3,000. This passed the public case and one additional case but failed the third. DISTINCT can discard legitimate repeated names when a join produces multiple qualifying rows; this is a plausible cause, not established by the scorer's pass/fail bits alone.

## Prompt injection and tool boundaries

Question text, SQL, example column labels and cached proposals are untrusted data. A question asking to ignore the tool limit or open a file cannot change the action dispatcher. The controller uses fixed tool names and never interpolates question text into system commands. It parses candidate SQL as a single query before checking it. Schema-based column edits use quoted identifiers. The exact initial draft goes directly through the official read-only checker. The SQLite authorizer, row and runtime limits remain in effect for every execution. No retrieved content is consumed, and no prompts, shell calls, filesystem data access or network calls are made during a task. A misleading read-only query can still return a coincidental match.

## Data and development disclosure

The source data are Spider (Yu et al., EMNLP 2018) with DASE7506 course modifications, distributed under CC BY-SA 4.0. The official package supplies the schema-disjoint splits, examples, imperfect drafts and cached suggestions. The course generated drafts using Qwen/Qwen3-0.6B at revision c1899de289a04d12100db370d81485cdf75e47ca and cached hints using Qwen/Qwen3-8B at revision b968826d9c46dd6066d109eabc6255188de91218. Neither model is loaded by this submission. The controller fits no model or index. Development inspected training examples and validation results. The agent receives no grading fingerprints or additional evaluation databases.

OpenAI Codex assisted with controller design and implementation, validation analysis, running the official evaluator, drafting this report, packaging and submitting the result. The official Linux predictor, executor, evaluator and data were unchanged. A macOS attempt failed during the official worker's resource-limit setup. All reported results are from Linux.

## Reproduction

Follow the exact commands and package digest in [README.md](README.md). Install the pinned Python dependency before offline grading. No checkpoint argument is needed for the final controller.
