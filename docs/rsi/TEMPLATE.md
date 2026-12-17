# Recursive Self-Improvement (RSI) Template v0.1

Copy this file once per round. Complete sections 1–3 before running the experiment. Fill in section 4 even if the run fails. Use `pending` for missing information and keep earlier records for review.

## 1. Scope

| Field | What to record |
| --- | --- |
| Project and round | Project name, round ID, and a link to the previous round or `root` |
| Responsibility | Who runs the experiment, who approves changes, and what each can authorize |
| Target | The output to improve and who benefits |
| Improvement mechanism | How the system currently improves the output, its version, and where to restore it from |
| Boundaries | What may change and what stays fixed, including the evaluator, data, permissions, and budget |

## 2. Feedback across rounds

- **Evidence** — Link to a previous result or a reproducible observation.
- **Hypothesis** — If we change [mechanism], we expect [metric] to [increase or decrease] because [reason].
- **Proposal rule** — Specify who or what reads the feedback, how it determines the next change, and which limits apply.
- **Handoff** — Specify what state to save after acceptance or rejection and how the next round loads it.

If only the winning output carries forward, report an improvement to the output. To claim recursive self-improvement, show how the system used feedback to change its own improvement mechanism and how a later round used that change. Identify any steps performed by people.

## 3. Evaluation plan

| Field | Decide before seeing results |
| --- | --- |
| Baseline and candidate | Identify both versions, their common starting point, and the intended difference. |
| Reproduction | Record commands, code and data versions, environment, and seeds or tasks. |
| Budget | Set the allowance per version, shared costs, total limit, and maximum rounds. |
| Measurement | Define the metric, units, preferred direction, aggregation rule, and number of paired trials. |
| Acceptance | Set the minimum gain, allowable regressions, and rules for ties and missing data. |
| Confirmation | Reserve independent tasks until the version is locked. Define how to compare against the original mechanism held fixed. |
| Stopping and recovery | List stop conditions, who can halt the run, and how to restore the previous version. |

Keep confirmation data separate from tuning data. Never use confirmation results to select a version. To measure the value of learning across rounds, give the adaptive and fixed approaches equal total budgets. Count the cost of rejected trials.

## 4. Decision and handoff

| Seed or task | Baseline | Candidate | Candidate − baseline | Actual cost of each | Evidence |
| --- | --- | --- | --- | --- | --- |
| [ID] | [value] | [value] | [difference] | [costs] | [report link] |

- **Results and limitations** — Report the aggregate, variation across trials, errors, and which criteria passed or failed.
- **Decision** — Choose `pending`, `accept`, `reject`, or `stop`. Record the decision maker, timestamp, and supporting evidence.
- **Next round** — Record the selected version, changed values, remaining budget, and a link to the next round showing what it used.
