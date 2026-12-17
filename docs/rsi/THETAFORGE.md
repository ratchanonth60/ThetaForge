# ThetaForge RSI Example v0.1

**Status — [real CIFAR-10 results available](CIFAR10-2001.md).** The runner adapts mutation scale across two rounds. Its decision rules stay fixed. See the [RSI template](TEMPLATE.md) and [experiment log](../../MEMORY.md).

## 1. Scope

Round `TF-01` starts from the default scale. Three roles operate locally without an external agent service.

| Role | Responsibility |
| --- | --- |
| [Proposer](../../agents/rsi.py) | Select the next pair of scales from the previous decision. |
| [Runner](../../experiments/rsi.py) | Launch isolated validation-only trials, save evidence, and carry the accepted scale forward. |
| [Evaluator](../../agents/rsi.py) | Check diagnostics, compare both parent fingerprints across runs, and apply the acceptance rule. |

- **Target** — Reduce validation cross-entropy for SmallCNN on CIFAR-10.
- **Improvement mechanism** — [Candidate generation](../../evolution/population.py) retains the two best networks and uses a fixed mutation scale throughout each search.
- **Boundaries** — Change only `--mutation-scale` through the CLI. Keep the Theta-200M revision, architecture, data splits, scoring rule, hardware, and budget fixed. Leave code defaults unchanged.

## 2. Feedback across rounds

Smaller perturbations may preserve more of the parents’ performance after crossover. Compare the default scale of 0.05 with half that value, 0.025.

The evaluator applies the criteria in section 3. The proposer follows this table.

| TF-01 decision | TF-02 baseline | TF-02 candidate |
| --- | --- | --- |
| `accept` | 0.025 | 0.0125 |
| `reject` | 0.05 | 0.10 |
| `stop` | Keep 0.05 | Skip TF-02 |

The runner checks each report’s `config.search.mutation_scale` against the proposed value. It records both decisions without changing the project defaults.

## 3. Evaluation plan

### Reproduce the offline check

From the repository root, with PyTorch available, use a fresh output directory.

```bash
PYTHONPATH=. python tests/test_rsi.py runs/rsi-smoke
```

This uses SmallCNN, 16 synthetic images, a differentiable decoder fixture, and one generation with two children per trial. It exercises all four arms and the handoff. Use it to check the workflow only.

### Run with Theta-200M

Follow the [installation instructions](../../README.md#quickstart). Record the code version and use a fresh directory. The command runs the seed 2001 pilot before either round.

```bash
THETA_REVISION=$(python -c 'from huggingface_hub import model_info; print(model_info("weightspacelabs/theta-200M").sha)')
python -m experiments.rsi --theta-revision "${THETA_REVISION:?Set the pinned revision}" \
  --output-dir runs/rsi-cifar10
```

### Compare paired runs

TF-01 uses seeds 2101–2103, baseline first. Every trial uses `--pilot` to keep test data out of selection. Both reconstructed parents must have matching SHA-256 digests across the two runs for each seed. Each report includes all four arms and two Hybrid steps per child.

For each seed, read `latent.validation.loss` from both reports. Calculate Δ as candidate loss minus baseline loss.

- **Stop** if data are missing, scores are nonfinite, parents differ, or any arm reports zero `candidate_evaluations_in_budget`. Restore the last accepted scale or 0.05 if none has passed.
- **Accept** if mean Δ is at most −0.01 and the candidate has lower loss on at least two of three seeds.
- **Reject** all other complete results, including ties.

### Run the second round and track costs

For TF-02, use seeds 2104–2106, the scales from section 2, and the `TF-02` output prefix. Reverse the order of the two runs to reduce order effects. Stop after two rounds.

Each round allocates 3 seeds × 2 scales × 4 arms × 120 seconds = 48 minutes of search, for a maximum of 96 minutes across both rounds. Record parent preparation, diagnostics, and deadline overruns separately. The initial pilot adds eight minutes of search, bringing the total to 104 minutes plus overhead. Confirmation is separate.

### Confirm the selected settings

Lock the scale before the [five-seed comparison](../../README.md#2-confirm-across-five-seeds) on seeds 2002–2006. Pass the selected `--mutation-scale` to every run. Report test metrics only after selection.

The four-arm comparison measures search quality. To measure the benefit of adaptation, run a separate comparison on fresh tasks against a fixed scale of 0.05 with equal total budgets.

## 4. Decision and handoff

Inspect `summary.json` in the output directory. It records the trial paths, paired differences, wins, decisions, elapsed time, and `selected_scale`. If `status` is `stop`, inspect `reason` and the last trial before retrying in a new directory. The last accepted scale is preserved. Only use a completed run for confirmation.

The first offline check produced these results on synthetic data.

| Round | Baseline | Candidate | Mean Δ | Wins | Decision |
| --- | --- | --- | --- | --- | --- |
| TF-01 | 0.05 | 0.025 | +0.00001788 | 0/3 | reject |
| TF-02 | 0.05 | 0.10 | −0.00020194 | 1/3 | reject |

The runner retained 0.05. Record real runs separately in [MEMORY.md](../../MEMORY.md) with commands, seeds, checkpoint revision, budget, and report links.
