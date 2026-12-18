# ThetaForge project memory

## Objective

Measure reconstruction fidelity on a small CNN. Then test whether latent evolution finds better CNNs under the same measured wall-clock budget as evolution in weight space.

## Decisions

- Use Theta-200M and the SmallCNN parameter names and shapes from the official CIFAR-10 demo so the checkpoint can resolve conditioning by architecture. Recheck LAPE coverage when changing the architecture. [Upstream training notebook](https://github.com/weightspacelabs/theta/blob/7953fb4206bb00522661e397c56a4da22c9bd74d/notebooks/train.ipynb)
- Fork both parents from one trained CNN and continue them with distinct shuffle seeds to keep corresponding filters aligned. Both search arms start from the same reconstructed networks. Retain untouched parent results for comparison.
- Rank by validation cross-entropy. Report test accuracy and loss after selection. Fixed generations match evaluation counts. A wall-clock limit includes proposals, optimizer steps, decoding and validation. The report also includes shared training and reconstruction time.
- Hybrid evolves latents and polishes children with AdamW on training batches through the frozen Theta decoder. The weight AdamW control continues both reconstructed parents and alternates validation snapshots. Both gradient arms use the same minibatch sequence for a seed.
- Use the original project layout. `train.py` is the main entry point, `experiments/run.py` coordinates the benchmark, `agents/` contains runtime architecture and evaluation code, and `dashboard/index.html` reads run reports. Keep the `thetaforge` command and package imports compatible.
- Use seed 2001 for the CIFAR-10 pilot with train and validation data. Check both crossover endpoints with the search decoder, measure relative weight L2 for eight mutation-only children in each space, and check one latent AdamW step. Use fresh seeds 2002–2006 for the held-out comparison with 120 seconds per arm and two Hybrid steps per child. Follow the [paired run commands](README.md#paired-cifar-10-benchmark).
- The [RSI runner](docs/rsi/THETAFORGE.md) tunes mutation scale for two validation-only rounds before separate confirmation. The policy is fixed. Both reconstructed parent SHA-256 fingerprints must match within each seed pair.

## Verified state

- The upstream repository documents the pipeline API and public checkpoint. Its training notebook describes the CNN used here.
- All seven tests in `python -m unittest discover -s tests` passed with PyTorch 2.5.1 from local wheels. Fixture coverage includes the four-arm comparison, gradients, the common start, held-out test access and rejection of over-budget candidates.
- An offline smoke check used the upstream Theta tokenizer and windowing source with a small PyTorch decoder fixture. The inference and gradient paths produced matching weights across multiple windows, and gradients reached the latent while the decoder stayed frozen. The dashboard's report import, error state and sliders also passed a JavaScript smoke check.
- The 2026-12-11 review reran all seven offline tests. A simulated one-second budget with a two-second decode reported one `candidate_evaluations_started`, zero validation calls and zero candidates in budget. The winner correctly stayed the parent. Interpret the first counter as proposals started. The runner records one combined round-trip time for both parents and omits validation of the reconstructed parents from its shared timing fields.
- After implementing the pilot, all 12 tests passed with PyTorch 2.5.1 from the cached wheels. The deadline regression reports one proposal started, zero validations started and zero validations finished in budget when decode overruns. New reports include per-parent round-trip time and shared reconstructed-parent validation time. Temporary CLI smoke tests used synthetic splits and a decoder fixture to exercise the pilot and five timed reports with four arms through the paired summary.
- Real pilot attempt: `python train.py --benchmark cifar10 --pilot --seed 2001 --search-seconds 120 --hybrid-steps 2 --output-dir runs/pilot-2001` using the cached PyTorch environment. It exited on missing `safetensors` before checkpoint loading. The shell could not resolve PyPI, Hugging Face or the CIFAR-10 host, and the approval policy rejected the download retry outside the sandbox. No checkpoint revision or real run report was obtained.
- Versioned Codex role definitions are under `.agents/`. Since 2026-12-17 `.codex/agents/` symlinks them for Codex and `.claude/agents/theta-*.md` mirrors them for Claude Code (researcher and reviewer cannot edit files). Proof level: Claude Code registered all three roles; no agent run yet.

- RSI offline proof: `PYTHONPATH=. python tests/test_rsi.py runs/rsi-fixture` produced the [local summary](runs/rsi-fixture/summary.json) and 13 reports. Python 3.9.6 with cached PyTorch 2.5.1, synthetic data seed 42, RoundTripFixture (no checkpoint revision), pilot 2001 and seeds 2101–2106, four arms, one generation, two children and two Hybrid steps per child. Both proposals were rejected, retaining 0.05. All 17 tests passed via `python -m unittest discover -s tests`. The real pilot retry using the command above still lacks safetensors and Hugging Face DNS resolution failed. No real checkpoint results.

- [Offline paired control](runs/rsi-control/run-1/summary.json) via `PYTHONPATH=.:tests python runs/rsi-control/compare.py runs/rsi-control/run-1` (fresh directory required). SmallCNN with RoundTripFixture, no checkpoint revision. Synthetic colors seed 771, train/validation/test seeds 772–774 (100/40/100 examples). Each policy ran pilot 2001, two trials per seed 2101–2106, then confirmation 2201–2205. Each trial used four arms × 12 evaluations (3 generations × 4 children, 2 Hybrid steps), 864 evaluations per policy. Fixed control repeated identical seeds to match cost. Both proposals failed the preset threshold. Scale 0.10 won 3/3 validation pairs but mean loss delta was only −0.001488. Both policies confirmed 0.05 and matched on each held-out seed (mean accuracy 62%, loss 2.10032). This tests the handoff, not Theta-200M performance. DNS still blocked PyPI, Hugging Face and the CIFAR-10 host.

- Python 3.14.11 is installed and available in the new local `.venv`. The existing `.dev` still uses 3.9.6. Both comparison tests passed under 3.14 and replaying 26 stored synthetic trial reports reproduced the two original decision logs and scale 0.05. No retraining occurred. DNS prevented pip fetching setuptools and access to Hugging Face and CIFAR-10. The 3.14 pilot and three test modules remain blocked on missing torch.

- The previous 3.14 dependency blocker is resolved. In `.venv`, Python 3.14.11, torch 2.15.0, torchvision 0.29.2, wsl-theta 1.0.2 and safetensors 0.8.0 passed `python -m pip check` and all 17 tests. The seed 2001 pilot retry reached checkpoint loading but DNS blocked both Hugging Face and CIFAR-10, with no local copy. [Local preparation script](runs/prepare_pilot.py) checked with mocked downloads only. Once populated, use `HF_HOME="$PWD/data/hf" HF_HUB_OFFLINE=1` and the revision in `data/theta-revision.txt` for the README pilot.

- Pilot preparation succeeded with `HF_HUB_OFFLINE=1 .venv/bin/python runs/prepare_pilot.py` after the user cached the checkpoint. Python 3.14 had zero default CA certificates. The preparation script now falls back to certifi for urllib while retaining verification. CIFAR-10 was verified and loaded as 45,000 training and 5,000 validation examples without loading test. Theta-200M revision `1ca50ef01360affdefa2f704371f9d51ba7291d8` loaded locally (216,198,784 parameters). Offline Hub ID loading requested a missing root config, so use `--theta-path "data/hf/hub/models--weightspacelabs--theta-200M/snapshots/$(cat data/theta-revision.txt)"` in place of the README revision flag for the local pilot. No benchmark metrics yet.

## CIFAR-10 pilot, 2026-12-13

[Local report](runs/pilot-2001/report.json) · CPU · seed 2001 · 120 seconds per arm · two Hybrid steps. Local snapshot revision `1ca50ef01360affdefa2f704371f9d51ba7291d8` matched the pin in data/theta-revision.txt. The local loader left config.revision null and recorded the SHA in config.checkpoint.

```bash
HF_HUB_OFFLINE=1 .venv/bin/python train.py --benchmark cifar10 --pilot --seed 2001 --theta-path "data/hf/hub/models--weightspacelabs--theta-200M/snapshots/$(cat data/theta-revision.txt)" --search-seconds 120 --hybrid-steps 2 --output-dir runs/pilot-2001
```

Both reconstructed parents lost validation accuracy (56.96% to 52.76% and 55.28% to 49.86%). Crossover endpoint errors were zero. Mean relative weight L2 over eight mutations was 0.00907 in latent space and 0.01924 in weight space. The finite nonzero gradient check passed with relative latent change 0.02008.

| Arm | Validation loss | Accuracy | In-budget evaluations |
| --- | ---: | ---: | ---: |
| Latent Evolution | 1.68048 | 55.06% | 77 |
| Weight Evolution | 1.48241 | 56.54% | 215 |
| Hybrid | 1.27782 | 54.58% | 18 |
| Weight AdamW | 1.17935 | 58.08% | 172 |

All five saved state dicts reproduced the reported validation scores exactly on reload. No test access. This single pilot does not establish generalization or an RSI benefit.

## CIFAR-10 tuning and confirmation, 2026-12-13

[Results](docs/rsi/CIFAR10-2001.md) · [local tuning log](runs/rsi-cifar10/summary.json) · [local confirmation](runs/rsi-cifar10/paired-summary.json). Command: `HF_HUB_OFFLINE=1 PYTHONPATH=. .venv/bin/python runs/paired_local.py` with a fresh output root. This [local runner](runs/paired_local.py) reused pilot seed 2001 and the same local snapshot `1ca50ef01360affdefa2f704371f9d51ba7291d8`. All four arms received 120 seconds per run, with two Hybrid steps. The 12 validation-only runs on seeds 2101–2106 rejected 0.025 and accepted 0.10. Matched parent fingerprints and recorded validation scores were rechecked. After locking 0.10, seeds 2002–2006 gave mean test accuracy differences of −0.546 pp for Latent versus Weight Evolution and −3.208 pp for Hybrid versus Weight AdamW. Recomputing the paired summary from all five reports gave an exact match.

## Next experiment

For a claim about the value of adaptation, compare against fixed 0.05 on fresh tasks at equal total cost, including tuning. Keep confirmation results out of selection.

## Checkpoint surgery, 2026-12-16

[Protocol and results](docs/SURGERY.md) · [single threshold](runs/surgery-single/report.json) · [readout](runs/surgery-cifar10/report.json) · [threshold verification](runs/surgery-single/verification.json) · [readout verification](runs/surgery-cifar10/verification.json).

Reused the five saved SmallCNN families per seed 2002–2006 from the previous experiment, with Theta-200M snapshot `1ca50ef01360affdefa2f704371f9d51ba7291d8` upstream. Each method starts from the original files. The editor uses CPU inference only, with no training, optimizer steps or Theta calls. Development used seed 2001 and validation probes on seeds 2101–2102. Each run ranked 32 × 8 proposals per file on the first 3,000 validation examples and checked the winner on the remaining 2,000. Readout editing also checked one balanced-prior bias correction. Each step required lower loss in both parts and no loss of overall validation accuracy. All files were saved before test evaluation. The threshold method was developed as an exploratory follow-up after the readout results.

```bash
source .venv/bin/activate
python -m experiments.surgery runs/pilot-2001/adamw.safetensors --pilot --output-dir runs/surgery-pilot
python -m experiments.surgery runs/rsi-cifar10/paired-200[2-6]/*.safetensors --output-dir runs/surgery-cifar10
python -m experiments.surgery runs/rsi-cifar10/paired-200[2-6]/*.safetensors --single-neuron --output-dir runs/surgery-single
PYTHONPATH=. python runs/verify_surgery.py runs/surgery-cifar10
PYTHONPATH=. python runs/verify_surgery.py runs/surgery-single
PYTHONPATH=. python runs/recheck_selection.py
python -m unittest discover -s tests
```

The reconstructed family's mean CIFAR-10 accuracy was 49.334% originally, 51.500% with one threshold and 53.120% with the readout. The same frozen files on CIFAR-10.1 v6 (revision `d9982abb0bfc4846b8d13a11e66b887d946205d0`) averaged 38.01%, 40.10% and 41.19% respectively. The strongest previous family, AdamW, showed no clear transfer benefit. Across 25 source files, single-threshold edits improved 17 CIFAR-10 scores, retained 5 unchanged models and lowered 3 scores. Readout edits improved 24 and lowered 1. The full-network audit reproduced all test results, verified SHA-256 and exact parameter changes, and found a maximum absolute validation loss discrepancy of 1.2e-7. All 27 tests passed. For any new confirmation, freeze the method before evaluating new tasks and preserve the unedited baseline.

[Local experiment bundle](runs/thetaforge-surgery.zip) contains the two editors, 25 paired input files, 50 output files, original pilot AdamW file, proof scripts and English documentation. The extracted package passed all 10 surgery tests and reproduced the seed 2002 single-threshold checkpoint byte for byte. The final readout CLI reproduced the hashes and scores of all 25 initial outputs.

## Frozen vision references, 2026-12-16

[Protocol and results](docs/VISION.md) · [Paired comparison](runs/vision-comparison.json) · [SigLIP selection](runs/vision-siglip/selection.json) · [SigLIP report](runs/vision-siglip/report.json) · [SigLIP verification](runs/vision-siglip/verification.json) · [ViT selection](runs/vision-vit/selection.json) · [ViT report](runs/vision-vit/report.json) · [ViT verification](runs/vision-vit/verification.json) · [archived answers](runs/vision-myopia.json).

Interpret “fontrie” as frontier vision models. Compare frozen public checkpoints on identical images, with a separate exploratory readout edit. SmallCNN uses the existing seed 2002–2006 files above, with upstream Theta-200M revision `1ca50ef01360affdefa2f704371f9d51ba7291d8`. No new training. The model size at inference is 14,666 parameters. The comparison matches images and readout proposal counts. Pretraining, capacity and compute differ.

Both reference models use float32, MPS for vision, CPU for readouts and one view per image. Select 32 feature indices without replacement using seed 20261216. Budget one balanced-prior proposal and 256 gain proposals per file. Lock the head after 3,000/2,000 validation and before opening CIFAR-10 test or CIFAR-10.1 v6. Bootstrap 5,000 paired draws of images with the same seed. Use the original frozen references as primary results.

```bash
source .venv/bin/activate
export HF_HOME="$PWD/data/hf" HF_HUB_OFFLINE=1
python -m experiments.surgery runs/pilot-2001/adamw.safetensors --pilot --output-dir runs/vision-surgery-pilot
caffeinate -i python -u -m experiments.vision --model vit --device mps --batch-size 32 --output-dir runs/vision-vit
caffeinate -i python -u -m experiments.vision --model siglip --device mps --batch-size 16 --output-dir runs/vision-siglip
PYTHONPATH=. python -u runs/verify_vision.py vit runs/vision-vit
PYTHONPATH=. python -u runs/verify_vision.py siglip runs/vision-siglip
python -m experiments.compare_vision runs/surgery-cifar10 runs/vision-vit runs/vision-siglip > runs/vision-comparison.json
PYTHONPATH=runs/vision-tools:. python -m experiments.compare_myopia runs/surgery-cifar10 > runs/vision-myopia.json
python -m unittest discover -s tests
python -m pip check
```

The [SmallCNN pilot replay](runs/vision-surgery-pilot/report.json) exactly matched the original report and checkpoint hash. ViT-B/16 revision `7d3f7a2d28f5b3adf9ff711e51c5d849b43bc9a2` scored 98.45% and 96.05%. Its selected gain of 1.5 on channel 136 changed ten weights, reduced cross-entropy and changed zero predictions across both test sets. Recomputed all four SmallCNN means on both splits and matched the surgery verification.

SigLIP 2 Giant revision `46d7129e1aa1527cc5a44d86fb35250df3abf0aa` scored 98.08% on CIFAR-10 and 95.65% on CIFAR-10.1 v6 (revision `d9982abb0bfc4846b8d13a11e66b887d946205d0`). Its frozen lead over edited AdamW was 40.228 and 50.33 percentage points. Validation selected a bias adjustment and a 1.5× gain on feature 48, changing 20 values in the text-derived readout. The intermediate scores were 98.15% and 95.85%. The edited scores were 98.17% (11 fixed, 2 newly wrong) and 95.85% (4 fixed, 0 newly wrong). Only frozen SigLIP is zero-shot. Bias correction explains the entire net transfer gain. The supplementary exact paired test gives two-sided p = 0.125 on transfer. Treat the results as exploratory and keep the original models.

Proof includes real inference on 5,000 validation, 10,000 test and 2,000 transfer images per reference. Both SigLIP shards matched upstream SHA-256 digests. Transformers warns about special tokens in a default 32,000-entry config. The actual embedding and text config have 256,000 entries and all prompt tokens fit. The [independent audit](runs/verify_vision.py) reproduced both decisions and scores using float64 on all cached features. CPU spot checks against the complete models agreed on all 30 images per reference. The test image hashes, labels and SmallCNN means match across reports. All 34 tests passed and `pip check` found no dependency conflicts.

The [MYOPIA release](https://huggingface.co/datasets/IslamMesabah/myopia-benchmark/tree/bcb32e01054615a0d9b98e755e187b95ed0aa310) contains 1,000 CIFAR-10 images and published model answers. Verified both Parquet hashes and every image, label and batch id. All images overlap our train (899) or validation (101) split. For prompt 0, no memory or descriptions, T=0.7, the archive scores GPT-4o 87.90% and Qwen-VL-Max 77.60% against edited AdamW 61.06% on those images. These are in-sample comparisons. No live API calls. DuckDB 1.5.6 was installed only into `runs/vision-tools` for reading the archive.

The [local vision bundle](runs/thetaforge-vision.zip) contains the English report, source, tests, SmallCNN checkpoints and per-image predictions. It excludes the images, large reference weights and feature caches. Extracted and checked all 151 entries. All source and edited SmallCNN digests matched. The [offline check](runs/vision-evidence/README.md) via `python -S runs/vision-evidence/check.py` reproduced the counts, accuracies and class recalls for both splits. All 34 tests also passed from the extracted archive.

## Partial parameter optimization, 2026-12-16

[Research](docs/PARAMETER-RESEARCH.md) · [Local protocol](docs/PARAMETER-STUDY.md) · [AdamW decisions](runs/spatial-adamw/selection.json) · [Reconstruction decisions](runs/spatial-reconstructed/selection.json). Reuse the original 2002–2006 checkpoints from Theta-200M revision `1ca50ef01360affdefa2f704371f9d51ba7291d8`. The source classifiers stay frozen. Fitting the additive layer is supervised training on the 45,000 training examples, separate from the gradient-free center gain. The [seed 2001 pilot](runs/parameter-development/pilot.log) compared variants on training and validation only.

The primary contrast uses 330 fitted values per method, up to 35 L-BFGS iterations per penalty (0.001, 0.01, 0.1) with 3,000/2,000 validation selection and veto. Split seed 2026, placement and bootstrap seed 20261216. The new evaluation set is CIFAR-10.2 test revision `521467a52ad494b78ff9c70051099c0d9ba74d40`. CIFAR-10 and CIFAR-10.1 remain exploratory. Lock the additional 90% confidence check before test scoring. Use the frozen primary contrast regardless of this supplementary result.

The [AdamW audit](runs/spatial-adamw/validation-check.json) and [reconstruction audit](runs/spatial-reconstructed/validation-check.json) reproduced the validation accuracies of all 110 decisions via an independent float64 spatial projection. Every prediction from the deployed 32-feature corrections matched on 5,000 images per file. The legacy pilot replay matched the prior report and checkpoint byte for byte.

[AdamW report](runs/spatial-adamw/report.json) · [Reconstructed report](runs/spatial-reconstructed/report.json) · [Pre-test manifest](runs/parameter-evidence/lock.sha256) · [Protocol](runs/parameter-evidence/protocol.md) · [Image overlap](runs/parameter-evidence/overlap.json) · [Validation-only CLI replay](runs/spatial-pilot/selection.json).

For the AdamW family, CIFAR-10.2 accuracy increased from 43.96% to 47.13% with 32 selected spatial features, versus 44.43% with a matched global refit and 44.92% with 32 random spatial features. All five seeds improved. Both prespecified paired 95% lower bounds were positive, +2.34 points over source and +1.85 over refit. On 10,000 model-image pairs this fixed 788 errors and introduced 471. Mean CIFAR-10 and CIFAR-10.1 accuracy rose from 57.724% and 45.39% to 61.310% and 47.96%. The 128-feature arm reached 48.96% on CIFAR-10.2 with 1,290 fitted values. Reconstructions went from 38.12% to 44.57% with 32 features. These are single edits, with no change to the RSI policy.

Selection ran on CPU with two PyTorch threads for SmallCNN. The CLI equivalent of the direct `select_models` call appears below. Use a fresh output root for replays. The new 2,000-image test split had zero exact RGB overlaps with train, validation, CIFAR-10 test or CIFAR-10.1 v6 revision `d9982abb0bfc4846b8d13a11e66b887d946205d0`. Resample images 5,000 times and keep all seeds together in each draw.

```bash
source .venv/bin/activate
export HF_HOME="$PWD/data/hf" HF_HUB_OFFLINE=1
python -m experiments.spatial runs/pilot-2001/adamw.safetensors --pilot --output-dir runs/spatial-pilot
PYTHONPATH=. python runs/verify_parameters.py validation runs/spatial-pilot
for family in adamw reconstructed; do
  OMP_NUM_THREADS=2 python -m experiments.spatial runs/rsi-cifar10/paired-200[2-6]/"$family.safetensors" \
    --output-dir "runs/spatial-$family" --pilot
done
PYTHONPATH=. python runs/verify_parameters.py validation runs/spatial-adamw runs/spatial-reconstructed
for model in siglip vit; do
  PYTHONPATH=. caffeinate -i python -u runs/cache_support.py "$model" mps
  caffeinate -i python -u -m experiments.prototypes --model "$model" --source "runs/vision-$model" \
    --support "runs/support-$model" --output-dir "runs/prototypes-$model" --device mps --pilot
done
shasum -a 256 -c runs/parameter-evidence/lock.sha256
for family in adamw reconstructed; do
  caffeinate -i python -u -m experiments.spatial --output-dir "runs/spatial-$family" --evaluate
done
for model in vit siglip; do
  caffeinate -i python -u -m experiments.prototypes --model "$model" --source "runs/vision-$model" \
    --support "runs/support-$model" --output-dir "runs/prototypes-$model" --device mps --evaluate
done
```

The manifest checks the recorded run only. Timing fields change when rerunning. The exploratory reference edits used the [SigLIP 2 training cache](runs/support-siglip/support.json) at `46d7129e1aa1527cc5a44d86fb35250df3abf0aa` and [ViT-B/16 training cache](runs/support-vit/support.json) at `7d3f7a2d28f5b3adf9ff711e51c5d849b43bc9a2`. Each used the same 200 training examples per class from split seed 2026, 2,000 total, and the same 5,000 validation cases. Budgets were 32 optimized columns plus ten biases with the three penalties above, eight gains for each class-mean and temperature control, and seven fixed text templates for SigLIP. MPS encoding took 989.34 and 59.50 seconds respectively. No base model gradients.

[SigLIP 2 results](runs/prototypes-siglip/report.json) · [ViT results](runs/prototypes-vit/report.json) · [Prompt comparison](runs/parameter-evidence/siglip-vs-prompts.json) · [Primary intervals and positions](runs/parameter-evidence/primary-audit.json) · [Exploratory widths](runs/parameter-evidence/widths.json).

The supervised [SigLIP 2 patch](runs/parameter-evidence/siglip-330.safetensors) changed 320 weights and ten biases. Accuracy rose from 98.08% to 98.79% on CIFAR-10, 95.65% to 97.25% on CIFAR-10.1 and 92.05% to 93.70% on CIFAR-10.2. The last comparison fixed 56 predictions and spoiled 23 (+1.65 points, paired 95% interval +0.80 to +2.55). Seven fixed prompts reached 93.30% without labels. The difference against those prompts was inconclusive on CIFAR-10.2 (+0.40 points, −0.40 to +1.25). ViT passed validation but moved from 91.35% to 91.25% on CIFAR-10.2 (four fixes, six regressions). No universal improvement guarantee. All three test sets are now known. Reserve new data for future confirmation.

Real inference and independent audits passed. The [SigLIP audit](runs/parameter-evidence/siglip-audit.json) and [ViT audit](runs/parameter-evidence/vit-audit.json) reproduced all 182,000 held-out predictions for the thirteen heads with float64 math. CPU inference from raw CIFAR-10.2 images agreed on one image per class per model for every head. Both compact patches reproduced the complete selected heads exactly. Every source and selection hash in the pre-test manifest matched. The [offline verification](runs/parameter-evidence/README.md) recalculated per-image scores and paired counts for all four studies. The verification commands that write new audits require absent output files.

```bash
PYTHONPATH=. python -u runs/verify_parameters.py reports runs/spatial-adamw runs/spatial-reconstructed runs/prototypes-vit
PYTHONPATH=. python -u runs/verify_parameters.py reports runs/prototypes-siglip
for model in vit siglip; do
  PYTHONPATH=. OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 python -u runs/parameter-evidence/verify_heads.py "$model"
done
python -S runs/parameter-evidence/check.py
python -m unittest discover -s tests
python -m pip check
```

The [local parameter bundle](runs/thetaforge-parameters.zip) contains 222 entries with SHA-256 `21a7a8becd2805e6375b6ea630ebcb66645ca72c12ba9a4777de1c11c99f9cd7`. Extracted and verified file integrity, local documentation links, all ten source/patch pairs, rollback and offline scores. All 45 tests passed in the workspace and extracted copy. No dependency conflicts. The archive excludes dataset pixels, reference model weights, full reference heads and feature caches.

## README verification, 2026-12-17

Installed a clean export with `python -m pip install -e .` on Python 3.14.11. The [offline example](runs/readme-20261217/rsi-smoke/summary.json) completed 13 synthetic trials. All 45 unit tests and `python -m pip check` passed. The [short pilot](runs/readme-20261217/quickstart/report.json) used CIFAR-10 and the cached Theta-200M snapshot `1ca50ef01360affdefa2f704371f9d51ba7291d8`. Each method completed two candidate evaluations on CPU. No test split was opened. The [surgery](runs/readme-20261217/surgery-pilot/report.json) and [spatial](runs/readme-20261217/spatial-pilot/selection.json) examples left the source SHA-256 unchanged.

```bash
PYTHONPATH=. python tests/test_rsi.py runs/rsi-smoke
thetaforge --benchmark cifar10 --pilot --seed 2001 --device cpu \
  --theta-path "$THETA_PATH" --epochs 1 --parent-epochs 1 \
  --generations 1 --children 2 --hybrid-steps 2 --output-dir runs/quickstart
python -m experiments.surgery runs/quickstart/adamw.safetensors --pilot --output-dir runs/surgery-pilot
python -m experiments.spatial runs/quickstart/adamw.safetensors --pilot --output-dir runs/spatial-pilot
```

Set `THETA_PATH` using the [quickstart](README.md#run-a-short-cifar-10-pilot). The [confirmation command](README.md#2-confirm-across-five-seeds) now specifies the recorded mutation scale of 0.10. The short run verifies the workflow only. The timed comparison remains the five-seed run recorded above.

## Class-patch direction, 2026-12-17

The user chose direction A: grow a classifier from elephant versus horse with append-only head patches on frozen SigLIP 2, without training the encoder. Theta-200M is out of scope because it has no task input. [Draft protocol](docs/CLASS-PATCH.md). The novelty claim is narrow: SimpleCIL, RanPAC and Islam 2026 (arXiv 2611.28105, agent-written new rows in a frozen detection head with forgetting measured) already cover most of the setting. A literature check on 2026-12-17 added HyCal (CVPR 2026, training-free calibrated prototypes), TAP (Nov 2026, Adam-fitted new templates), Black-Box Forgetting (CMA-ES on CLIP prompts), BBT and PAINT. None combines population search over appended rows at equal evaluations, byte-identical replay and per-image forgetting. That gap is incremental. Primary contrast is now GA versus HyCal-style, with a CMA-ES arm added. Proof level: document only. No code and no runs yet. This Linux workspace has no `.venv` or torch.

## Active direction: frozen-versus-LoRA gap, 2026-12-17

The user wants task adaptation with no per-task retraining, as a long-term goal. The long-term bet is a generator that maps a support set to LoRA weights. Step 1 measures whether that is needed: [protocol](docs/FROZEN-GAP.md), [code](experiments/frozen_gap.py). It compares LoRA against frozen heads on Galaxy10 DECaLS (`matthieulel/galaxy10_decals` at `d1cfafdcce69ca7cd25aecce1a0b578cf07e6a30`), with CIFAR-10 as control. Encoder: `google/siglip2-base-patch16-224` at `75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2`. The decision rule is pre-registered. The class-patch protocol is **parked**. The domain is a default the user can change.

This Linux machine has an RTX PRO 500 Blackwell laptop GPU with 6 GB, which limits LoRA to base-size encoders. `.venv` uses Python 3.14.10, torch 2.16.0+cu132, torchvision 0.29.2, transformers 5.27.1 and pyarrow 26.0.1. CUDA matmul works, all 45 existing tests and 4 new frozen-gap tests passed, and `uv pip check` is clean. LoRA is a 20-line wrapper, with no `peft`.

Selection finished 2026-12-17 at 19:59 (`runs/frozen-gap/chain.sh`), and test has not been opened. Galaxy10 split: 13,555 support, 2,399 validation, 1,774 test; 8 training images that exactly matched test images were dropped. Mean validation accuracy, LoRA versus best frozen arm: Galaxy10 k=16 56.1% versus LDA 54.4%, and with all images 78.1% versus probe 73.4%. CIFAR-10 k=16 95.3% versus probe 93.4%. Each run took about 280 GPU seconds. All 49 tests passed. `runs/frozen-gap/lock.sha256` covers 56 files: protocol, code, data manifests, features, selections and 48 adapters.

**Frozen-gap result, 2026-12-18 (test opened once, decision rule applied): stop.** Galaxy10 test, k=16: LoRA 55.06% versus LDA 55.03%, gap +0.03 [−0.94, +0.97]. The other Galaxy10 gaps were +3.39 at k=5, +3.33 at k=64 and +2.82 with all images. CIFAR-10 gaps ran from +0.92 to +2.35. With all images LoRA reached only 76.4% on Galaxy10, so the encoder is the bottleneck, not the adaptation method. The k=16 dip may be learning-rate selection noise (exploratory). Full table in [docs/FROZEN-GAP.md](docs/FROZEN-GAP.md#results). Proof level: real run on GPU, pre-test lock verified, 49 tests passed. Galaxy10 test images are now known, so any follow-up needs new test data.
