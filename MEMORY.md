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

## Domain-encoder follow-up: blocked on clean data, 2026-12-18

The follow-up asks whether a frozen astronomy encoder lifts the ceiling Galaxy10 showed. No encoder–dataset pair passed both requirements: accepting RGB cutouts and never having seen the labels.

- **Zoobot** (`mwalmsley/zoobot-encoder-convnext_nano` @494bae25, Apache-2.0): the [docs](https://zoobot.readthedocs.io/en/latest/pretrained_models.html) say the encoders were trained on GZ Evo, including "GZ Cosmic Dawn (HSC, in prep.)". It is contaminated on Galaxy Zoo label sets. It also has no `q_proj`, so `add_lora` does not apply to it.
- **AstroPT, AION-1 and AstroCLIP** expect multi-band survey data, not RGB JPEGs.
- **Galaxy Zoo Euclid Q1** (Zenodo 15027787) publishes Zoobot predictions, not volunteer votes. This corrects an earlier note that called it the lead candidate.
- **Galaxy Zoo Cosmic Dawn** (Zenodo 17200992, CC-BY-4.0) has volunteer votes for 45,226 subjects and RGB images of HSC H20 data (2.7 GB PNG and 2.4 GB JPG). At a 0.6 threshold with 10 or more first-question votes: merger 1,863, round 5,161, in-between 5,904, cigar 1,059, edge-on 373, spiral 637. Gating each sub-question by its own vote count is still open. Vote and metadata parquets are in `data/gzcd/`.
- Any new study needs a new decision rule: the best frozen head on the domain encoder minus the best frozen head on SigLIP. Awaiting the user's choice among the options reported 2026-12-18.
- **Resolved 2026-12-18.** Clean test set: `mwalmsley/gz_euclid` @c686441f (volunteer votes on Euclid JPEGs, downstream-only per the GZ Evo paper, CC BY-NC-SA 4.0). Files are in `data/gz_euclid/`. [Draft protocol](docs/DOMAIN-ENCODER.md) compares frozen Zoobot nano with SigLIP 2 base and ConvNeXt-nano in12k (`15fd00e9`), using 7 vote-threshold classes. Not run yet; `timm` is not installed.
- Domain-encoder selection finished 2026-12-18 16:08, with validation only; test is still closed. The split is 11,863 support, 2,137 validation and 1,469 test. An earlier validation split bug, which produced empty validation, was fixed with a salted hash before any features were extracted. Zoobot normalization chosen on validation: `[0, 1]` (70.0% against 64.2% for ImageNet statistics). Best frozen validation accuracy at k=16: Zoobot 70.3% (prototype), SigLIP 52.7% (LDA), ConvNeXt in12k 51.2% (LDA), SigLIP+LoRA 54.4%. With all images: 72.4%, 64.7%, 65.6% and 67.4%. `runs/domain-encoder/lock.sha256` covers 33 files; 51 tests passed.

## Handwritten galaxy classes, 2026-12-23

The user chose to continue galaxy classification with hand-written weights and add classes without training. [Guide and protocol](docs/GALAXY-CIRCUIT.md) · [model](experiments/galaxy_circuit.py) · [evaluation](experiments/galaxy_eval.py) · [validation](runs/galaxy-circuit/selection.json) · [lock](runs/galaxy-circuit/lock.sha256) · [holdout](runs/galaxy-circuit/report.json) · [audit](runs/galaxy-circuit/audit.json).

The [Loch Ericht construction rules](https://www.vals.ai/research/hand-built-language-model) inspired an image measurement pipeline and fixed threshold network. Two JSON rules add [barred spirals](examples/galaxy/barred-spiral.json) under `spiral` and [stars](examples/galaxy/star.json) under `problem`. Rules were revised manually on validation failure cases. No weight fitting, automated weight search, training, pretrained features, optimizer or PyTorch. Checkpoint revision is inapplicable. Base weight SHA-256 is `fc703566e575fa2b4c67a840dc6ea5668a4b0c271e8f8302b9f0d1d02109fefa`.

Data came directly from the training JPEGs of `mwalmsley/gz_euclid` at `c686441f638fa9d646c6b57b272652f7d047ed66`. Reused the 2,137 validation rows. After locking the method, evaluated 2,000 new, distinct JPEGs per original class outside the entire 14,000-image support and validation pool. The published Euclid **test remains closed** for the domain-encoder study. All 33 hashes in its original lock still verify. The new 14,000-image holdout is now known.

The budget was one CPU measurement pass per image shared by the original and patched predictions, with zero training examples and steps. No inference seed. Paired bootstrap seed 20261223, 5,000 draws. Use a fresh output directory when repeating. The local environment has Python 3.14.10, NumPy 2.5.5, Pillow 13.0.0 and PyArrow 26.0.1.

```bash
source runs/galaxy-env/bin/activate
python -m unittest discover -s tests -p 'test_galaxy*.py'
python -m experiments.galaxy_eval --output-dir runs/galaxy-circuit
sha256sum docs/GALAXY-CIRCUIT.md experiments/galaxy_circuit.py experiments/galaxy_eval.py examples/galaxy/*.json tests/test_galaxy*.py runs/galaxy-circuit/selection.json runs/galaxy-circuit/validation.csv > runs/galaxy-circuit/lock.sha256
sha256sum --check runs/galaxy-circuit/lock.sha256
python -m experiments.galaxy_eval --output-dir runs/galaxy-circuit --evaluate
python -S runs/galaxy-circuit/check.py
```

| Measurement | Validation | New holdout |
| --- | ---: | ---: |
| Seven original classes, all images | 1,226/2,137 (57.37%) | 7,955/14,000 (56.82%) |
| Nine-class targets, before patches | 1,075/2,032 (52.90%) | 6,961/13,407 (51.92%) |
| Same targets, after patches | 1,108/2,032 (54.53%) | 7,140/13,407 (53.26%) |
| Fixes / regressions | 39 / 6 | 232 / 53 |

The expanded task excludes 593 holdout images with unresolved subtype votes from both scores. The gain was **+1.34 percentage points** (paired 95% interval +1.09 to +1.58). On the 12,197 images retaining old labels, accuracy fell from 57.07% to 56.64%. Of 241 barred-spiral calls, 90 were correct (37.34% precision, 11.49% recall, 37 regressions). Of 166 star calls, 142 were correct (85.54% precision, 33.26% recall, 16 regressions). Only 428 of 783 true barred spirals and 318 of 427 true stars reached the corresponding parent. These are exploratory detectors with limited recall. No comparison with trained encoders on different splits.

Proof level is real CPU inference in an isolated environment with neither torch nor torchvision installed. Two validation runs produced byte-identical CSV and JSON. An independent check matched JPEG hashes, split isolation and all vote labels on 16,137 rows. [Standard-library replay](runs/galaxy-circuit/check.py) matched every base and patched decision from stored measurements, both patch orders, all counts and the mapping back to the original labels. A direct row bootstrap reproduced the interval endpoints within 0.02 points. All 14 new tests and the two offline comparison tests passed. Full `python -m unittest discover -s tests` in this environment cannot import nine legacy test modules that require torch or safetensors. The PyTorch training pilot was outside this experiment.

[Standalone bundle](runs/thetaforge-galaxy.zip) · [Thai instructions](runs/galaxy-circuit/README.md). SHA-256 `af6ebcf31a7e86745e47764a43d4d2cbfb267152b2fb33ebbaa88d81baaf7f70`. Extracted all 17 files, checked the nine locked digests and reran all 14 tests in a fresh environment containing only NumPy and Pillow. The bundle excludes images. The [local demo](runs/galaxy-circuit/demo/) uses validation rows 103352, 101629 and 1190 as images 1–3. The third rule is a geometric example with no volunteer label. All six orders of the three rules matched on these examples and removal restored both the base prediction and measurements.

```bash
runs/galaxy-env/bin/python -m experiments.galaxy_circuit runs/galaxy-circuit/demo/3.jpg --patch runs/galaxy-circuit/demo/circular.json
```

## Neural Circuit Compiler handoff, 2026-12-23

Read the [implementation plan](docs/NEURAL-CIRCUIT-COMPILER.md) before extending the handwritten galaxy classifier with new measurements. It proposes AI-authored rules and a removable ring detector with the original circuit frozen. The current evaluator has no ring labels.

**Implemented 2026-12-23.** [Guide, constants and results](docs/CIRCUIT-COMPILER.md) · [compiler](experiments/circuit_compiler.py) · [ring rule](examples/galaxy/ring-candidate.json) · [real-image check](runs/circuit-compiler/regression.json) · [lock](runs/circuit-compiler/lock.sha256). `ring-candidate` passes synthetic images and **fails on real rings**. `ring-shoulder` replaces it, see below. Compiled ring fingerprint `e3453e83a440ba436abb3adb113dc6fbe6c63475c8eee24d5ee3f112adca8a5e` (contrast measurements at version 2 after a formula bug fix, constants unchanged). The base fingerprint, both shipped rule hashes and the original galaxy lock are unchanged.

- With the ring rule omitted, all 16,137 stored validation and holdout predictions match. The ring circuit matched none of them, and 807 were unmeasurable. Ring truth is unknown, so this is not a precision result.
- Synthetic rings added to the 1,903 real `round` images reached the final label in 4, 118 and 501 cases at peak brightness 0.1, 0.2 and 0.4. Sensitivity to faint rings is poor. The rule was not tuned on this.
- **Labelled validation 2026-12-23: the first ring rule fails on real rings.** [Protocol](docs/RING-EVALUATION.md) · [results](docs/CIRCUIT-COMPILER.md#labelled-validation-2026-12-23) · [evaluator](experiments/ring_eval.py) · [report](runs/ring-eval/validation.json). Compiler as run: `runs/ring-eval/circuit_compiler-v1.py`, which matches the hash in `runs/circuit-compiler/lock.sha256`. `ring_eval-v1.py` was reformatted after the run and is not byte-identical to the evaluator that ran. Primary view: 0/543 closed rings, 1/947 pseudorings, 0/1,815 non-rings. Inner contrast failed in 540 of 542 measurable misses because real rings are shoulders on fading light. AUC of inner contrast 0.775. Base label was `round` for only 59 of 543.
- **`ring-shoulder`, 2026-12-23, meets the validation targets narrowly.** [Declaration](docs/RING-EVALUATION.md#third-measurement) · [rule](examples/galaxy/ring-shoulder.json) · [report](runs/ring-eval/validation-ring-shoulder.json) · [lock](runs/ring-eval/candidate.sha256). It finds 272/543 closed rings (50.1%, interval 45.9–54.3) with 19/1,815 non-rings (1.0%) and 410/947 pseudorings. The earlier fixed-10% version found 106/543 with 1/1,815 ([report](runs/ring-eval/shoulder-1/validation-ring-shoulder.json)). It passes the 50% target by one galaxy. There was no automated search and the limits follow conventions, but the design was revised by hand twice after labelled validation results, so the score is optimistic. At matched image quality the non-ring rate is 0.4–3.5% ([check](runs/ring-eval/quality.json)). It needs a crop about 4.2 R90 wide.
- **Ring holdout opened once, 2026-12-23: passed.** [Report](runs/ring-eval/holdout-ring-shoulder.json) · [lock](runs/ring-eval/holdout.lock). Closed rings 304/574 (53.0%, interval 48.9–57.0), non-rings 22/1,760 (1.3%, interval 0.8–1.9), pseudorings 419/943 (44.4%). The criterion, declared first, was at least 50% and at most 5% by count. The same code reproduced the validation CSV byte for byte before opening. Proof level: real CPU inference on labelled SDSS images. It is not evidence for Euclid. **This holdout is now known**, so a revised rule needs new labelled data.
- Data: ring types from [Buta 2017](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=J/MNRAS/471/4027), votes from GZ2 Hart 2016, images from `mwalmsley/gz2` `all/` at `7d1040db6ae5da099c710e3a6114349d846481d4` (CC BY-NC-SA 4.0). The Zenodo archive ran at 40 KB/s. 48 images compared with it differed by at most 0.014 of 255 grey levels on average. GZ Cosmic Dawn has only 35 clear ring votes.
- Ring validation budget: one CPU pass per image and view, two fixed views, no training, seed or checkpoint. Hash salts fix the split.

```bash
runs/galaxy-env/bin/python -m experiments.ring_eval prepare --output-dir runs/ring-eval
runs/galaxy-env/bin/python -m experiments.ring_eval validate --output-dir runs/ring-eval --rule examples/galaxy/ring-shoulder.json
runs/galaxy-env/bin/python -m experiments.ring_eval evaluate --output-dir runs/ring-eval  # refuses to repeat
PYTHONPATH=. runs/galaxy-env/bin/python runs/ring-eval/euclid.py
```

- `parent: "round"` also drops hollow and inclined rings.
- Budget: one CPU pass per image and rule set, plus three injected-ring variants per `round` image. No training examples or steps, no checkpoint. Synthetic image seed 20261223. Labels were not used. The Euclid test stays closed.
- Proof level: real CPU inference on stored images, synthetic images for the ring detector. All 84 tests passed in `.venv`.

```bash
source runs/galaxy-env/bin/activate
python -m unittest discover -s tests -p 'test_circuit_compiler.py'
PYTHONPATH=. python runs/circuit-compiler/regress.py
.venv/bin/python -m unittest discover -s tests
```

## Rules for any dataset, 2026-12-23

The user asked for the compiler to work beyond Galaxy Zoo. [Guide](docs/RULE-COMPILER.md) · [compiler](experiments/rule_compiler.py) · [domains](examples/domains/) · [report](runs/rule-compiler/report.json). A new table needs a CSV and one domain JSON. New image measurements still need reviewed code. The locked galaxy and ring files were not changed, and ring rules stay on `circuit_compiler.py`.

- Galaxy parity: same base and patch fingerprints, 0 mismatches on 16,137 stored rows.
- CIFAR-10 portability check: 1,962/10,000 (19.6%) on `data_batch_5`, with rules declared before one scoring pass. No training, seed or checkpoint. `test_batch` was not used. Not a benchmark result.
- First real table: SDSS, see below.

```bash
PYTHONPATH=. runs/galaxy-env/bin/python runs/rule-compiler/check.py
```

### SDSS spectral class from published cuts, 2026-12-23

[Protocol](docs/SDSS-RULES.md) · [results](docs/RULE-COMPILER.md#sdss-star-galaxy-or-quasar) · [evaluator](experiments/sdss_rules.py) · [report](runs/sdss-rules/validation.json) · [misses](runs/sdss-rules/misses.json) · [lock](runs/sdss-rules/before-validation.sha256). **Failed its declared criterion** (quasar precision and recall at least 50%): recall 603/1,393 (43.3%), precision 603/691 (87.3%). Accuracy 8,964/9,972 (89.9%) against 84.7% for morphology alone. Recall falls from 71.5% at i < 19.1 to 27.8% beyond 20.2, outside the published cuts' range.

- Data: SDSS DR16 from VizieR V/154, 8° × 8° at the north Galactic pole, 16 tiles in `data/sdss16/`. `sdss.org` hosts did not resolve from this machine. No dust correction.
- Budget: one CPU pass, no training, seed or checkpoint. Hash salts fix the sample and split.
- **Bright-only version passed on the holdout, opened once 2026-12-23.** [Declaration](docs/SDSS-RULES.md#bright-only-version) · [rules](examples/domains/sdss-bright.json) · [report](runs/sdss-rules/bright-holdout.json) · [lock](runs/sdss-rules/bright.lock). Same colour limits, scope 15.0 ≤ i ≤ 19.1 chosen after validation. In range: accuracy 4,031/4,129 (97.6%) against 92.1% for morphology alone, quasar recall 242/313 (77.3%), precision 242/257 (94.2%). Coverage 41% of rows and 313 of 1,425 quasars. Separate code reproduced every count. Recall is inflated by SDSS target selection. **This holdout is now known.**

```bash
runs/galaxy-env/bin/python -m experiments.sdss_rules prepare --output-dir runs/sdss-rules
runs/galaxy-env/bin/python -m experiments.sdss_rules validate --output-dir runs/sdss-rules
runs/galaxy-env/bin/python -m experiments.sdss_rules bright-validation --output-dir runs/sdss-rules
runs/galaxy-env/bin/python -m experiments.sdss_rules bright-holdout --output-dir runs/sdss-rules  # refuses to repeat
```

### Hand-written transformer, 2026-12-23

The user said the work had drifted from Loch Ericht: range rules with Python measurements are not a model built by hand. Now building a byte transformer whose weights do the computation. [Protocol and log](docs/HAND-TRANSFORMER.md) · [engine](experiments/hand_transformer.py) · [weights](experiments/hand_model.py) · [practice report](runs/hand/practice-v1.json).

- **v3 validation, scored once.** 2.92 bits/byte on 128 chunks of enwik8 90–95 MB, against 3.47 PPMd, 3.67 zlib and 3.72 LZMA-Alone restarted per chunk. The runner called the last two gzip and xz. That container comparison remains unverified on validation. Whole-file compressors still win (PPMd 1.90). [Report](runs/hand/validation.json) · [lock](runs/hand/validation.lock).
- Addition 103/103 up to 120 digits in the same weights. 62.5M parameters, 1.09M non-zero. No training, corpus counts, search or checkpoint. Problem seeds 1 and 2.
- Practice history: v1 3.53, v2 cautious copying 3.51, v3 786 typed words 3.03 (same 16 chunks).
- v4 after validation, practice only: compressed older-byte registers (width 1,614), 4,332 typed words plus 2,585 rule-made plurals, 76.8M parameters. Practice 2.728 vs v3 2.965 on 48 chunks, better on 48/48. About 23M parameters left, roughly 7,000 more neurons. Word pairs are not done. The 2.92 validation score is v3 at `080dc4e`; its lock does not match v4.
- enwik8 in `data/enwik8/` (SHA-1 57b8363b…). **The last 5 MB is closed.** Validation is now known.
- Git history already contains the SDSS bright-only round at `746d52b` and the original hand-written transformer at `080dc4e`.

```bash
runs/galaxy-env/bin/python -m experiments.hand_model complete "58+67="
OPENBLAS_NUM_THREADS=2 runs/galaxy-env/bin/python -m experiments.hand_model score practice --chunks 48 --workers 6
OPENBLAS_NUM_THREADS=2 runs/galaxy-env/bin/python -m experiments.hand_model score validation --chunks 128 --workers 6 --output runs/hand/validation.json  # done, refuses to repeat
```

### Literal weights and compact word memory, 2026-12-23

[Construction and practice log](docs/HAND-TRANSFORMER.md#version-5-experiment) · [240 literal weights](experiments/hand_lookup.py) · [v4 replay](runs/hand/v4/replay.json) · [v5b](runs/hand/v5b/practice.json) · [word memory disconnected](runs/hand/v5b/without-word-memory.json) · [names and sums](runs/hand/v5b/check.json) · [matrix intervention](runs/hand/v5b/head.json) · [exported arrays](runs/hand/v5b/arrays.json).

The user wants the weights themselves to do the work. The small transformer explicitly lists every number and solves all 48 valid two-pair queries. The separate v5b byte model uses formulas, including squared-distance attention, masked prefixes, shape matching and 205 manually specified pairs. The original engine at `080dc4e` is byte-identical. Both use CPU NumPy only. No optimizer, training steps, weights fitted from corpus counts, automated parameter search or pretrained checkpoint. Inference is deterministic. No checkpoint revision applies.

The previously uncommitted [v4 source](runs/hand/v4/experiments/) reproduced its original report byte for byte. Same 48 practice chunks of enwik8, 196,560 bytes total, BOS and 4,095 data bytes per chunk, one causal pass per model per chunk, no state across chunks. V5b took 2.446202 bits/byte against 2.728134 with v4, 47/48 wins, paired mean reduction 0.281932 (SE 0.010113). Parameters fell from 76,787,097 to 39,876,830 including zeros, 422,144 nonzero. Removing the new word head and its gates gave 2.477001 and lost 48/48. Restarted PPMd, gzip, bzip2 and xz measured 3.476, 3.703, 3.742 and 3.793. Ideal model code lengths exclude the model itself. Development used practice results, including the name failures. No new validation or final 5 MB access, and no claim of beating Loch Ericht.

Name seed 20261223 gave 100/100 exact suffixes and 100/100 substitutions with the same prefix, 0/100 without a prior mention. The [first v5 attempt](runs/hand/v5/check.json) got 99/100 before the suffix gate required a stem. [Word memory off](runs/hand/v5b/without-word-memory-check.json) gave 0/100 on both versions of the prompt. [Additional synthetic probe](runs/hand/v5b/stress.json), seed 20261225, gave 150/150 across three capitalisation patterns with an internal distractor and 42/150 when both names began with the same letters. Addition seed 20261224 gave 103/103 with operands up to 120 digits. Long free completions still loop. A separate environment with Python 3.14.10 and NumPy 2.5.5, without torch or transformers, verified all 21 hand tests. All 118 project tests passed in `.venv`. This work did not change the CNN or evolution benchmarks.

The [paired audit](runs/hand/v5b/paired.json) found exactly equal losses on all chunks [without the solver](runs/hand/v5b/without-solver.json). A [new synthetic check](runs/hand/v5b/fresh-names.json), seed 20261226, got 998/1,000 after array export. [Independent replay](runs/hand/v5b/replay.json) reproduced 200 greedy completions, all 48 scores to within 3.64 × 10⁻¹² bits per chunk, and 48 gzip and xz round trips each. A clean directory with only the engine, array loader and byte matrices reproduced both name examples and the long example sum. [Final source hashes](runs/hand/v5b/source.sha256) include the later literal demo and its tests. The byte model source matches the pre-demo lock.

Use fresh report paths to repeat. The first score command uses the v4 snapshot. The remaining scores use v5b.

```bash
source runs/galaxy-env/bin/activate
OPENBLAS_NUM_THREADS=2 PYTHONPATH=runs/hand/v4 python -P -m experiments.hand_model score practice --chunks 48 --workers 5 --output runs/hand/v4/replay.json
OPENBLAS_NUM_THREADS=1 python -m experiments.hand_model score practice --chunks 48 --workers 4 --output runs/hand/v5b/practice.json
export OPENBLAS_NUM_THREADS=2
python -m experiments.hand_model score practice --chunks 48 --workers 5 --without-word-memory --output runs/hand/v5b/without-word-memory.json
python -m experiments.hand_model score practice --chunks 48 --workers 5 --without-solver --output runs/hand/v5b/without-solver.json
PYTHONPATH=. python runs/hand/probe.py runs/hand/v5b/check.json --arithmetic
PYTHONPATH=. python runs/hand/probe.py runs/hand/v5b/without-word-memory-check.json --off
PYTHONPATH=. python runs/hand/stress.py runs/hand/v5b/stress.json
PYTHONPATH=. python runs/hand/stress.py runs/hand/v5b/stress-off.json --off
PYTHONPATH=. python runs/hand/inspect_head.py
PYTHONPATH=. python runs/hand/arrays.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python runs/hand/fresh_names.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python runs/hand/replay.py
python -S runs/hand/paired.py
python -m unittest discover -s tests -p 'test_hand_transformer.py'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests
```

[Standalone ZIP](runs/thetaforge-hand.zip) · [Thai quickstart](runs/hand/README_TH.md) · [packager](runs/hand/package.py). SHA-256 `b339b211103a0627b5e7e4e0c5bec2146b96e3a065062f6e85277e9ec02c995a`. Built with `runs/galaxy-env/bin/python runs/hand/package.py` using a fresh archive path. All 40 entries matched after extraction. The 21 hand tests, command examples, array reconstruction, head intervention and paired report replay passed in a temporary directory. The bundle excludes enwik8.

### Open-weight attention editing, 2026-12-24

The user approved a first experiment on improving context retrieval in a pretrained LLM without additional training. [Protocol and results](docs/GEMMA-RECALL.md) · [runner](experiments/gemma_recall.py) · [original protocol and code snapshot](runs/gemma-recall/locked/) · [before-validation hashes](runs/gemma-recall/before-validation.sha256). This is separate from hand-building a model. No training, LoRA, gradient steps, automatic weight search or test access. All head indices are zero-based.

Pinned `google/gemma-4-E2B` base model at `433813a669639fd7eaa83155828e9000ed357d53`, SHA-256 `76dc84a5a805a2c8b91e9ccc00b8dbf8f4a99bf0d56ab25832f6e6addd4f7f57`. The cached multimodal checkpoint needs `Gemma4ForConditionalGeneration`. The direct causal-LM loader in Transformers 5.27.1 missed 541 keys and was discarded before scoring. The full loader has zero missing, unexpected or mismatched keys. Text-only BF16 inference, PyTorch 2.16.0+cu132, RTX PRO 500 Blackwell 6 GB, per-layer embeddings on CPU.

Development seed 2026122401. [Table completion](runs/gemma-recall/inspect-1/report.json) scored 128/128, so [natural questions](runs/gemma-recall/inspect-2/report.json) replaced completion. The same 16 tables gave 128 questions per arm. [Head 24.3](runs/gemma-recall/pilot-1/report.json) and [two late heads](runs/gemma-recall/pilot-2/report.json) each used one boost, one adjacent control and one removal. [Query normalization](runs/gemma-recall/pilot-3/report.json) used two fixed edits. The [direct margin diagnostic](runs/gemma-recall/trace.json) replayed all 128 original outputs. The [32-table pilot](runs/gemma-recall/twins-pilot/report.json) added same-number lockers. The following earlier commands refer to the source snapshots in each local output directory. Use fresh directories for reruns.

```bash
source .venv/bin/activate
for run in inspect-1 inspect-2 pilot-1 pilot-2 pilot-3 twins-pilot; do
  stage=pilot
  case "$run" in inspect-*) stage=inspect ;; esac
  python "runs/gemma-recall/$run/experiments/gemma_recall.py" "$stage" --device cuda --output-dir "runs/gemma-recall/$run-replay"
done
python runs/gemma-recall/trace.py
python -m experiments.gemma_recall validate --device cuda --output-dir runs/gemma-recall/validation
OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 HF_HUB_OFFLINE=1 python -u runs/gemma-recall/cpu_check.py
python -B runs/gemma-recall/audit.py
```

**Late patch rejected.** [Validation](runs/gemma-recall/validation/report.json) · [audit](runs/gemma-recall/audit.json) · [CPU check](runs/gemma-recall/cpu_check.json). Seed 2026122402. Four arms, 128 tables × 8 questions per arm, 24 English and 24 Thai sentences per arm, batch size two on lookups. Replay eight prompts after restoration. Table bootstrap with 5,000 draws, seed 20261216. Multiplying the output columns of heads (29, 2) and (34, 7) by 1.5 changed 1,572,864 of 4,628,569,344 text parameters (0.0340%). First-token hits rose from 663 to 689, but both-correct code swaps fell from 395 to 390 of 512 pairs (−0.98 pp, 95% interval −2.34 to +0.20). Neighbor 391, removal 220. The independent audit reproduced paired counts and intervals. CPU replacement of the two blocks agreed on all 16 sampled predictions, with maximum absolute NLL difference 0.081 nats. The restored text state hash and original file SHA-256 matched. The 24-sentence checks are narrow regression probes.

**Upstream query patch selected on validation (exploratory).** [Pilot](runs/gemma-recall/query-pilot/report.json) · [Validation](runs/gemma-recall/query-validation/report.json) · [audit](runs/gemma-recall/audit_query.json) · [tie check](runs/gemma-recall/query-validation/tie-check.json) · [lock](runs/gemma-recall/before-upstream.sha256) · [CPU check](runs/gemma-recall/cpu_query.json). Seed 2026122403 (same checkpoint revision `433813a669639fd7eaa83155828e9000ed357d53`, 128 tables × 8 questions × 4 arms, 5,000-draw table bootstrap seed 20261216). Scaling `(23, 0)`, `(23, 6)` and `(28, 6)` by 1.5 touched 1,179,648 text parameters (0.0255%) — layers 23 and 28 are the final local sliding-attention layers before global full-attention layers 24 and 29. Both-correct swap pairs rose from 389 to 426/512 (+7.23 pp, 95% interval +5.08 to +9.38, 39 fixes / 2 regressions), 16-way 838→899, first-token 660→694, NLL 1.719→1.547. Neighbor fell to 371 (−3.52 pp) and removal fell to 144 (−47.85 pp). Language NLL changed −0.0019 (EN) and +0.0051 (TH). All four tie-breaking readings stayed positive (strict unique-winner CI +4.88 to +9.38; ties 43→29). 36 of 37 gained pairs came from Thai (`th_near` 88→99, `th_far` 64→89; `en_near` 116→116, `en_far` 121→122); English `twins=True` errors stayed 21/21 swap-partner errors.

**Free-generation and dev mechanistic checks.** [48-token free generation](runs/gemma-recall/greedy_48.json) on 32 evenly spaced validation tables (256 prompts, 128 pairs, CUDA) resolved the 12-token Thai truncation in [greedy.json](runs/gemma-recall/greedy.json): `original` reached 246/256 (120/128 pairs) by echoing `ZR-xxxx = ` on `th_far`, while `patch` improved to 250/256 (+1.56 pp, CI +0.39 to +3.13, 4 fixes / 0 regressions, all in `th_near` twins) and `neighbor` dropped to 241/256 (−1.95 pp, 0/5). [Dev head-subset ablation](runs/gemma-recall/ablation_dev.json) on seed 2026122401 found that head `(23, 0)` alone (393,216 parameters, 0.0085%) carried nearly the entire dev gain (`both` 103→114/128, +8.59 pp, NLL 1.656→1.472) vs `all_three` (111/128, NLL 1.476), while dropping `(23, 0)` stayed at 105–106/128 (NLL ≈ 1.65). [Near/far and twins query attribution](runs/gemma-recall/query_far_summary.json) confirmed `(23, 0)` and `(23, 6)` lead L24 on both `near` and `far`, found identical `(23, 0)` contribution on correct (+0.488) and failed (+0.490) `twins` pairs, and identified consistent negative query-margin heads `(26, 0)` into L29 and `(29, 0)` into L34.

**Out-of-template, cross-lingual and long-context confirmation passed.** [Runner](experiments/gemma_transfer.py) · [long-context set](examples/gemma/long_context.jsonl) · [report](runs/gemma-recall/transfer-confirmation/report.json) · [audit](runs/gemma-recall/audit_transfer.json) · [lock](runs/gemma-recall/before-transfer.sha256). Same frozen checkpoint `433813a669639fd7eaa83155828e9000ed357d53` and frozen `UPSTREAM = ((23, 0), (23, 6), (28, 6))` at gain 1.5 (zero tuning). Seed 2026122404: 32 scenarios × 2 new formats (JSON records and natural prose) × 2 distances (`near` < 512, `far` > 512 with matched facility-log filler) × 3 languages (`en`, `th`, unseen `ja`) × 2 swaps over 16 disjoint single-token city names = 768 prompts (384 pairs) per arm, plus 32-token free generation on 8 scenarios (192 prompts / 96 pairs) and teacher-forced NLL on 24 multi-paragraph passages > 600 tokens (19,378 tokens total, overall and `pos >= 512`) plus 64-token continuation 4-gram repetition on 12 passages. Passed all 9 pre-declared criteria: overall `both` rose 319→340/384 (+5.47 pp, 95% scenario-bootstrap CI +3.13 to +8.07, **21 fixes / 0 regressions**), first-token 581→643 (+8.07 pp, 62/0), NLL 1.443→1.219. Neighbor dropped to 309/384 (−2.60 pp, 0/10) and removal collapsed all three languages to 62/384 (`en` 23, `th` 22, `ja` 17). By language: `en` 122→125 (+2.34 pp), `th` 88→97 (+7.03 pp, CI +3.13 to +10.94), unseen `ja` 109→118 (+7.03 pp, CI +3.13 to +11.72); by format: JSON 150→159, prose 169→181. Free generation improved 155→165/192 (`both` 70→75/96, +5.21 pp, 6/1; `neighbor` 148/192, `both` 66/96). Long-context NLL deltas were ≤ +0.00043 overall and ≤ +0.00148 at `pos >= 512` across `en`, `th`, `ja` (threshold +0.02); mean 4-gram repetition stayed 0.0246→0.0273. Text state hash and 8-prompt replay verified rollback. Proof level: real GPU BF16 inference, pre-run SHA-256 locks verified, independent audits passed, all 129 unit tests in `python -m unittest discover -s tests` passed.

```bash
source .venv/bin/activate
python -B runs/gemma-recall/audit_query.py
python -B runs/gemma-recall/ties.py query-validation
HF_HUB_OFFLINE=1 python -u runs/gemma-recall/greedy_48.py
HF_HUB_OFFLINE=1 python -u runs/gemma-recall/ablation_dev.py
HF_HUB_OFFLINE=1 python -u runs/gemma-recall/query_far.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 python -u -m experiments.gemma_transfer --device cuda --output-dir runs/gemma-recall/transfer-confirmation
python -B runs/gemma-recall/audit_transfer.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests
```

**Single-head `(23, 0)` gain curve, suppressor falsification, and 5-task confirmation.** [Dev sweep](runs/gemma-recall/single_head_dev.json) · [Runner](experiments/gemma_single_head.py) · [report](runs/gemma-recall/single-head-confirmation/report.json) · [audit](runs/gemma-recall/audit_single_head.json) · [lock](runs/gemma-recall/before-single-head.sha256). Same frozen `google/gemma-4-E2B` checkpoint `@433813a669639fd7eaa83155828e9000ed357d53`. On open dev seed 2026122401, head `(23, 0)` alone rose monotonically across gains `1.0 → 1.25 → 1.5 → 1.75 → 2.0 → 2.5` (`both` `103 → 111 → 114 → 115 → 115 → 117/128`, NLL `1.656 → 1.307`, language NLL delta ≤ +0.007). Zeroing negative-attribution heads `(26, 0)` and `(29, 0)` hurt dev `both` (`103 → 99` alone; `114 → 110` with `(23, 0) × 1.5`).

Locked confirmation at fixed `gain = 1.5` compared `original`, `single` (`(23, 0)`, 393,216 params = 0.0085%), `upstream` (3 heads, 0.0255%), `neighbor` (`(23, 1)`), and `remove_single` (`(23, 0) × 0`) on five tasks (seeds `2026122405`–`2026122408` plus cached `Salesforce/wikitext` `wikitext-2-raw-v1` validation split `@b08601e04326c79dfdd32d625aee71d232d685c3`, 32 × 1,024-token blocks = 32,736 tokens; test split not present/closed). **`single` passed all 7/7 pre-declared criteria:**
- **5-language 16-color transfer (`en/th/ja` + unseen `ko/es`, 160 pairs):** `original` 126 → `single` **134/160** (+5.00 pp, CI +1.88 to +8.13, 8 fixes / 0 regressions; unseen `es` 19→24, `th` 19→21, `en` 29→30, `ja` 30, `ko` 29), `upstream` **132/160** (+3.75 pp, 6/0), `neighbor` 124 (−1.25 pp, 0/2), `remove_single` **56/160** (−43.75 pp, 0/70 across all 5 languages).
- **WikiText-2 validation:** `original` PPL 7.9033 (`nll_far` 1.90615) → `single` 7.9058 (+0.00032 nats overall, +0.00029 far), `upstream` 7.9090 (+0.00072 overall, +0.00026 far).
- **State updates (48 pairs) & parametric capitals (16):** `single` 48/48 (0 stale, NLL 0.833→0.762; `upstream` 47/48, 1 stale) and all arms 16/16 parametric.
- **Task boundaries:** 2-hop chained retrieval (48 pairs) showed `(23, 0)` is necessary (`31 → 16` when removed) but scaling gave no gain (`single` 30, `upstream` 31). Counterfactual overrides against strong world-knowledge priors (32 pairs) regressed under `single` (`17 → 14`, prior picks `1 → 5`) while 3-head `upstream` held/improved (`18/32`, prior picks `2`). Proof level: real GPU BF16 inference, pre-run lock + WikiText-2 parquet SHA-256 verified, rollback + 8-prompt replay verified, independent audit passed, all 134 unit tests passed.

```bash
HF_HUB_OFFLINE=1 python -u runs/gemma-recall/single_head_dev.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 python -u -m experiments.gemma_single_head --device cuda --output-dir runs/gemma-recall/single-head-confirmation
PYTHONPATH=. python -B runs/gemma-recall/audit_single_head.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests
```

**Mechanistic dissection of prior conflict, standalone report, and repo export.** [Article](docs/GEMMA-QUERY-HEADS-REPORT.md) · [dissector](runs/gemma-recall/dissect_override.py) · [DLA & anatomy output](runs/gemma-recall/override_dla.json) · [exporter](runs/gemma-recall/export_standalone.py) · [standalone bundle](runs/thetaforge-gemma-recall.zip). Same pinned `google/gemma-4-E2B` `@433813a669639fd7eaa83155828e9000ed357d53`.
- 8-subset causal ablation on recorded 64-prompt override (`rec64`, 32 pairs) and fresh 192-prompt trilingual `near`/`far` override (`fresh192`, 96 pairs, seed 2026122409): `all_three` won both outright (`rec64` 18/32 prior=2 vs `original` 17/32 prior=1 and `only_23_0` 14/32 prior=5; `fresh192` 67/96 prior=5 margin=+1.556 vs `original` 63/96 prior=6 margin=+1.517 and `only_23_0` 65/96 prior=8 margin=+1.490; `h23_6_28_6` achieved highest `fake−prior` margin +1.595, prior=4).
- Attention anatomy on EN overrides: `(23, 0)` puts 62.2% (`near`)–69.6% (`far`) mass directly on `q_country` vs 12.7%–20.9% for `(23, 6)` and 6.9%–11.8% for `(28, 6)`.
- Direct logit attribution (Attn vs MLP, layers 23–34, EN overrides): `only_23_0` injects **+0.542** prior logits via L25–29 MLPs (`L25 +0.111`, `L26 +0.072`, `L27 +0.114`, `L28 +0.173`, `L29 +0.085`; net `−0.410`); `only_23_6` dampens L27–28 MLP priors (`−0.170` MLP prior, net `+0.154`); `only_28_6` sits after L25–28 (`+0.002` total prior, `+0.181` Attn diff, net `+0.148`); `all_three` halves the MLP prior burst (`+0.542 → +0.282`) and doubles Attn `fake−prior` (`+0.165 → +0.322`, L29 Attn `+0.179` fake / `+0.000` prior). Rollback fingerprint verified.
- Standalone repository bundle `runs/thetaforge-gemma-recall.zip` (41 entries, 153,742 bytes, SHA-256 `f69d93750717ab8640722e9ebfebf447f31230cb0816aea9b41fd6965a55488b`) strips all CIFAR-10/ThetaForge dependencies via minimal pure-NumPy shims while preserving byte-identical locked scripts; isolated extraction verified all locked hashes and passed all 19 standalone tests (`test_gemma*.py` + `test_query_head_discovery.py`).

**Q1 Phase 1: Cross-lingual geometry, SVD subspace, and blind Algorithm 1.** [Geometry/SVD script](runs/gemma-recall/geometry_svd.py) · [output](runs/gemma-recall/geometry_svd.json) · [Algorithm 1](experiments/query_head_discovery.py) · [Gemma 4 blind run](runs/gemma-recall/algorithm1_gemma4_e2b.json) · [benchmark](runs/gemma-recall/algorithm1_eval.json) · [tests](tests/test_query_head_discovery.py).
- **Cross-lingual geometry (`en/th/ja/ko/es`, 16 parallel entity queries, `near`/`far`):** `(23, 0)`, `(23, 6)`, and `(28, 6)` share a cross-lingual direction (`0.773–0.944` centered cosine vs English; neighbor `(23, 1)` drops to `0.325–0.720`) while suffering distance-dependent norm attenuation in non-English prompts: distant Thai centered norm ratio drops to `0.655` in `(23, 0)` (`0.655 × 1.5 = 0.98`), `0.452` in `(23, 6)`, and `0.443` in `(28, 6)`; distant Spanish drops to `0.855` in `(23, 0)` and `0.775` in `(28, 6)`.
- **SVD low-rank causal sweep of `W_O^(23, 0)` (`1536 × 256`, effective rank 169.56) on open dev `2026122401`:** `top_16` (25.3% energy, 0.0006% of model floats) reached `both` `111/128` (+6.25 pp), `top_64` reached `112/128` (+7.03 pp, 90% of NLL drop `1.656→1.489`), `top_128` matched `full_256` (`113/128`, NLL `1.473` vs `1.471`), while `drop_top_64` (remaining 192 directions) gave only `+1.56 pp` (NLL `1.639`).
- **Blind Algorithm 1 (25.7s, zero hardcoded indices, zero gradients):** Automatically discovered readers `(19, 1)`, `(24, 3)`, `(29, 5)` and hybrid boundary query writers `(18, 7) → L19`, `(23, 0)/(23, 6) → L24`, `(28, 6)/(24, 7) → L29`; recovered `minimal_edit = [(23, 0)]` and proposed `balanced_edit = [(23, 0), (18, 7), (24, 7)]`. On unseen `fresh192` counterfactual overrides, `algo1_balanced` beat every arm (**68/96**, prior picks halved `6 → 3`, `fake−prior` margin `+1.517 → +1.909`, vs `manual_upstream` `67/96` prior `5` margin `+1.556` and `algo1_neighbor` `62/96` margin `+1.529`). Full workspace test suite passed all 137 tests.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 python -u runs/gemma-recall/geometry_svd.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 python -u -m experiments.query_head_discovery --device cuda --output runs/gemma-recall/algorithm1_gemma4_e2b.json
python runs/gemma-recall/export_standalone.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests
```

**Q1 Phase 2: Cross-model generalization, published benchmarks (XQuAD, ARC-Challenge, WikiText-2), 2-pass CAD baseline, and E2B vs E4B scaling (2026-12-25).** [Runner](experiments/cross_model_eval.py) · [E4B streamed runner](runs/gemma-recall/run_e4b_compare.py) · [manifest](runs/gemma-recall/phase2_manifest.json) · [lock](runs/gemma-recall/before-phase2.sha256) · [Qwen2.5 report](runs/gemma-recall/phase2-qwen25-1.5b/report.json) · [E2B Base report](runs/gemma-recall/phase2-gemma4-e2b/report.json) · [E2B-IT report](runs/gemma-recall/phase2-gemma4-e2b-it/report.json) · [E4B clean report](runs/gemma-recall/phase2-gemma4-e4b-clean/report.json) · [updated report](docs/GEMMA-QUERY-HEADS-REPORT.md).
- **Models & pinned revisions:** `Qwen/Qwen2.5-1.5B` `@8faed761d45a263340a0528343f099c05c9a4323` (28L pure GQA 12Q/2KV), `google/gemma-4-E2B` `@433813a669639fd7eaa83155828e9000ed357d53` (35L hybrid Base), `google/gemma-4-E2B-it` `@4adf15748de9e1a0097b6274cee9c15836c41c37` (35L hybrid Instruct; restored `<bos>` via `TemplateProcessing` so Gemma 4's attention sink is active), and `google/gemma-4-E4B` `@11b8250ef59eb3ebc5dae7b21144d7b84f2c06dd` (42L hybrid Base, 8 layers GPU-resident + 34 layers streamed per-layer).
- **Bug caught & fixed during Phase 2:** Under E4B CPU↔GPU layer streaming, `layer.to("cuda")/.to("cpu")` reallocated `o_proj.weight.data`, invalidating slice views saved before `yield` in `scale_heads`. Fixed `experiments/query_head_discovery.py` to clone originals to CPU and re-index `attn.o_proj.weight` on exit, added a reallocation regression test in `tests/test_query_head_discovery.py`, discarded the polluted E4B folder, and re-ran E4B cleanly in `runs/gemma-recall/phase2-gemma4-e4b-clean/` with `text_fingerprint` verified after Algorithm 1, after every arm, and at run end.
- **Datasets & seeds (all validation / open splits, test sets remain closed):** Locker-swap `seed 2026122410` (128 pairs), `google/xquad` `@51adfef1c1287aab1d2d91b5bead9bcfb9c68583` (`en`/`th`/`es`, 300 real Wikipedia QA items; greedy F1 on 150 for GPU-resident models, span NLL on all 300), counterfactual override `seed 2026122411` (48 trilingual pairs) + 2-pass CAD (`α = 0.5`), `allenai/ai2_arc` `@210d026faf9955653af8916fad021475a3f00453` (ARC-Challenge validation 299 items), and `Salesforce/wikitext` `wikitext-2-raw-v1` validation `@b08601e04326c79dfdd32d625aee71d232d685c3` (32,736 tokens).
- **Verified results (all blind Algorithm 1, zero gradients, bit-exact rollback verified `text_before == text_after`):**
  - `Qwen/Qwen2.5-1.5B` (Algo-1 21.9s: readers `(19,1),(20,5),(22,7)`; `min=(18,0)` at 64.3% depth, `bal=(18,0),(19,9),(18,3)`): `orig` locker 36/128, XQuAD F1 68.71% (NLL 0.653), ovr 34/48 (m +2.34), ARC 43.14%, WT 9.748 → `min` **52/128** (+12.50 pp, 17/1), F1 **69.36%** (0.637), ovr **40/48**, ARC 43.48%, WT 9.772 → `bal` **54/128** (+14.06 pp, 19/1), F1 68.88% (**0.635**), ovr **41/48** (prior 2, m +3.33), ARC **44.15%**, WT 9.825; `nbr` 37/128, ovr 29/48; `rm` **3/128** (−92%), ovr **7/48**; 2-pass CAD **29/48**.
  - `google/gemma-4-E2B` Base (Algo-1 25.7s: readers `(19,1),(24,3),(29,5)`; `min=(23,0)` at 65.7% depth, `bal=(23,0),(18,7),(24,7)`): `orig` 100/128 (`th_f=15`), XQuAD 60.78% (0.917), ovr 33/48 (prior 4), ARC 51.84%, WT 7.903 → `min` **109/128** (`th_f=21`), **61.72%** (0.901), ovr 36/48 (prior 6), ARC **53.18%**, WT 7.906 → `bal` 103/128, 61.60% (**0.859**), ovr **37/48** (prior 3, m +2.02), WT 7.918 → `manual_upstream` **110/128** (`th_f=22`, 10/0), 61.20% (0.900), ARC **53.18%**; `nbr` 96/128; `rm` **60/128** (`th_f=2`), ovr **11/48**; 2-pass CAD **29/48**.
  - `google/gemma-4-E2B-it` Instruct (Algo-1 25.1s: **exact same readers** `(19,1),(24,3),(29,5)` with amplified attn & `(23,0)` flipped from `+0.659` to `−0.287` MLP prior; `min=(18,7)`, `bal=(18,7),(19,4),(28,6)`): `orig` 125/128, XQuAD 72.46% (1.564), ovr 48/48 (m +16.35), ARC 43.48%, WT 188.66 → `bal` **127/128** (2/0), XQuAD **74.76%** (+2.30 pp), ovr 48/48 (m **+18.82**), ARC 43.48%; `nbr` 125/128; `rm` 122/128.
  - `google/gemma-4-E4B` Base (Algo-1 446.9s clean: readers `(29,2),(35,1),(41,2)`; `min=(28,3)` at 66.7% depth, `bal=(28,3),(29,4),(34,2)` — exact structural homologue to E2B): `orig` 83/128 (`th_n=21,th_f=4`), XQuAD NLL 0.879, ovr 29/48 (prior 0, m +2.72), ARC **58.53%**, WT **6.912** → `min` **95/128** (+9.38 pp, 12/0, `th_n=27,th_f=9`), XQuAD **0.863**, ovr **33/48** (m +2.94), ARC 58.19%, WT 6.923 → `bal` 85/128, XQuAD **0.784** (−0.095 nats across EN/TH/ES), ovr **35/48** (m **+3.59**), ARC 57.53%, WT 6.964; `nbr (28,4)` **83/128**, XQuAD 0.879, ovr 29/48; `rm (28,3)×0` **20/128** (−76%), XQuAD **1.073**, ovr **2/48** (−93%); 2-pass CAD **22/48**.
  - **E2B vs E4B Base verdict:** Edited `gemma-4-E2B` beats unedited `gemma-4-E4B` Base on locker (`110` vs `83/128`), override (`37` vs `29/48`), and XQuAD span NLL (`0.859` vs `0.879`), whereas E4B Base leads on ARC (`58.53%` vs `53.18%`) and WikiText-2 PPL (`6.912` vs `7.906`), and edited E4B `balanced` leads all models on XQuAD span NLL (`0.784`).

**Exploratory quantization-free KV compaction pilot (2026-12-25).** [Module](experiments/circuit_kv_compaction.py) · [tests](tests/test_circuit_kv_compaction.py) · [4× v2 report](runs/gemma-recall/kv-compaction-qwen25-4x-v2/report.json) · [8× v2 report](runs/gemma-recall/kv-compaction-qwen25-8x-v2/report.json). Tested BF16 closed-form Attention Matching (Zweiger et al., 2026) and analytical `M_{hq -> hr} = W_Q W_O` subspace projections on `Qwen/Qwen2.5-1.5B` over 16 ~1,200-token 4-needle EN/TH documents (128 queries, query-agnostic prefix compaction):
- **Positive:** Fixing nullspace shrinkage in Attention Matching by anchoring ridge least squares to `V_keep` lifted 4× BF16 compaction accuracy from `14.1%` to **`38.3%`** (`49/128` vs `streaming_local` `25.0%`, `full_kv` `98.4%`; KV cache `21.46 → 5.37 MB`, query latency `49.5 → 29.9 ms`). Adding zero-cost `1.5×` Algorithm-1 query-head scaling on top of 4× Attention Matching improved accuracy further in both languages (`minimal` `40.6%` `52/128`, `balanced` **`42.2%`** `54/128`, EN `43.8%`, TH `40.6%`).
- **Falsified hypotheses (honest negative findings):** (1) Although top-16 SVD of `M_{(18,0)->hr}` captures `75.8%–81.8%` of Frobenius energy in 19 ms, raw uncentered weight-space projections are dominated by the BOS/sink direction (`Zero-query Needle Recall@10%`: `circuit_coherent` `0.77%`, `circuit_rope_inv` `3.66%` vs `random` `9.98%` and `self_attn` `22.72%`). (2) Keeping full KV only on 3–6 layers (`algo1_reader_kv`, `top6_layers_4x`) failed (`21.1%–25.0%` at 4×, `5.5%` at 7.7×) because pure full-attention `Qwen2.5-1.5B` relies on 18+ layers (`L8, L10, L12, L14, L16, L17, L19–L23`) to match multi-token keys at distance.
- **Verification & bundle:** Rebuilt standalone bundle [runs/thetaforge-gemma-recall.zip](runs/thetaforge-gemma-recall.zip) (48 entries, 182,801 bytes, SHA-256 `d1ecd769af28091c8e454e239e8c94bbb391be74e0f7656cdc6458362fd79b51`; isolated extraction passed all 22 standalone tests and matched locked runner/data SHA-256 hashes). Full workspace suite `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests` passed **145/145** tests; proof level: real GPU BF16 inference across all 4 models with verified bit-exact rollback (`text_before == text_after`).

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 .venv/bin/python -u -m experiments.cross_model_eval --model Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --xquad-revision 51adfef1c1287aab1d2d91b5bead9bcfb9c68583 --arc-revision 210d026faf9955653af8916fad021475a3f00453 --device cuda --output-dir runs/gemma-recall/phase2-qwen25-1.5b
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 .venv/bin/python -u runs/gemma-recall/run_e4b_compare.py
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 .venv/bin/python -u -m experiments.circuit_kv_compaction --model Qwen/Qwen2.5-1.5B --revision 8faed761d45a263340a0528343f099c05c9a4323 --algo1 runs/gemma-recall/phase2-qwen25-1.5b/algorithm1.json --ratio 4.0 --n-docs 16 --device cuda --output-dir runs/gemma-recall/kv-compaction-qwen25-4x-v2
.venv/bin/python runs/gemma-recall/export_standalone.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest discover -s tests
```
