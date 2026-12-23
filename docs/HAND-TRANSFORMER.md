# A transformer written by hand

Protocol written 2026-12-23, before any validation score. It returns to the idea in [Vals AI's Loch Ericht report](https://www.vals.ai/research/hand-built-language-model): the computation itself lives in the weights of an ordinary transformer. The earlier [rule compiler](RULE-COMPILER.md) only checks ranges, and Python does the measuring.

## Rules

- **Engine:** [hand_transformer.py](../experiments/hand_transformer.py) is a decoder-only transformer over bytes: embeddings, causal softmax attention, ReLU MLPs, residual sums and an output matrix. It has no branch for any task. NumPy only.
- **Weights:** [hand_model.py](../experiments/hand_model.py) writes every number from a formula or a stated belief. No gradients, fitting, automatic search, pretrained weights or counts from any text. At most 100 million parameters, zeros included.
- **One model:** addition and text share one set of weights.
- **Changes:** weights may be redesigned by hand after reading results on practice text. Every such change is logged below.

## Data

[enwik8](https://mattmahoney.net/dc/textdata.html), SHA-1 `57b8363b814821dc9d47aa4d41f58733519076b2`. Text is scored in separate chunks of 4,095 bytes after a start token, with no memory between chunks.

| Bytes | Use |
| --- | --- |
| 0–90 MB | Practice: 16 evenly spaced chunks |
| 90–95 MB | Validation: 128 evenly spaced chunks, scored once, after the design is final |
| 95–100 MB | **Closed.** The report's test range. Not scored without approval |

## Success

1. **Addition:** every problem correct, for operands of 1–120 digits, including unequal lengths and long carries.
2. **Text:** fewer bits per byte on validation than gzip and xz **restarted on the same chunks**, which see the same history as the model. Whole-file results are reported too, but those programs remember far more text.
3. **Merged:** the text score is the same with and without the addition circuit. Text that really contains `digits+digits=` may differ, because the circuit then answers the sum.

## Version 1

Four attention layers and three MLP layers, 50,641,914 parameters, 39,204 of them non-zero. Built in under a second.

- **Addition:** a pointer to the last `+` and `=` lets two heads fetch column k of each number. An MLP adds them and writes one silent token per column, from the right, then a head reads those tokens back in reverse. Correct on 103 of 103 sums of up to 120 digits, including all-9 carries, unequal lengths and sums inside text.
- **Copying:** six heads gather the last six bytes. One head then finds earlier places that followed the same bytes, weighted by how many match, and averages what came next. When nothing matches, a typed table of beliefs about which kind of byte follows which takes over. An MLP turns probabilities into logits with a piecewise-linear logarithm.
- **Practice, 16 chunks:** **3.53 bits per byte** (standard error 0.12). gzip restarted on the same chunks takes 3.70, xz 3.68 and bzip2 3.82.
- **Where bits go:** first letters of words cost 6.2 bits each, a quarter of all bits. Punctuation and markup cost 4.5. Text already on the page costs almost nothing.
- **Next:** a typed word list and spelling rules for words not yet on the page.

## Version 2: cautious copying

One lone 4-byte match used to get 92% of the trust, so a wrong copy was expensive. It now gets even odds, and the typed beliefs always keep a 25% share. The first letter of a word has its own typed tiers. A false start of the addition circuit now costs about 30 bits per byte at most, down from about 170. Addition was still 103 of 103.

PPMd, restarted on every chunk, was added as a reported comparison. The declared criterion stays gzip and xz.

## Version 3: typed words

[786 words and markup strings](../experiments/hand_words.py), typed from general knowledge in three coarse tiers, become 2,430 prefixes with one neuron or two each. A neuron fires only when every letter so far matches, and moves part of the belief share to the letters that continue a listed word. Beliefs were added for the byte after `, . [ ] ' = &`. After the practice run below, one wiring fault was fixed: a capitalised word stopped matching at its seventh letter.

| Practice, bits per byte | 16 chunks | 48 chunks |
| --- | ---: | ---: |
| Version 1 | 3.530 | |
| Version 2 | 3.514 | 3.482 |
| Version 3, before the fix | 3.031 | **2.969** |
| PPMd restarted | | 3.476 |
| gzip restarted | | 3.680 |
| xz restarted | | 3.703 |

Version 3 with the fix is the design that goes to validation.

## Validation, 2026-12-23

Scored once on 128 chunks (524,160 bytes) behind a [lock](../runs/hand/validation.lock). The text above this section is the locked protocol.

**Correction found while building v5.** The original runner labelled its per-chunk zlib and LZMA-Alone streams as gzip and xz. The table below names the actual per-chunk streams. The whole-file column retains the original reported gzip and xz values. The exact gzip/xz validation criterion was never checked with those containers. We kept the original report and left validation closed. PPMd and the model scores are unaffected.

| Bits per byte | Same history as the model | Whole 5 MB file |
| --- | ---: | ---: |
| **Handwritten transformer** | **2.92** | cannot use it |
| PPMd (7-Zip, order 16) | 3.47 | 1.90 |
| zlib per chunk, gzip whole | 3.67 | 2.93 |
| LZMA-Alone per chunk, xz whole | 3.72 | 2.24 |

- Paired by chunk, the model was 0.75 ± 0.02 bits per byte below zlib, 0.79 ± 0.02 below LZMA-Alone and 0.55 ± 0.01 below PPMd. It won 126, 126 and 127 of 128 chunks. The compressors pay for real streams, while the model is charged ideal code length and brings English knowledge with it.
- **Addition:** 103 of 103 with the final weights. **Merged:** practice scores are identical with and without the circuit.
- **Size:** 62,535,206 parameters, 1,086,128 of them non-zero.
- **It does not write.** Sampled text is mostly real words in no meaningful order, or a repeated loop.
- Loch Ericht reached 1.54 on the final 5 MB. That is a different range, so the scores are not directly comparable. That range is still closed here.

## Version 4: a larger word list, after validation

Validation is now known, so these changes are judged on practice text only. The validation score of 2.92 belongs to version 3 (commit `080dc4e`), and its lock no longer matches the current files.

- **Narrower stream:** registers for the second to sixth byte back keep printable ASCII and newline and lump the rest, so the width fell from 2,409 to 1,614. Each word neuron got cheaper, and every test still passed.
- **Words:** 3,546 more words typed in a fourth tier (weight 0.6), and one spelling rule: a plain plural "s" is a quarter as likely as the word itself, except after s, x, z, ch, sh and y. The 4,332 typed words and 2,585 plurals become 14,028 prefixes. Some rule-made plurals are not real words.
- **Size:** 76,787,097 parameters, 4,149,328 of them non-zero.

| Practice, 48 chunks | Bits per byte |
| --- | ---: |
| Version 3 | 2.965 |
| **Version 4** | **2.728** |
| PPMd restarted | 3.476 |

Paired by chunk, version 4 needs 0.237 ± 0.010 bits per byte less than version 3, and it is better on all 48 chunks. Addition is still correct on 103 of 103 new sums.

## Version 5 experiment

The v4 snapshot is saved [locally](../runs/hand/v4/experiments/). Its 48-chunk replay matched every byte of the original report. Before changing attention, we fixed word starts at BOS, added spelling preferences and regular inflections, and gave common function words their own tiers and word endings. An existing boundary test caught an overly broad prior after `h`. The [revised spelling model](../runs/hand/practice-v5-orthography.json) scored 2.694 against 2.812 on the same 16 practice chunks, better on 16/16.

### Plan before the memory experiment

Can a smaller transformer use a name it saw once after its punctuation and capitalisation change? Compare v4, the new model, and the new model with the new word memory disconnected. Keep the same NumPy engine, six layers including addition, 4,096 positions and every parameter in the budget. Targets are lower practice bits per byte and fewer total parameters than v4, and better exact name completion with memory than without it.

- Use the original 48 practice chunks. The 16 development chunks are every third chunk in this set. Do not reopen validation or the final 5 MB.
- Generate 100 nine-letter strings from uniform lowercase ASCII with Python seed 20261223. Write each title-cased inside brackets and then give the first three lowercase letters after a space. Score the remaining six letters by greedy exact match and bits per byte. Use a different name with the same initial three letters as a counterfactual and check whether the prediction follows the supplied spelling. Also measure the same completion without a prior mention.
- Check 100 random additions with operand lengths 1–120, seed 20261224, plus zero and two carry cases at 120 digits. Check that disconnecting the solver preserves the text score.

These are open development probes. They do not establish a score against Loch Ericht or general language understanding.

### Writing the weights

[The tiny lookup transformer](../experiments/hand_lookup.py) has two heads in two layers. All 240 entries, including the zeros, are written out. The input contains two pairs using A, B, C and D once each, followed by either key. The first head copies the preceding symbol and its square. The second head reads the symbol following the requested key.

```bash
python -m experiments.hand_lookup "AC BD A"  # C
python -m experiments.hand_lookup "AD BC A"  # D
```

For a query symbol x and a preceding symbol y, the second head builds Q = (80x, −40) and K = (y, y²). Their dot product equals 40x² − 40(x − y)². The first term is constant across candidates, so an exact match wins by at least 40. V and O copy the matched value r. The output score 2rc − c² picks the nearest symbol c. All 24 permutations × 2 queries pass. With the second output matrix zeroed, the answer falls back to the start symbol.

The [byte model](../experiments/hand_model.py) uses the same [unchanged NumPy engine](../experiments/hand_transformer.py). Its weights are written by formulas and [hand-authored spelling and phrase tables](../experiments/hand_words.py). The engine sees only arrays. This follows the construction rules in the [Loch Ericht report](https://www.vals.ai/research/hand-built-language-model). Our experiment measures how much storage the circuits need and what changes when we disconnect them. The reported 1.54 for Loch Ericht used a different range.

- Each of 16 recent bytes has a lowercase code, its square and separate flags for letters and case. Each comparison uses the same squared-distance identity. Four heads recall exact contexts of 3, 4, 8 and 16 bytes. Two more recognise recurring shapes such as two brackets followed by two lowercase letters.
- The word head compares up to eight contiguous ASCII letters, folding case and ignoring punctuation before the word. A ReLU gate zeros everything beyond the word boundary. A three-letter match ties a single earlier occurrence with the start token, which represents abstention. Longer prefixes increase trust.
- The dictionary has 4,378 distinct typed entries including verb stems, 7,026 after inflections, and 205 word pairs. A matching prefix writes only its continuations and a single amount to deduct from the fallback distribution. Sharing that deduction across all 256 bytes saves millions of nonzero weights.
- The byte model has six layers, 22 heads, width 779, 39,876,830 parameters and 422,144 nonzero entries. There is no trained checkpoint or corpus-derived frequency table.

### Evidence

On `[[Zorvantis]] is a town. In zor`, the word head splits attention equally between the start token and the earlier `v`. It contributes 1.25 units of evidence for `v`. Setting **only its output matrix** to zero lowers the final probability of `v` from 50.60% to 0.16%. Replacing the name with `Zorbendel` changes the completion to `bendel`. [Weight intervention](../runs/hand/v5b/head.json) · [reproduction](../runs/hand/inspect_head.py)

| Development step | Bits/byte on the same 16 practice chunks |
| --- | ---: |
| v4 | 2.812 |
| Word boundaries, tiers and spelling | 2.694 |
| Exact suffixes and word memory | 2.742 |
| Recurring shapes and stronger one-mention recall | 2.657 |
| Pairs and markup | 2.527 |
| Word endings, articles and bracket state | 2.509 |
| v5b with spelling for unlisted stems | 2.505 |

The first compact version lost accuracy on varied markup. Shape matching recovered it. A greedy sample completed `New` as `Yorkshire`, so the pair circuit and test now include a final space. In [v5](../runs/hand/v5/check.json), `-ous` caused a premature space after the first three letters of a made-up name. Version 5b requires a preceding letter for word-final suffixes. These revisions used practice feedback.

| Same 48 chunks, 196,560 bytes | Bits/byte |
| --- | ---: |
| [v4 replay](../runs/hand/v4/replay.json) | 2.728 |
| [v5b without word memory](../runs/hand/v5b/without-word-memory.json) | 2.477 |
| [v5b](../runs/hand/v5b/practice.json) | **2.446** |
| PPMd, order 16, 256 MiB | 3.476 |
| gzip | 3.703 |
| bzip2 | 3.742 |
| xz | 3.793 |

The paired reduction was **0.282 ± 0.010** bits per byte (standard error over chunks), or 10.33%. V5b used 48.07% fewer parameters. It improved 47 chunks and lost 0.021 bits per byte on the other one. The 32 chunks outside the 16-chunk development subset averaged 2.417 against 2.686. All 48 are practice data. The model won all 48 comparisons against each restarted compressor, comparing ideal code lengths with compressed streams and excluding model storage.

The word head and its gates account for 470,551 entries, of which 805 are nonzero. Connecting them saved **0.0308 ± 0.0024** bits per byte, a gain on every chunk. The rest of the v4-to-v5b improvement includes several changes made together. [Arithmetic](../runs/hand/v5b/check.json) passed 103/103 including the complete silent-token sequence. [Disconnecting the solver](../runs/hand/v5b/without-solver.json) left all 48 losses identical.

| Synthetic practice | v4 | v5b without word memory | v5b |
| --- | ---: | ---: | ---: |
| Exact six-letter suffix | 0/100 | 0/100 | 100/100 |
| Changed suffix under the same prefix | 0/100 | 0/100 | 100/100 |
| No earlier mention | 0/100 | 0/100 | 0/100 |
| Different case and a distractor inside another word | 0/150 | 0/150 | 150/150 |

After freezing the arrays we drew [1,000 more names](../runs/hand/v5b/fresh-names.json) with seed 20261226. The model completed **998/1,000**. An [independent replay](../runs/hand/v5b/replay.json) generated each of the original 200 suffixes one token at a time. It recomputed all 48 text losses directly from the exported arrays using log-sum-exp, with a maximum difference of 3.64 × 10⁻¹² bits per chunk, and checked the gzip and xz round trips.

The [additional probe](../runs/hand/v5b/stress.json) used seed 20261225 and 50 queries per case pattern. When **two** names started with the same prefix, v5b completed the first name only 42/150 times. There was no clue to distinguish them. Without a prior mention, random suffixes cost more with v5b than with v4 (6.91 versus 5.65 bits per byte). English spelling assumptions hurt on random letters. Long greedy continuations still repeat. The model is a specialised byte predictor with an addition circuit.

### Try it

Run from the repository root with Python 3.10+ and NumPy. Only scoring needs the local enwik8 file and 7-Zip. The scorer uses the Linux `fork` start method. Keep the trailing space inside the quotes for phrase examples.

```bash
export OPENBLAS_NUM_THREADS=2
python -m experiments.hand_model complete "[[Zorvantis]] is a town. In zor" --limit 6
python -m experiments.hand_model complete "[[Zorbendel]] is a town. In zor" --limit 6
python -m experiments.hand_model complete "United " --limit 7
python -m experiments.hand_model complete "123456789+987654321="
python -m unittest discover -s tests -p 'test_hand_transformer.py'
python -m experiments.hand_model score practice --chunks 48 --workers 5
python -m experiments.hand_model score practice --chunks 48 --workers 5 --without-word-memory
python -m experiments.hand_model score practice --chunks 48 --workers 5 --without-solver
```

The [local bundle](../runs/thetaforge-hand.zip) includes both models, [matrix files](../runs/hand/v5b/arrays.json), probes and practice reports. The large model has 106 NumPy arrays. Its compressed file occupies 904,413 bytes because most weights are zero. The dense float64 weights occupy about 319 MB in memory before activations.
