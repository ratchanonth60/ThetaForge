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

Scored once on 128 chunks (524,160 bytes) behind a [lock](../runs/hand/validation.lock). **All three criteria were met.** The text above this section is the locked protocol.

| Bits per byte | Same history as the model | Whole 5 MB file |
| --- | ---: | ---: |
| **Handwritten transformer** | **2.92** | cannot use it |
| PPMd (7-Zip, order 16) | 3.47 | 1.90 |
| gzip | 3.67 | 2.93 |
| xz | 3.72 | 2.24 |

- **Paired by chunk:** 0.75 ± 0.02 bits per byte below gzip, 0.79 ± 0.02 below xz and 0.55 ± 0.01 below PPMd. It won 126, 126 and 127 of 128 chunks. The compressors pay for real files, while the model is charged ideal code length and brings English knowledge with it.
- **Addition:** 103 of 103 with the final weights. **Merged:** practice scores are identical with and without the circuit.
- **Size:** 62,535,206 parameters, 1,086,128 of them non-zero.
- **It does not write.** Sampled text is mostly real words in no meaningful order, or a repeated loop.
- Loch Ericht reached 1.54 on the final 5 MB. That is a different range, so the scores are not directly comparable. That range is still closed here.
