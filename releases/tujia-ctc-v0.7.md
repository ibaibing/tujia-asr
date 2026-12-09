## tujia-ctc v0.7 — encoder fine-tuning + speed-perturbed training

Syllable-level speech recognition for Tujia with tone marks. v0.7 keeps the
v0.6 head (932 toneless syllables + a separate four-tone head) but fine-tunes
**all 24 transformer layers** of the encoder and expands the training audio with
pitch-preserving speed perturbation.

- new encoder: `TujiaNLP/tujia-xlsr53-v07f` (1.26 GB, 24 layers fine-tuned from
  the v0.3f encoder); **not interchangeable** with the v03f encoder used by
  v0.6 / v0.4 / v0.3
- training data: 15,584 base clips / 15.1 h, expanded to 37,882 rows / 43.8 h
  (old data 0.9× and 1.1×; field data 1.4×); two demo-song clips are included
- released checkpoint: **epoch 12**, selected on the 840-clip field set
- inference metadata: `pad_sec = 0.2`, `default_blank_bias = 1.5`

### Evaluation

The test set is the same 840-clip field-survey set used for v0.6, scored with
200 ms padding.

| Checkpoint | `blank_bias` | Syllable SER | Substitution | Deletion | Insertion |
| --- | --- | --- | --- | --- | --- |
| v0.7 ep12 | 0 | 13.33% | 11.95% | 0.97% | 0.41% |
| v0.7 ep12 | **1.5** | **13.19%** | 11.99% | **0.74%** | 0.46% |
| v0.7 ep12 | 2.0 | 13.24% | 11.99% | 0.74% | 0.51% |
| v0.6 ep20 (published) | 1.5 | 20.13% | — | 1.01% | — |

By area at bias 1.5: north 12.88%, south 14.18% (522 of 2,176 reference
syllables are southern).

**Caveat.** The 840 clips are utterance-disjoint from training, but the four
test speakers also appear in training, and the set was used to select epoch 12.
This is a seen-speaker validation score, not a blind or speaker-held-out test.
Tone accuracy still lags segmental accuracy, especially for the 53 tone.

### Assets

- `tujia-ctc-0.7.tar.gz` — 17 MB, head checkpoint + vocab + standalone
  `infer.py` + encoder fetch script + model card
- Encoder: `TujiaNLP/tujia-xlsr53-v07f` (~1.26 GB)
- Checkpoint repo: `TujiaNLP/tujia-ctc-v0.7` on Hugging Face and ModelScope
- GitHub tag: `tujia-ctc-v0.7`
