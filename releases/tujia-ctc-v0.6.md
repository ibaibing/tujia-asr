## tujia-ctc v0.6 — same inventory, training-matched silence padding

Syllable-level speech recognition for Tujia with tone marks. v0.6 keeps the
v0.4 head (932 toneless syllables + separate four-tone head) and retrains it on
re-cut audio with **≥200 ms of silence at both ends**. Inference now applies the
same 200 ms padding, so the acoustic conditions match training.

- fine-tuned `v0.3f` encoder + LayerNorm + 2× BiLSTM(256); 932-class main head
  and a 5-way tone head (`none / 55 / 35 / 21 / 53`)
- released checkpoint: **epoch 20** (last), selected on the padded test protocol
- training data: 16,278 clips / 16.5 h, re-cut with 200 ms padding and without
  sung segments; balanced sampling expands to 28,892 rows; 20 epochs
- inference metadata: `pad_sec = 0.2`, `default_blank_bias = 1.5`

The numbering skips v0.5 deliberately: v0.5 was an internal candidate
(`derived/72_asr_v05_run`) that was never packaged or published. v0.6
supersedes it.

### Evaluation

The test set is the same 840-clip field-survey set used for v0.4 (0.25 h, split
by lexical item; every test speaker also appears in training). v0.6 is scored
with the 200 ms padding it expects.

| Checkpoint | Padding | `blank_bias` | Syllable SER | Deletion |
| --- | --- | --- | --- | --- |
| v0.6 ep20 | 200 ms | 0 | **0.1962** | 1.33% |
| v0.6 ep20 | 200 ms | **1.5** | 0.2013 | **1.01%** |
| v0.6 ep20 | 200 ms | 2.0 | 0.2017 | 0.92% |
| v0.6 ep20 | none | 1.5 | 0.2174 | 1.93% |

v0.4's published 0.2132 syllable SER was measured **without** padding, so the
comparison is directional rather than directly paired. The default of 1.5 is a
deliberate trade: about half a point of SER buys a third fewer deletions, which
matters more when proofreading.

**Caveat.** The split is by lexical item; every test speaker also appears in
training. These are seen-speaker numbers, not a speaker-held-out score.

### Assets

- `tujia-ctc-0.6.tar.gz` — 18 MB, checkpoint + vocab + standalone `infer.py` +
  encoder fetch script + model card
- Encoder: `TujiaNLP/tujia-xlsr53-v03f` (same as v0.4 / v0.3, ~1.26 GB)
- Checkpoint repo: `TujiaNLP/tujia-ctc-v0.6` on Hugging Face and ModelScope
- GitHub tag: `tujia-ctc-v0.6`
