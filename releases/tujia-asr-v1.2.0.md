# tujia-asr 1.2.0

Adds the v0.6 acoustic model and makes inference match its training audio.

| | |
| --- | --- |
| Package | `tujia-asr` 1.2.0 |
| Model | `tujia-ctc-v0.6` (932 toneless syllables + 4-class tone head) |
| Demo | <https://modelscope.cn/studios/TujiaNLP/tujia-asr-demo> |

The numbering skips 0.5: that was an internal candidate, never released.
v0.6 is the next public model after v0.4.

## What changed

- **v0.6 model support.** The checkpoint declares `pad_sec = 0.2`; the loader
  pads 200 ms of silence on both sides of the waveform before feature
  extraction and maps spike times back to the unpadded timeline. Old
  checkpoints have no `pad_sec` and behave exactly as before.
- **Per-model `blank_bias` default.** A checkpoint may declare
  `default_blank_bias`; v0.6 sets 1.5 (20.13% SER, 1.01% deletions), v0.4 and
  older default to 0.0. `Settings.blank_bias` is now `None` when unspecified,
  so the checkpoint default applies; `--blank-bias` and `TUJIA_BLANK_BIAS`
  still override it.
- **Space and MCP default to v0.6.** The version dropdown adds v0.6 and keeps
  v0.4 / v0.3 / v0.2 / v0.1 selectable with their original defaults.
- **Encoder unchanged.** v0.6 uses `TujiaNLP/tujia-xlsr53-v03f`, the same
  fine-tuned encoder as v0.4 and v0.3.

## Numbers

On the 840-clip field-survey test set, with 200 ms padding:

| | Syllable SER | Deletion |
| --- | --- | --- |
| v0.6, `blank_bias=0` | **0.1962** | 1.33% |
| v0.6, `blank_bias=1.5` (default) | 0.2013 | **1.01%** |
| v0.6, no padding | 0.2174 | 1.93% |

v0.4's published 0.2132 used no padding; treat the comparison as directional.
The split is by lexical item, and test speakers also appear in training.

## Upgrade

```bash
pip install -U tujia-asr
export TUJIA_CTC_CKPT=/path/to/tujia-ctc-v0.6.pt
export TUJIA_XLSR=/path/to/tujia-xlsr53-v03f
```

Existing scripts keep working. To reproduce the previous v0.4 behaviour, point
`TUJIA_CTC_CKPT` at `tujia-ctc-v0.4.pt` and pass `--blank-bias 0`.
