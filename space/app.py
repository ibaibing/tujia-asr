#!/usr/bin/env python3
"""土家语语音转写台 —— Gradio 应用（Hugging Face Spaces / ModelScope 创空间通用）。

设计要点
--------
低资源语言不可能做到全自动正确，所以界面把「不确定」显式化：
每个音节都带置信度，低置信度标黄，用户可以直接看到模型在哪里没把握。

模型不在浏览器里跑：启动时把编码器与 CTC 头拉到容器本地，CPU 常驻推理。

两种入口，同一套推理
--------------------
1. 网页 UI：上传/录音，返回渲染好的音节、明细表与纯文本。
2. MCP / HTTP API：``transcribe`` 只收字符串，返回 JSON。手机客户端把音频编码成
   ``data:audio/...;base64,...`` 传进来，不依赖容器去下载 URL——创空间的
   ``ms.show`` 文件域名对非浏览器 UA 返回 403，容器自己拉不到。
"""
from __future__ import annotations

import base64
import html
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

import gradio as gr

from ipa_kb import IPA_CSS, IPA_HTML, IPA_JS
from demo_nav import NAV_CSS, nav_html

# Gradio 6 / gradio_client 1.x 的 schema 解析 bug：Audio / File 组件的
# additionalProperties 是 bool，get_api_info() 会抛 TypeError，导致 /info 返回 500、
# 前端组件初始化失败。这里在解析失败时返回空文档——界面与事件交互不依赖它。
import gradio.blocks as _gr_blocks  # noqa: E402

_orig_api_info = _gr_blocks.Blocks.get_api_info


def _safe_api_info(self, *args, **kwargs):
    try:
        return _orig_api_info(self, *args, **kwargs)
    except Exception:  # noqa: BLE001
        return {"named_endpoints": {}, "unnamed_endpoints": {}}


_gr_blocks.Blocks.get_api_info = _safe_api_info

HERE = Path(__file__).resolve().parent

# 版本注册表：页面下拉框的条目。切换版本会重新加载该版本的编码器与 CTC 头，
# 不共享实例——v0.3 / v0.4 虽然共用同一个编码器仓库，但头与词表不同，
# 共享反而容易把参数和词表搅在一起。
MODELS: dict[str, dict] = {
    "v0.7": {
        "label": "v0.7 · 840 最优（推荐）",
        "ckpt": "TujiaNLP/tujia-ctc-v0.7",
        "enc": "TujiaNLP/tujia-xlsr53-v07f",
        "blank": 1.5,
        # v0.7 在 v0.6 头的基础上把编码器 24 层全部微调，并用变速数据扩增；
        # 推理协议与 v0.6 相同：两端补 200 ms 静音、输出密度 1.5。
        "note": "v0.7：840 验证 SER 13.19%（补 200ms、密度 1.5）；需要新的 v07f 编码器。",
    },
    "v0.6": {
        "label": "v0.6 · 去调 933 类",
        "ckpt": "TujiaNLP/tujia-ctc-v0.6",
        "enc": "TujiaNLP/tujia-xlsr53-v03f",
        "blank": 1.5,
        # v0.6 的训练切片两端带 >=200 ms 静音，权重里已声明推理时要补同样的
        # 静音（pad_sec=0.2）与推荐输出密度 1.5；这里只同步界面默认值。
        "note": "v0.6：与训练一致的 200 ms 两端静音 + 输出密度 1.5；漏字更少。",
    },
    "v0.4": {
        "label": "v0.4 · 去调 933 类",
        "ckpt": "TujiaNLP/tujia-ctc-v0.4",
        "enc": "TujiaNLP/tujia-xlsr53-v03f",
        "blank": 0.0,
        # v0.4 的删除率只有 0.6%，不需要靠压低 blank 防止整段消失；
        # 默认 0.0，避免调高后多出噪声音节。
        "note": "v0.4：删除率约 0.6%，日常转写用这个；输出密度建议 0.0。",
    },
    "v0.3": {
        "label": "v0.3 · 带调 1199 类（保守）",
        "ckpt": "TujiaNLP/tujia-ctc-v0.3",
        "enc": "TujiaNLP/tujia-xlsr53-v03f",
        "blank": 1.0,
        # v0.3 在弱音与连读处过量输出 blank（删除率 41%、长度只有参考的 62%）；
        # 压 1.0 后删除率降到 31%，SER 只差 0.6 个点。
        "note": "v0.3：弱读与连读处容易吞音，输出密度建议 1.0；标签带调号。",
    },
    "v0.2": {
        "label": "v0.2 · 带调 709 类（旧版）",
        "ckpt": "ibaibing/tujia-ctc-0.2",
        "enc": "TujiaNLP/tujia-xlsr53-ft",
        "blank": 0.0,
        "note": "v0.2：带调 709 类，编码器是另一套 5 分片权重，仅供对比。",
    },
    "v0.1": {
        "label": "v0.1 · 去调 264 类（旧版，无调号）",
        "ckpt": "ibaibing/tujia-ctc-0.1",
        "enc": "facebook/wav2vec2-xlsr-53-espeak-cv-ft",
        "blank": 0.0,
        "note": "v0.1：去调 264 类、原始 XLSR-53 编码器；输出没有调号，仅作历史对比。",
    },
}
# 空间环境变量仍可覆盖默认版本（自定义权重调试用）。
_ENV_CKPT = os.environ.get("TUJIA_CTC_REPO", "")
if _ENV_CKPT:
    MODELS["custom"] = {
        "label": "自定义（环境变量）",
        "ckpt": _ENV_CKPT,
        "enc": os.environ.get("TUJIA_ENC_REPO", "TujiaNLP/tujia-xlsr53-v03f"),
        "blank": float(os.environ.get("TUJIA_BLANK_BIAS") or 0.0),
        "note": "由 TUJIA_CTC_REPO / TUJIA_ENC_REPO 指定。",
    }
    DEFAULT_MODEL = "custom"
else:
    DEFAULT_MODEL = next(iter(MODELS))
MODEL_CHOICES = [(spec["label"], key) for key, spec in MODELS.items()]
DEFAULT_BLANK_BIAS = MODELS[DEFAULT_MODEL]["blank"]
os.environ.setdefault("TUJIA_BLANK_BIAS", str(DEFAULT_BLANK_BIAS))

SCHEMA_VERSION = 1
WINDOW_SEG = 10.0       # 分窗解码的窗长（秒）
WINDOW_SEARCH = 2.0     # 相邻窗重叠（秒）
MAX_SEC = 300.0         # 单次请求上限：超过则只处理前 5 分钟
MAX_B64_BYTES = 8 << 20  # data URL 解码后的上限：平台网关对请求体有限制
MAX_URL_BYTES = 24 << 20  # 服务端自己下载 URL 时的上限
LOW_CONF = 0.55         # 低于此分数的音节标黄
PAUSE_SENT = 1.5        # 音节间停顿超过此秒数视为句末
PAUSE_CLAUSE = 0.45     # 超过此秒数视为分句（气口）

# 识别前变速：只改变时长、不改变音高，仍然只解码一次。
SPEED_CHOICES = [
    ("原速（1.0×）", 1.0),
    ("放慢到 0.9×", 0.9),
    ("放慢到 0.8×", 0.8),
    ("放慢到 0.75×", 0.75),
    ("加快到 1.1×", 1.1),
    ("加快到 1.25×", 1.25),
]
DEFAULT_SPEED = 1.0

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36"
)
MIME_EXT = {
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/wave": ".wav",
    "audio/mpeg": ".mp3", "audio/mp3": ".mp3", "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a", "audio/aac": ".aac", "audio/flac": ".flac",
    "audio/ogg": ".ogg", "audio/webm": ".webm", "audio/amr": ".amr",
}

SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
TONE_RE = re.compile(r"(\d+)$")
_front = None
_front_key = None
_lock = threading.Lock()


def _snapshot(repo: str) -> str:
    """优先 ModelScope（国内快），失败回退 Hugging Face。"""
    try:
        from modelscope.hub.snapshot_download import snapshot_download
        return snapshot_download(repo)
    except Exception:
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=repo)


def _resolve(env_dir: str, repo: str) -> str:
    """本地目录优先（调试用），否则从模型仓库拉取。"""
    d = os.environ.get(env_dir, "")
    if d and Path(d).is_dir():
        return d
    return _snapshot(repo)


def get_front(model_name: str | None = None):
    """按版本取模型；版本一换就丢弃旧实例、重新加载（不共享编码器）。"""
    global _front, _front_key
    name = model_name if model_name in MODELS else DEFAULT_MODEL
    spec = MODELS[name]
    key = (spec["ckpt"], spec["enc"])
    if _front is not None and _front_key == key:
        return _front
    if name == DEFAULT_MODEL:
        # 本地调试时允许用环境变量直接指向目录，其余版本一律从仓库拉取。
        ckpt_dir = _resolve("TUJIA_CTC_DIR", spec["ckpt"])
        enc_dir = _resolve("TUJIA_ENC_DIR", spec["enc"])
    else:
        ckpt_dir = _snapshot(spec["ckpt"])
        enc_dir = _snapshot(spec["enc"])
    ckpt = next(Path(ckpt_dir).rglob("*.pt"), None)
    if ckpt is None:
        raise FileNotFoundError(f"{spec['ckpt']} 里没有 .pt 权重")
    from tujia_asr.ctc import CtcFront
    # 用 CtcFront.get 而不是直接构造：lattice() 内部还会再取一次单例，
    # 这里必须让单例指向当前版本，否则会多加载一份权重。
    _front = CtcFront.get(ckpt=str(ckpt), encoder=enc_dir, device="cpu")
    _front_key = key
    return _front


# ── 音频入口 ────────────────────────────────────────────────────────────────

def _temp_with(suffix: str) -> str:
    fd, path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    return path


def _mime_ext(header: str) -> str:
    """``data:audio/wav;base64`` → ``.wav``；未知类型按 wav 处理。"""
    mime = header.split(";")[0].split(":")[-1].strip().lower()
    return MIME_EXT.get(mime, ".wav")


def _fetch_audio(src: str) -> tuple[str, bool]:
    """data URL / http(s) URL / 本地路径 → (本地文件, 是否临时文件)。

    MCP 客户端应当传 data URL：容器没有公网出口，``ms.show`` 的文件域名还会
    对非浏览器 UA 返回 403，让服务端去下载 URL 十有八九失败。
    """
    src = (src or "").strip()
    if not src:
        raise ValueError("没有收到音频")

    if src.startswith("data:"):
        header, _, payload = src.partition(",")
        try:
            data = base64.b64decode(payload, validate=False)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"base64 解码失败：{exc}") from exc
        if not data:
            raise ValueError("base64 内容为空")
        if len(data) > MAX_B64_BYTES:
            raise ValueError(
                f"data URL 超过 {MAX_B64_BYTES >> 20} MB（约 3 分钟 16 kHz wav）；"
                "请切片，或压成 m4a/opus 再传")
        path = _temp_with(_mime_ext(header))
        Path(path).write_bytes(data)
        return path, True

    if src.startswith(("http://", "https://")):
        import requests

        r = requests.get(src, timeout=60, headers={"User-Agent": BROWSER_UA})
        r.raise_for_status()
        if len(r.content) > MAX_URL_BYTES:
            raise ValueError(f"音频超过 {MAX_URL_BYTES >> 20} MB，请先压缩或切片")
        suffix = Path(src.split("?")[0]).suffix or ".wav"
        path = _temp_with(suffix)
        Path(path).write_bytes(r.content)
        return path, True

    p = Path(src).expanduser()
    if not p.is_file():
        raise ValueError(f"找不到音频文件：{src}")
    return str(p), False


def _to_wav16k(path: str, max_sec: float) -> str:
    """统一成 16 kHz 单声道；超过上限只取前 max_sec 秒。"""
    import librosa
    import soundfile as sf

    dur = None if not max_sec or max_sec <= 0 else float(max_sec)
    try:
        y, _ = librosa.load(path, sr=16000, mono=True, duration=dur)
    except Exception as exc:  # noqa: BLE001
        detail = str(exc) or type(exc).__name__
        raise ValueError(
            f"无法解码音频（{Path(path).suffix or '未知格式'}）：{detail}。"
            "请确认是 wav / mp3 / m4a / flac。"
        ) from exc
    out = _temp_with(".wav")
    sf.write(out, y, 16000)
    return out


def _speed_wav(path: str, speed: float) -> tuple[str, float]:
    """按 speed 变速不变调，返回 (音频路径, 实际生效的速度)。

    优先 ffmpeg atempo（WSOLA，语音瞬态更自然），没有 ffmpeg 时退回
    librosa 的相位声码器。两种方式都不改变音高，避免把声调改掉。
    变速失败或音频太短时返回原音频和 1.0，让识别按原速继续。
    """
    if abs(speed - 1.0) < 1e-6:
        return path, 1.0
    out = _temp_with(".wav")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-y", "-loglevel", "error",
               "-i", path, "-filter:a", f"atempo={float(speed):g}",
               "-ar", "16000", "-ac", "1", out]
        try:
            ok = subprocess.run(cmd, capture_output=True, text=True,
                                timeout=120).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        if ok:
            return out, float(speed)
    try:
        import librosa
        import soundfile as sf

        y, _ = librosa.load(path, sr=16000, mono=True)
        if len(y) < 2048:  # 太短的片段不做相位声码器，避免抛错
            raise ValueError("audio too short")
        y = librosa.effects.time_stretch(y, rate=float(speed))
        sf.write(out, y, 16000)
        return out, float(speed)
    except Exception:  # noqa: BLE001
        try:
            os.unlink(out)
        except OSError:
            pass
        return path, 1.0


def _retime(result: dict, speed: float) -> None:
    """把变速后的时间戳换算回原始音频时间。"""
    if abs(speed - 1.0) < 1e-6:
        return
    for it in result["items"]:
        for key in ("start", "end"):
            if key in it:
                it[key] = round(float(it[key]) * speed, 2)
    for w in result["words"]:
        for key in ("t0", "t1"):
            if key in w:
                w[key] = round(float(w[key]) * speed, 2)
    meta = result["meta"]
    meta["duration"] = round(float(meta.get("duration") or 0.0) * speed, 2)


# ── 推理 ────────────────────────────────────────────────────────────────────

def _syllables(spikes: list[dict]) -> list[dict]:
    """把 phone 级条目合并回音节（分窗解码返回的是逐音素）。"""
    items: list[dict] = []
    for s in spikes:
        if s.get("is_boundary"):
            if items and not items[-1].get("boundary"):
                items.append({"boundary": True, "start": s["start"], "end": s["end"]})
            continue
        syl = s.get("syl") or ""
        if not syl:
            continue
        tone = s.get("tone") or ""
        if (items and not items[-1].get("boundary")
                and items[-1]["syl"] == syl
                and abs(items[-1]["end"] - s["start"]) < 0.02):
            items[-1]["end"] = s["end"]
            items[-1]["score"] = min(items[-1]["score"], s.get("score", 0.0))
            continue
        items.append({
            "syl": syl,
            "tone": tone,
            "score": float(s.get("score") or 0.0),
            "tone_conf": float(s.get("tone_conf") or 0.0),
            "start": s["start"],
            "end": s["end"],
            "boundary": False,
        })
    return items


_LEX = None


def _get_lexicon():
    """线上只加载公开词表（tujia-open-core 北部行）；失败返回 None。"""
    global _LEX
    if _LEX is not None:
        return _LEX or None
    try:
        from tujia_nlp.lexicon import pack_entries
        from tujia_asr.lexicon import Lexicon

        entries = pack_entries(variety="north")
        for e in entries:
            e.setdefault("source", "tujia-open-core")
        _LEX = Lexicon(entries)
    except Exception:  # noqa: BLE001
        _LEX = False
    return _LEX or None


def _segment(spikes: list[dict]) -> list[dict]:
    """与命令行同一条切分链路：词表约束 DP + 拼写校正。

    页面早期直接用 `_syllables()` 合并原始 phone，结果比命令行多出一批
    artifact（同一音节被拆成多个）。这里改为调用 `tujia_asr.syllabify`，
    与 `tujia-asr` CLI 保持一致；拿不到词表时退回声学合并。
    """
    lex = _get_lexicon()
    if lex is None:
        return _syllables(spikes)
    try:
        from tujia_asr import postprocess, syllabify

        toks, _unknown = syllabify.segment(spikes, lex)
        toks, _report = postprocess.fix(toks)
    except Exception:  # noqa: BLE001
        return _syllables(spikes)

    phones = [s for s in spikes if not s.get("is_boundary")]
    out = []
    for t in toks:
        i, j = int(t.get("i") or 0), int(t.get("j") or 0)
        span = [p.get("score") for p in phones[i:j] if p.get("score") is not None]
        out.append({
            "syl": t.get("shape") or t.get("ipa") or "",
            "tone": None if t.get("model_tone") is None else str(t.get("model_tone")),
            "score": round(float(min(span)), 3) if span else 0.0,
            "tone_conf": round(float(t.get("model_tone_conf") or 0.0), 3),
            "start": round(float(t["t0"]), 2),
            "end": round(float(t["t1"]), 2),
            "boundary": False,
        })
    return out


def _words_and_coverage(syls: list[dict]) -> tuple[list[dict], dict]:
    """音节 → 词表内核心词 + 未收录片段；词表外一律不猜。"""
    lex = _get_lexicon()
    if not lex or not syls:
        return [], {"syllables": len(syls), "in_lexicon": 0, "ratio": 0.0}
    from tujia_asr.decode import segment_words

    toks = [{"shape": it["syl"], "tone": it["tone"],
             "t0": it["start"], "t1": it["end"]} for it in syls]
    ws = segment_words(toks, lex)
    covered = set()
    out = []
    for w in ws:
        covered.update(range(w["token_i"], w["token_j"]))
        out.append({
            "t0": round(w["t0"], 2), "t1": round(w["t1"], 2),
            "ortho": w["ortho"], "ipa": w["ipa"], "han": w.get("han") or "",
            "pos": w.get("pos") or "", "source": w.get("source") or "",
            "tier": w.get("tier"), "in_lexicon": True,
        })
    # 连续未命中音节合成一段「未收录」，明确不释义
    span = []
    for i, t in enumerate(toks):
        if i in covered:
            if span:
                out.append(_unknown(span, toks))
                span = []
        else:
            span.append(i)
    if span:
        out.append(_unknown(span, toks))
    out.sort(key=lambda w: w["t0"])
    return out, {"syllables": len(toks), "in_lexicon": len(covered),
                 "ratio": round(len(covered) / len(toks), 3)}


def _unknown(idx: list[int], toks: list[dict]) -> dict:
    return {
        "t0": round(toks[idx[0]]["t0"], 2), "t1": round(toks[idx[-1]]["t1"], 2),
        "ortho": "", "ipa": " ".join(_tones(toks[i]) for i in idx),
        "han": "", "pos": "", "source": "", "tier": None, "in_lexicon": False,
    }


def _run(path: str, blank_bias: float = DEFAULT_BLANK_BIAS,
         tone_correct: bool = True, low_conf: float = LOW_CONF,
         model_name: str | None = None, speed: float = 1.0) -> dict:
    from tujia_asr.ctc import lattice

    name = model_name if model_name in MODELS else DEFAULT_MODEL
    with _lock:  # CtcFront 是单例，参数改在实例上，串行化避免并发用户互相覆盖
        front = get_front(name)
        front.blank_bias = float(blank_bias)
        front.tone_force = bool(tone_correct)
        # lattice() 内部会再调一次 CtcFront.get()，必须把路径传进去，
        # 否则它会认为 ckpt 未指定而抛 FileNotFoundError。
        res = lattice(path, seg=WINDOW_SEG, search=WINDOW_SEARCH,
                      ckpt=front.ckpt_path, encoder=front.encoder_arg,
                      device=str(front.device),
                      settings=SimpleNamespace(blank_bias=float(blank_bias)))

    items = _segment(res["spikes"])
    syls = [it for it in items if not it.get("boundary")]
    enc = str(getattr(front, "xlsr_path", "") or MODELS[name]["enc"])
    meta = {
        "model_version": name,
        "model": res.get("model") or Path(front.ckpt_path).name,
        "encoder": Path(enc).name if os.path.sep in enc else enc,
        "duration": round(float(res.get("dur") or 0.0), 2),
        "n_windows": int(res.get("n_windows") or 1),
        "elapsed_s": float(res.get("elapsed_s") or 0.0),
        "blank_bias": round(float(blank_bias), 2),
        "tone_correct": bool(tone_correct),
        "low_conf": round(float(low_conf), 2),
        "n_syllables": len(syls),
        "n_low": sum(1 for it in syls
                     if it["score"] < low_conf or it["tone_conf"] < 0.5),
        "speed": round(float(speed), 2),
    }
    words, coverage = _words_and_coverage(syls)
    meta["lexicon_words"] = sum(1 for w in words if w["in_lexicon"])
    meta["lexicon_ratio"] = coverage["ratio"]
    result = {"items": items, "syllables": syls, "meta": meta,
              "words": words, "coverage": coverage}
    _retime(result, float(speed))
    return result


def _tones(it: dict) -> str:
    # 音节条目用 `syl`，词层内部 token 用 `shape`；两者都接受。
    shape = it.get("syl") or it.get("shape") or ""
    tone = it.get("tone")
    return shape + ("" if tone is None else str(tone))


def _seps(syls: list[dict]) -> list[str]:
    """每个音节之后的分隔符：按停顿长度给句号 / 逗号 / 空格。"""
    out = []
    for i, it in enumerate(syls):
        if i == len(syls) - 1:
            out.append("。")
            continue
        gap = syls[i + 1]["start"] - it["end"]
        if gap >= PAUSE_SENT:
            out.append("。")
        elif gap >= PAUSE_CLAUSE:
            out.append("，")
        else:
            out.append(" ")
    return out


def _punct_text(syls: list[dict], breaks: bool = False, sup: bool = False) -> str:
    """带标点的纯文本；标点只由停顿决定，不改动音节本身。

    ``breaks=True`` 时在逗号、句号后换行（页面展示用）；
    ``sup=True`` 时调号用上标（页面展示用，复制出来也是上标）。
    """
    seps = _seps(syls)
    fmt = _toned if sup else _tones
    out = []
    for i, it in enumerate(syls):
        out.append(fmt(it))
        s = seps[i]
        out.append(s + "\n" if breaks and s != " " else s)
    return "".join(out).rstrip()


_COPY_JS = """
(txt) => {
  if (!txt) return [];
  const ta = document.createElement('textarea');
  ta.value = txt;
  ta.style.position = 'fixed';
  ta.style.opacity = '0';
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  try { document.execCommand('copy'); } catch (e) {}
  document.body.removeChild(ta);
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(txt).catch(() => {});
  }
  return [];
}
"""


def _lexicon_line(words: list[dict]) -> str:
    """线上契约：只显示公开词表内的核心词；词表外明确不释义。"""
    hit = [w for w in words if w.get("in_lexicon")]
    unk = [w for w in words if not w.get("in_lexicon")]
    core = " · ".join(
        f'<b>{html.escape(w["ortho"])}</b> {html.escape(w["han"])}' for w in hit[:12]) or "无"
    n_unk = sum(len((w.get("ipa") or "").split()) for w in unk)
    tail = f"；词表外 <b>{n_unk}</b> 个音节，未释义" if n_unk else ""
    return f'<div class="meta">核心词（公开词表）：{core}{tail}</div>'


def _toned(it: dict) -> str:
    return it["syl"] + (it["tone"] or "").translate(SUP)


# ── UI 入口 ─────────────────────────────────────────────────────────────────

def _pick(audio_path, file_path):
    """录音与文件上传二选一；Gradio 各版本对 gr.File 的返回类型不一致，这里统一。"""
    if file_path:
        if isinstance(file_path, list):
            file_path = file_path[0] if file_path else None
        if isinstance(file_path, dict):
            file_path = file_path.get("path") or file_path.get("name")
        if file_path:
            return file_path
    return audio_path


def _ui_transcribe(audio_path, file_path, model_name, blank_bias, tone_correct,
                   low_conf, speed=DEFAULT_SPEED):
    path_in = _pick(audio_path, file_path)
    if not path_in:
        return "", [], "", ""

    try:
        path = _to_wav16k(path_in, MAX_SEC)
    except Exception as exc:  # noqa: BLE001
        return (f'<div class="empty">{html.escape(str(exc))}</div>', [], "", "")

    speed = float(speed or DEFAULT_SPEED)
    speed_path, applied = path, 1.0
    try:
        speed_path, applied = _speed_wav(path, speed)
        r = _run(speed_path, blank_bias, tone_correct, low_conf, model_name,
                 speed=applied)
    finally:
        for p in {path, speed_path}:
            try:
                os.unlink(p)
            except OSError:
                pass

    m, syls = r["meta"], r["syllables"]
    speed_txt = "" if abs(m["speed"] - 1.0) < 1e-6 else f" · 变速 {m['speed']:.2f}×"
    params = (f"{m['model_version']} · 模型 {m['model']} · "
              f"编码器 {m['encoder'].split('/')[-1]} · "
              f"blank_bias {m['blank_bias']:.1f} · 声调校正 {'开' if m['tone_correct'] else '关'} · "
              f"{m['n_windows']} 个窗口 · {m['elapsed_s']:.1f}s{speed_txt}")
    if not syls:
        return (
            '<div class="empty">没有识别到音节，请检查音量或换一段更清楚的录音。</div>',
            [], "", params,
        )

    chips: list[str] = []
    seps = _seps(syls)
    si = 0
    for it in r["items"]:
        if it.get("boundary"):
            chips.append('<span class="sep"></span>')
            continue
        low = it["score"] < low_conf or it["tone_conf"] < 0.5
        chips.append(
            f'<span class="chip{" low" if low else ""}" '
            f'title="音节置信度 {it["score"]:.2f} / 声调置信度 {it["tone_conf"]:.2f} / '
            f'{it["start"]}–{it["end"]}s">{html.escape(_toned(it))}</span>'
        )
        if si < len(seps) and seps[si] != " ":
            chips.append(f'<span class="punct">{seps[si]}</span>')
            chips.append('<span class="sep"></span>')
        si += 1
    n_low = sum(1 for it in syls if it["score"] < low_conf)
    banner = (
        f'<div class="meta">共 {len(syls)} 个音节，分 {m["n_windows"]} 窗解码，'
        f'音频 {m["duration"]:.1f}s'
        + (f'；其中 <b>{n_low}</b> 个置信度偏低（标黄，建议人工核对）' if n_low else "；全部为高置信度")
        + "</div>"
    )
    view = f'{banner}{_lexicon_line(r["words"])}<div class="wrap">{"".join(chips)}</div>'

    rows = []
    for i, it in enumerate(syls):
        rows.append([it["syl"], it["tone"], it["score"], it["tone_conf"], it["start"], it["end"]])
        # 标点处空一行做视觉分句；表格本身不换行、不拆表
        if i < len(syls) - 1 and seps[i] != " ":
            rows.append([None] * 6)
    plain = _punct_text(syls, breaks=True, sup=True)
    return view, rows, plain, params


# ── MCP / HTTP API ──────────────────────────────────────────────────────────

def _transcribe(audio: str, blank_bias: float = DEFAULT_BLANK_BIAS,
                tone_correct: bool = True, max_seconds: float = MAX_SEC,
                model: str = "", speed: float = 1.0) -> str:
    """转写一段音频，返回 JSON。

    ``audio`` 接受三种形式：``data:audio/...;base64,...``（手机客户端推荐）、
    ``http(s)`` URL、容器内本地路径。``blank_bias`` 调高会减少漏字、增加错字；
    ``model`` 只供页面内部选版本，空值用默认版本；``speed`` 是识别前变速，
    只改时长不改音高。
    返回字段见 ``SCHEMA_VERSION``。
    """
    keep: list[str] = []
    try:
        speed = float(speed or 1.0)
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed 必须在 0.5–2.0 之间")
        src, owned = _fetch_audio(audio)
        if owned:
            keep.append(src)
        path = _to_wav16k(src, max_seconds)
        keep.append(path)
        speed_path, applied = _speed_wav(path, speed)
        if speed_path != path:
            keep.append(speed_path)
        r = _run(speed_path, blank_bias, tone_correct, model_name=model or None,
                 speed=applied)
        payload = {
            "schema": SCHEMA_VERSION,
            "ok": True,
            "meta": r["meta"],
            "text": " ".join(_tones(it) for it in r["syllables"]),
            "text_sup": " ".join(_toned(it) for it in r["syllables"]),
            "text_punct": _punct_text(r["syllables"]),
            "syllables": [
                {k: it[k] for k in ("syl", "tone", "score", "tone_conf", "start", "end")}
                for it in r["syllables"]
            ],
            "segments": _segments(r["items"]),
            "words": r["words"],
            "coverage": r["coverage"],
        }
    except Exception as exc:  # noqa: BLE001
        payload = {"schema": SCHEMA_VERSION, "ok": False,
                   "error": f"{type(exc).__name__}: {exc}", "syllables": []}
    finally:
        for p in keep:
            try:
                os.unlink(p)
            except OSError:
                pass
    return json.dumps(payload, ensure_ascii=False)


def transcribe(audio: str, blank_bias: float | None = None,
               tone_correct: bool = True, max_seconds: float = MAX_SEC) -> str:
    """公开的 4 参数转写接口，调用方不需要传模型版本或输出密度。

    模型固定用服务端默认值（``MODELS`` 的第一项，当前 v0.6），``blank_bias``
    也跟随该模型的默认值（v0.6 为 1.5）。传 ``null`` 或旧版的 0.0 都表示
    “用默认”；只有显式传其他数值才覆盖。
    """
    bias = DEFAULT_BLANK_BIAS if blank_bias in (None, 0.0) else float(blank_bias)
    return _transcribe(audio, bias, tone_correct, max_seconds, "")


def transcribe_speed(audio: str, speed: float = 1.0,
                     blank_bias: float | None = None,
                     tone_correct: bool = True,
                     max_seconds: float = MAX_SEC) -> str:
    """带识别前变速的转写接口，原有 ``transcribe`` 保持不变。

    ``speed`` 取值 0.5–2.0：小于 1 放慢、大于 1 加快，只改时长不改音高，
    仍然只解码一次。推荐范围 0.75–1.25；越界返回 ``ok: false``。
    """
    bias = DEFAULT_BLANK_BIAS if blank_bias in (None, 0.0) else float(blank_bias)
    return _transcribe(audio, bias, tone_correct, max_seconds, "", speed)


def _segments(items: list[dict]) -> list[dict]:
    """按 <sep> 把音节切成语段，客户端可以直接逐句展示。"""
    out, cur = [], []
    for it in items:
        if it.get("boundary"):
            if cur:
                out.append(cur)
                cur = []
            continue
        cur.append(it)
    if cur:
        out.append(cur)
    return [
        {
            "start": g[0]["start"],
            "end": g[-1]["end"],
            "text": " ".join(_tones(it) for it in g),
            "text_sup": " ".join(_toned(it) for it in g),
        }
        for g in out
    ]


# ── 界面 ────────────────────────────────────────────────────────────────────

CSS = """
.wrap { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; line-height:1.6; }
.chip { font-size:clamp(17px, 4.2vw, 26px); padding:5px 9px; border-radius:8px;
        background:#eef3ff; color:#1b3a6b; font-family: "Noto Sans", system-ui, sans-serif; }
.chip.low { background:#fff3d6; color:#8a5a00; border:1px solid #f0c36d; }
.punct { font-size:clamp(17px, 4.2vw, 26px); color:#1b3a6b; align-self:center; }
.sep { flex-basis:100%; height:0; }
.meta { font-size:14px; color:#555; }
.run { font-size:12px; color:#6b6b6b; font-family: ui-monospace, monospace;
       overflow-wrap:anywhere; }
.empty { color:#8a5a00; }

/* ---------- 窄屏适配 ----------
   注意：不要用 @media。Gradio 注入自定义 CSS 时会改写选择器，媒体查询块
   会被破坏而完全不生效（实测 4.44：同一个样式写在 @media 里不生效、写在外面生效）。
   所以这里全部用不依赖断点的写法：可换行的 flex + clamp() + min()。 */

.gradio-container, .gradio-container > * { width:100% !important; max-width:100% !important; }
.gradio-container * { min-width: 0 !important; }
.gradio-container .prose, .gradio-container .md, .gradio-container p,
.gradio-container label, .gradio-container .label-wrap,
.gradio-container .label-wrap span, .gradio-container button {
  white-space: normal !important;
  overflow-wrap: anywhere !important;
}

#main-row { flex-wrap: wrap !important; gap: 12px !important; }
#main-row > div { flex: 1 1 320px !important; min-width: 0 !important; max-width: 100% !important; }

.gradio-container .contain,
.gradio-container .gap,
.gradio-container .block { width: 100% !important; max-width: 100% !important; }
.gradio-container .contain,
.gradio-container .gap { align-items: stretch !important; }

.table-wrap, .table-container { overflow-x: auto !important; }
.upload-container, .file-preview { min-height: min(140px, 24vh) !important; }
"""

INTRO = """
### 土家语语音转写台

输入土家语语音，输出**带调音节序列**（如 `la⁵⁵`，声调承载语义）。每个音节都带置信度，**低置信度标黄**，方便人工核对。
"""

INTRO_MORE = """
土家语使用人口不足十万，长期没有任何可用的语音识别技术：没有语料库、没有发音词典、没有声学模型。
这是一个音节级 CTC 模型，**把「人机协同校对」做成了产品的一部分** —— 低资源语言做不了全自动正确，所以让用户一眼看到模型在哪里没把握。

- 建议录 **3–10 秒**的土家语语音，安静环境，麦克风靠近一些
- 长录音会按 10 秒分窗解码（相邻窗重叠 2 秒），单次上限 5 分钟
- 页面可切换 v0.6（默认）/ v0.4 / v0.3 / v0.2 / v0.1；旧版词表与调号不同，切换会重新加载权重
- 语速明显偏快或偏慢时，可在「高级参数」里选识别前变速（0.75–1.25×，不变调，仍只解码一次）
- 免费 CPU 推理，一段 10 秒音频约 5–10 秒出结果
- 模型开源：`github.com/ibaibing/tujia-asr`
"""

_GR_MAJOR = int(gr.__version__.split(".")[0])
_ALL_CSS = CSS + IPA_CSS + NAV_CSS
_BLOCKS_KW = {} if _GR_MAJOR >= 6 else {"css": _ALL_CSS}
_LAUNCH_KW = {"css": _ALL_CSS} if _GR_MAJOR >= 6 else {}
if _GR_MAJOR >= 5:
    # 平台通常会用 GRADIO_MCP_SERVER 打开，但本地 `python app.py` 不会；
    # 显式打开后本地与线上行为一致，手机客户端连本地也能调试。
    _LAUNCH_KW["mcp_server"] = True

with gr.Blocks(title="土家语语音转写台", **_BLOCKS_KW) as demo:
    gr.HTML(nav_html("asr"))
    gr.Markdown(INTRO)
    with gr.Accordion("使用说明与模型信息", open=False):
        gr.Markdown(INTRO_MORE)
    with gr.Row(elem_id="main-row"):
        with gr.Column(scale=1):
            audio = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="录音",
            )
            # 不设 file_types：iOS Safari 会把 `accept="audio/*"` 用到 Files 里的
            # 文件上，很多录音（微信导出、iCloud 占位、无 UTI 的 mp3）会被判成
            # 非音频而置灰，用户根本选不了。格式校验交给 `_to_wav16k` 的解码环节。
            upload = gr.File(
                file_types=None,
                type="filepath",
                label="或上传音频文件",
            )
            gr.Markdown(
                "<sub>支持 wav / mp3 / m4a / aac / flac / ogg / amr；"
                "长音频自动分窗，单次上限 5 分钟。</sub>"
            )
            adv_model = gr.Dropdown(
                choices=MODEL_CHOICES,
                value=DEFAULT_MODEL,
                label="模型版本",
                info="切换版本会重新加载权重（编码器约 1.26 GB，首次 1–2 分钟）。",
            )
            adv_model_note = gr.Markdown(MODELS[DEFAULT_MODEL]["note"],
                                         elem_classes="meta")
            with gr.Accordion("高级参数（校对时再动）", open=False):
                adv_speed = gr.Dropdown(
                    choices=SPEED_CHOICES,
                    value=DEFAULT_SPEED,
                    label="识别前变速（不变调）",
                    info="只在语速明显偏快或偏慢时调整；放慢适合快速语音。"
                         "只改变速度、不改变音高，仍只解码一次。",
                )
                adv_blank = gr.Slider(
                    0.0, 2.0, value=DEFAULT_BLANK_BIAS, step=0.1,
                    label="输出密度",
                    info="调高：更少漏字、可能多出噪声音节；调低：更少错字、可能整段消失。"
                         "切换模型版本会自动带出该版本的推荐值（v0.6 为 1.5，v0.4 为 0.0，v0.3 为 1.0）。",
                )
                adv_tone = gr.Checkbox(
                    value=True, label="声调校正（辅助头）",
                    info="关闭后只用主 CTC 头自带的调号；与本地 infer.py 对比时请关闭。",
                )
                adv_conf = gr.Slider(
                    0.3, 0.9, value=LOW_CONF, step=0.05,
                    label="标黄阈值",
                    info="音节置信度低于此值时标黄，只影响显示。",
                )
            btn = gr.Button("开始转写", variant="primary")
            gr.Markdown(
                "> 录音与上传填一个即可。第一次点击会下载模型（约 1.3 GB），需要等 1–2 分钟。"
            )
            gr.Markdown("**没有音频？直接试预置示例：**")
            ex_field = gr.Button("示例 · 真实访谈录音")
            gr.Markdown(
                "<sub>示例音频来自公开短视频，已获博主授权，仅用于本项目技术演示。</sub>"
            )
        with gr.Column(scale=1):
            view = gr.HTML(label="转写结果")
            run_meta = gr.Markdown("", elem_classes="run")
            table = gr.Dataframe(
                headers=["音节", "声调", "音节置信度", "声调置信度", "开始(s)", "结束(s)"],
                datatype=["str", "str", "number", "number", "number", "number"],
                label="逐音节明细",
            )
            text = gr.Textbox(label="纯文本（带标点）", lines=8, elem_id="ipa-input")
            with gr.Accordion("输入键盘（Ye / IPA / 语音）", open=False) as kb_acc:
                gr.HTML(IPA_HTML)
            copy_btn = gr.Button("复制全文", size="sm")

    copy_btn.click(None, inputs=[text], outputs=[], js=_COPY_JS)
    demo.load(None, None, None, js=IPA_JS)
    if hasattr(kb_acc, "expand"):
        kb_acc.expand(None, None, None, js=IPA_JS)

    btn.click(_ui_transcribe,
              inputs=[audio, upload, adv_model, adv_blank, adv_tone, adv_conf,
                      adv_speed],
              outputs=[view, table, text, run_meta],
              api_name=False)

    # 换版本时同步刷新「输出密度」默认值与版本说明（v0.6 建议 1.5，v0.4 建议 0.0）。
    def _blank_update(name: str):
        value = MODELS[name]["blank"]
        # Gradio 4/5 用 gr.update，6 可能移除；退回组件实例作为更新的写法。
        return gr.update(value=value) if hasattr(gr, "update") else gr.Slider(value=value)

    adv_model.change(
        lambda m: (_blank_update(m), MODELS[m]["note"]),
        inputs=[adv_model], outputs=[adv_blank, adv_model_note], api_name=False,
    )

    EX = HERE / "examples"
    ex_field.click(
        lambda: _ui_transcribe(None, str(EX / "sample_field.wav"), DEFAULT_MODEL,
                               MODELS[DEFAULT_MODEL]["blank"], True, LOW_CONF,
                               DEFAULT_SPEED),
        outputs=[view, table, text, run_meta],
        api_name=False,
    )

    # MCP / HTTP API 由平台（Gradio + ModelScope）提供，界面上不展示。
    # 但公开端点必须挂在某个事件上，所以保留一组隐藏组件承载 transcribe。
    api_in = gr.Textbox(visible=False, value="")
    # 输出密度允许传 null：null / 0.0 都走当前模型的默认值（v0.6 为 1.5）。
    api_blank = gr.Number(value=None, visible=False)
    api_max = gr.Number(value=MAX_SEC, visible=False)
    api_out = gr.Code(visible=False)
    # 公开接口 transcribe 固定 4 个参数，模型和输出密度都由服务端默认值决定；
    # 三个创空间的语音输入调用它，不需要知道当前模型版本。
    # 变速单独放在 transcribe_speed，旧客户端继续用 transcribe，互不影响。
    api_btn = gr.Button(visible=False)
    api_btn.click(transcribe,
                  inputs=[api_in, api_blank, adv_tone, api_max],
                  outputs=api_out,
                  api_name="transcribe")
    api_speed = gr.Number(value=1.0, visible=False)
    api_speed_btn = gr.Button(visible=False)
    api_speed_btn.click(transcribe_speed,
                        inputs=[api_in, api_speed, api_blank, adv_tone, api_max],
                        outputs=api_out,
                        api_name="transcribe_speed")

if __name__ == "__main__":
    # 0.0.0.0 让同一 WiFi 的手机能连本地 MCP；平台会用 GRADIO_SERVER_NAME 覆盖。
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                **_LAUNCH_KW)
