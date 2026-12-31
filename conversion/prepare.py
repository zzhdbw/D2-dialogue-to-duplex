"""Stream source text, render paired turns, and extract clean native speech targets."""

import argparse
import io
import json
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

from .base import tokenizer
from .timeline import bounds


def array_rows(path):
    # Avoid materializing the full InstructS2S annotation.
    decoder = json.JSONDecoder()
    buf = ""
    with path.open() as f:
        if f.read(1) != "[":
            raise ValueError(path)
        while True:
            block = f.read(1 << 20)
            buf += block
            while True:
                buf = buf.lstrip(" \r\n\t,")
                if buf.startswith("]"):
                    return
                try:
                    row, end = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    if not block or len(buf) > 16 << 20:
                        raise
                    break
                yield row
                buf = buf[end:]


def questions(root):
    for row in array_rows(root / "train_qa.json"):
        path = root / "audio" / (row["video_name"] + ".wav")
        if path.is_file():
            choices = [f"{c}. {s}" for c, s in zip("ABCD", row["multi_choice"], strict=True)]
            answer = choices[row["answer"]]
            yield str(row["id"]), [row["question_text"] + " " + " ".join(choices), answer], path


def conversations(a):
    if a.source == "avqa_joint":
        yield from questions(a.input)
    elif a.source == "instruct":
        for i, r in enumerate(array_rows(a.input)):
            if i < 100 and not a.smoke:
                continue
            turns = r["conversation"]
            if all(t["from"] == ("human", "gpt")[j % 2] for j, t in enumerate(turns)):
                yield r["id"], [t["text"] for t in turns], None
    else:
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(a.input).iter_batches(
            512, columns=["original_index", "dialogue"]
        ):
            for r in batch.to_pylist():
                yield str(r["original_index"]), r["dialogue"], None


class Render:
    def __init__(self, root):
        from kokoro import KModel

        model = KModel(
            repo_id="hexgrad/Kokoro-82M",
            config=str(root / "config.json"),
            model=str(root / "kokoro-v1_0.pth"),
        ).eval()
        self.model = model.to("cuda" if torch.cuda.is_available() else "cpu")
        voices = {
            p.stem: torch.load(p, map_location="cpu", weights_only=True)
            for p in sorted((root / "voices").glob("*.pt"))
            if p.stem.startswith(("af_", "am_", "bf_", "bm_"))
        }
        self.assistant = voices.pop("af_heart")
        self.voices = voices
        if len(voices) < 22:
            raise ValueError("stage all English voice packs")
        pairs = [
            (x, y, w) for x in voices for y in voices if x < y for w in (0.25, 0.5, 0.75, 0.875)
        ]
        random.Random(1337).shuffle(pairs)
        self.recipes = pairs[:904]

    def __call__(self, text, voice):
        style = self.assistant
        if voice is not None:
            x, y, w = self.recipes[voice]
            style = w * self.voices[x] + (1 - w) * self.voices[y]
        # Offline English G2P. Kokoro v1 uses dedicated symbols for diphthongs.
        ipa = subprocess.check_output(
            ["espeak", "--stdin", "-q", "--ipa", "-v", "en-us"], input=text.encode()
        ).decode()
        for raw, token in [
            ("aɪ", "I"),
            ("eɪ", "A"),
            ("aʊ", "W"),
            ("oʊ", "O"),
            ("ɔɪ", "Y"),
            ("tʃ", "ʧ"),
            ("dʒ", "ʤ"),
            ("ɹ̩", "ɚ"),
        ]:
            ipa = ipa.replace(raw, token)
        ipa = " ".join(ipa.split())
        if text.strip()[-1] in ".!?":
            ipa += text.strip()[-1]
        chunks = []
        while ipa:
            n = (
                len(ipa)
                if len(ipa) <= 500
                else (ipa.rfind(" ", 0, 500) if " " in ipa[:500] else 500)
            )
            chunk, ipa = ipa[:n], ipa[n:].strip()
            size = sum(c in self.model.vocab for c in chunk)
            if size:
                with torch.inference_mode():
                    chunks.append(self.model(chunk, style[size - 1]).numpy())
        if not chunks:
            raise ValueError("empty synthesis")
        return resample_poly(np.concatenate(chunks), 2, 3).astype("float32")


def fixture(text, voice):
    # CPU-only wiring test. Never used in production.
    raw = subprocess.check_output(
        ["espeak", "--stdout", "-v", "en-us" if voice is not None else "en", "--stdin"],
        input=text.encode(),
    )
    x, sr = sf.read(io.BytesIO(raw), dtype="float32")
    return resample_poly(x, 16000, sr).astype("float32")


def main():
    import onnxruntime as ort
    import whisper

    ap = argparse.ArgumentParser()
    for opt in ("input", "out", "base", "onnx"):
        ap.add_argument("--" + opt, type=Path, required=True)
    ap.add_argument("--kokoro", type=Path)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--source", choices=["instruct", "soda", "avqa_joint"], required=True)
    a = ap.parse_args()
    if not a.smoke and not a.kokoro:
        ap.error("full training requires Kokoro")
    root = a.out / ("mini" if a.smoke else "data")
    dest = root / a.source
    dest.mkdir(parents=True, exist_ok=True)
    count = 1 if a.smoke else dict(instruct=149998, soda=41776, avqa_joint=35245)[a.source]
    target = root / (a.source + ".jsonl")
    if target.exists():
        return
    accepted = None
    if a.source == "avqa_joint":
        with (root / "avqa.jsonl").open() as f:
            accepted = {str(json.loads(line)["id"]) for line in f}
    tok = tokenizer(a.base)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(a.onnx), opts, providers=["CPUExecutionProvider"])
    render = Render(a.kokoro) if a.kokoro else fixture
    tmp = target.with_suffix(".partial")
    done = set()
    if tmp.exists():
        with tmp.open("rb+") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line.endswith(b"\n"):
                    f.truncate(pos)
                    break
                done.add(json.loads(line)["id"])
    with tmp.open("a") as out:
        for i, (uid, texts, clip) in enumerate(conversations(a)):
            if len(done) >= count:
                break
            if i % 100 == 0 and shutil.disk_usage(root).free < 64 * 2**30:
                raise OSError("reserve 64 GiB for training")
            if accepted is not None and uid not in accepted:
                continue
            if uid in done or not texts or len(texts) % 2 or any(not t.strip() for t in texts):
                continue
            voice = random.Random(1337 + i).randrange(904)
            torch.manual_seed(1337 + i)
            turns = []
            for j, text in enumerate(texts):
                x = np.trim_zeros(render(text, voice if j % 2 == 0 else None))
                if not len(x) or not np.isfinite(x).all():
                    break
                try:
                    left, right = bounds(x)
                except ValueError:
                    break
                x = (np.clip(np.rint(x * 32768), -32768, 32767) / 32768).astype("float32")
                row = {"text": text}
                if j % 2:
                    x = x[left // 640 * 640 : ((right + 639) // 640) * 640]
                    if len(x) < 1280:
                        break
                    # Stay below the tokenizer positional limit. Split only
                    # long replies on 40 ms boundaries, keeping a single EOS.
                    blocks = []
                    samples = 30 * 16000
                    block_count = (len(x) + samples - 1) // samples
                    stride = ((len(x) // 640) // block_count) * 640
                    for k in range(block_count):
                        stop = (k + 1) * stride if k + 1 < block_count else len(x)
                        chunk = torch.from_numpy(x[k * stride : stop].copy())
                        mel = whisper.log_mel_spectrogram(chunk, n_mels=128)
                        ids = session.run(
                            None,
                            {
                                "feats": mel[None].numpy(),
                                "feats_length": np.array([mel.shape[-1]], np.int32),
                            },
                        )[0].flatten()
                        if abs(len(ids) - len(chunk) / 640) > 1:
                            raise ValueError("invalid chunk duration")
                        blocks.append(ids)
                    units = np.concatenate(blocks)
                    if (
                        not len(units)
                        or units.min() < 0
                        or units.max() >= 6561
                        or abs(len(units) - len(x) / 640) > 3
                    ):
                        raise ValueError("invalid units")
                    row.update(
                        lexical=tok.encode(text, add_special_tokens=False),
                        audio_ids=(units + 151666).tolist() + [151643],
                    )
                elif clip:
                    raw, sr = sf.read(clip, dtype="float32")
                    if sr != 16000 or raw.ndim != 1:
                        raise ValueError(clip)
                    x = np.concatenate([raw, x])
                elif (right - 1) // 1600 <= left // 1600:
                    break
                path = dest / f"{i // 1000:04}" / f"{i}-{j}.flac"
                path.parent.mkdir(exist_ok=True)
                sf.write(path, x, 16000, subtype="PCM_16")
                row["path"] = str(path)
                turns.append(row)
            if len(turns) != len(texts):
                continue
            print(
                json.dumps(
                    dict(
                        id=uid,
                        voice=voice,
                        turns=turns,
                        renderer="kokoro" if a.kokoro else "fixture",
                    )
                ),
                file=out,
                flush=True,
            )
            done.add(uid)
            if len(done) % 100 == 0:
                print(a.source, len(done), flush=True)
    if len(done) != count:
        raise ValueError(("insufficient complete rows", len(done), count))
    tmp.replace(target)


if __name__ == "__main__":
    main()
