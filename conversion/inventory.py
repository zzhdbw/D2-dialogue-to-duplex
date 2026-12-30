"""Create ordered Stage I lists from LibriSpeech parquet and AVQA training clips."""

import argparse
import io
import json
from pathlib import Path

import soundfile as sf

from .prepare import questions


def libri(root, dest):
    import pyarrow.parquet as pq

    n = 0
    for split in ("train.clean.100", "train.clean.360"):
        for path in sorted((root / split).glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(32, columns=["id", "audio"]):
                for row in batch.to_pylist():
                    data = row["audio"]["bytes"]
                    info = sf.info(io.BytesIO(data))
                    if info.channels != 1 or info.samplerate != 16000 or data[:4] != b"fLaC":
                        raise ValueError(path)
                    if not 16000 <= info.frames <= 320000:
                        continue
                    target = dest / "libri" / f"{n // 1000:02}" / f"{n:05}.flac"
                    target.parent.mkdir(exist_ok=True, parents=True)
                    target.write_bytes(data)
                    yield dict(id=row["id"], path=str(target), samples=info.frames)
                    n += 1


def avqa(root):
    for uid, _, path in questions(root):
        info = sf.info(path)
        if info.channels == 1 and info.samplerate == 16000 and info.frames >= 3200:
            yield dict(id=uid, path=str(path), samples=info.frames)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libri", type=Path)
    ap.add_argument("--avqa", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    dest = a.out / ("mini" if a.smoke else "data")
    dest.mkdir(exist_ok=True, parents=True)
    count = 8 if a.smoke else 35245
    for name, stream in [("avqa", avqa(a.avqa)), ("libri", libri(a.libri, dest))]:
        path = dest / (name + ".jsonl")
        if path.exists():
            continue
        if name == "libri" and not a.libri:
            ap.error("provide --libri or an existing libri.jsonl")
        tmp = path.with_suffix(".partial")
        ids = set()
        with tmp.open("w") as f:
            for r in stream:
                if r["id"] in ids:
                    raise ValueError("duplicate source id")
                ids.add(r["id"])
                print(json.dumps(r), file=f)
                if len(ids) == count:
                    break
        if len(ids) != count:
            raise ValueError((name, len(ids), count))
        tmp.replace(path)


if __name__ == "__main__":
    main()
