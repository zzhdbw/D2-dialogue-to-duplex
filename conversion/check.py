"""Check a saved adapter inventory and run one teacher-forced segment."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .base import load_duplex
from .timeline import build


def main():
    p = argparse.ArgumentParser()
    for key in ("base", "output", "sample"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    with safe_open(a.output / "d2.safetensors", framework="pt") as f:
        keys = list(f.keys())
        for prefix in (
            "official_model.model.layers.",
            "official_model.speech_generator.model.model.layers.",
            "audio_tower.",
        ):
            if not any(
                k.startswith(prefix) and k.endswith("lora_b") and f.get_tensor(k).count_nonzero()
                for k in keys
            ):
                raise ValueError(f"No learned LoRA delta for {prefix}")
    m = load_duplex(a.base, a.output)
    with a.sample.open() as src:
        b = build([json.loads(next(src))], "avqa", 1337, True)
    x = torch.nn.functional.pad(b.y[:, :-1], (1, 0), value=151643)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m(
            environment_features=b.env[:, :, :9000].cuda(),
            delayed_self_features=b.own[:, :, :9000].cuda(),
            text_input_ids=x[:, :900].cuda(),
            text_target_ids=b.y[:, :900].cuda(),
            text_weights=b.w[:, :900].cuda(),
            episodes=b.episodes,
            start_frame=0,
            frames_per_unit=2,
            reset=True,
            memory_frames=900,
            task_kind=b.task,
        )
    if not torch.isfinite(loss.loss):
        raise ValueError("nonfinite loss")
    print("Reload OK", len(keys), float(loss.text_loss), float(loss.tts_loss))


if __name__ == "__main__":
    main()
