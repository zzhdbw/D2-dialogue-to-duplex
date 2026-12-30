"""Clean 100-ms targets, 25-Hz output units and separate XL state per example."""

import random
from dataclasses import dataclass

import numpy as np
import soundfile as sf
import torch
from d2_llama.core.constants import DUPLEX_CONTROL_DELAY_FRAMES as DELAY
from d2_llama.core.constants import self_audio_delay_frames
from d2_llama.data.episode import Episode
from d2_llama.model.features import CausalWhisperFeatureExtractor
from scipy.signal import lfilter

RESPONSE, INTERRUPT, PAD = 151936, 151937, 151938
F = 1600


def bounds(x):
    rms = np.mean(x[: len(x) // 160 * 160].reshape(-1, 160) ** 2, axis=1)
    good = rms > 1e-6
    hits = np.flatnonzero(good[:-1] & good[1:])
    if not len(hits):
        raise ValueError("inaudible turn")
    return int(hits[0]) * 160, int(hits[-1] + 2) * 160


def augment(x, rng):
    y = x.copy()
    level = np.sqrt(np.mean(x * x))
    for _ in range(rng.integers(1, 3)):
        noise = lfilter(
            [1], [1, -rng.uniform(-0.6, 0.99)], rng.standard_normal(len(x), dtype=np.float32)
        )
        y += noise * (level * 10 ** (-rng.uniform(8, 30) / 20) / max(1e-8, noise.std()))
    if rng.random() < 0.5:
        y += level * 0.03 * np.sin(2 * np.pi * rng.choice([50, 60]) * np.arange(len(y)) / 16000)
    y *= rng.uniform(0.5, 1.5)
    if rng.random() < 0.5:
        y = lfilter([0.7, 0.3], [1], y).astype("float32")
    if rng.random() < 0.5:
        y = np.tanh(y)
    if rng.random() < 0.5:
        y = np.round(y * 256) / 256
    return np.clip(y, -1, 1)


@dataclass
class Track:
    env: torch.Tensor
    own: torch.Tensor
    y: torch.Tensor
    w: torch.Tensor
    episodes: list
    task: str
    state: object = None

    @property
    def frames(self):
        return self.y.numel()


def read(turn):
    x, sr = sf.read(turn["path"], dtype="float32")
    if sr != 16000 or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError(turn["path"])
    return x


def build(pool, task, seed, smoke=False):
    rng = random.Random(seed)
    aug = np.random.default_rng(seed + 13371 - 1337)
    av = task == "avqa"
    end = 0 if av else rng.randint(20, 300)
    users = []
    answers = []
    events = {}
    episodes = []

    def mark(t, v):
        if t in events:
            raise ValueError("overlapping labels")
        events[t] = v

    while True:
        turns = rng.choice(pool)["turns"]
        if not turns or len(turns) % 2:
            raise ValueError("unpaired turns")
        for u, a in zip(turns[::2], turns[1::2]):
            user = read(u)
            left, right = bounds(user)
            start = end
            if episodes:
                roll = rng.random()
                prev = episodes[-1]
                lo = prev.first_frame + 1
                hi = prev.first_frame + (len(answers[-1][1]) - 1) // F - 1
                if roll < 0.5 and hi > lo + DELAY + left // F:
                    start = rng.randint(lo, hi - DELAY - left // F)
                    stop = start + left // F + DELAY
                    prev.stop_frame = stop
                    answers[-1] = (
                        prev.first_frame,
                        answers[-1][1][: (stop - prev.first_frame) * F],
                    )
                    for t in range(stop, prev.first_frame + len(prev.lexical)):
                        events.pop(t, None)
                    mark(stop, INTERRUPT)
                elif roll >= 0.8:
                    start += rng.randint(20, 300)
            users.append((start, user))
            response = start + (right - 1) // F + DELAY
            if episodes and prev.stop_frame is not None and response <= prev.stop_frame:
                raise ValueError("user too short for two controls")
            mark(response, RESPONSE)
            first = response + 1
            audio = read(a)
            ids = tuple(a["lexical"])
            units = tuple(a["audio_ids"])
            if (
                not ids
                or min(ids) < 0
                or max(ids) >= 151666
                or units[-1] != 151643
                or not all(151666 <= n < 158227 for n in units[:-1])
            ):
                raise ValueError("invalid episode")
            for j, v in enumerate(ids):
                mark(first + j, v)
            answers.append((first, audio))
            ep = Episode(str(len(episodes)), first, ids, units)
            episodes.append(ep)
            end = max(
                first + (len(audio) + F - 1) // F, first + len(ids) + 1, ep.slots()[-1][0] + 1
            )
        if smoke or av or end >= 7200:
            break
    delay = self_audio_delay_frames(2)
    n = (end + delay + 1) // 2 * 2
    y = torch.full((1, n), PAD, dtype=torch.long)
    for t, v in events.items():
        y[0, t] = v
    w = torch.ones_like(y, dtype=torch.float32)
    w[y == PAD] = 0.05
    w[(y == RESPONSE) | (y == INTERRUPT)] = 20.0

    def lane(parts, shift, noise):
        x = np.zeros(n * F, "float32")
        for start, data in parts:
            pos = (start + shift) * F
            x[pos : pos + len(data)] = data
        if noise:
            x = augment(x, aug)
        return CausalWhisperFeatureExtractor().extract(torch.from_numpy(x))

    return Track(
        lane(users, 0, not av and aug.random() < 0.5),
        lane(answers, delay, False),
        y,
        w,
        episodes,
        task,
    )


def cohort(pool, source, index, smoke):
    task = "avqa" if source == "avqa_joint" else "conversation"
    return [build(pool, task, 1337 + 4 * index + i, smoke) for i in range(4)]


def denominators(batch, start, end):
    text = speech = 0
    for b in batch:
        text += float(b.w[:, start:end].sum())
        for ep in b.episodes:
            slots = ep.slots()
            for current, nxt in zip(slots, slots[1:]):
                if start <= current[0] < end and nxt[4] != -100:
                    speech += 3 if nxt[4] == 151643 else 1
    return text, speech


def segment_step(model, batch, start, rank, world):
    end = start + 900
    den = denominators(batch, start, end)
    stats = torch.zeros(2, device="cuda")
    for b in batch[rank::world]:
        if start >= b.frames:
            continue
        model.xl_state = b.state
        x = torch.nn.functional.pad(b.y[:, :-1], (1, 0), value=151643)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(
                environment_features=b.env[:, :, 10 * start : 10 * end].cuda(),
                delayed_self_features=b.own[:, :, 10 * start : 10 * end].cuda(),
                text_input_ids=x[:, start:end].cuda(),
                text_target_ids=b.y[:, start:end].cuda(),
                text_weights=b.w[:, start:end].cuda(),
                episodes=b.episodes,
                start_frame=start,
                frames_per_unit=2,
                reset=start == 0,
                memory_frames=900,
                task_kind=b.task,
                batch_denominators=den,
            )
        loss.loss.backward()
        stats += torch.stack([loss.text_loss.detach(), loss.tts_loss.detach()])
        b.state = model.xl_state
        model.xl_state = None
    return stats
