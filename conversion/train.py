"""Two-stage 200 ms conversion. Run with python -m or torchrun -m."""

import argparse
import copy
import json
import os
import random
from pathlib import Path

import soundfile as sf
import torch
import torch.distributed as dist
from d2_llama.model.encoder import (
    OfficialWhisperTeacher,
    build_aut_optimizer,
    configure_aut_trainability,
    feature_distillation_terms,
)
from d2_llama.model.features import CausalWhisperFeatureExtractor
from d2_llama.model.precision import promote_aut_masters
from d2_llama.model.trainability import build_stage3_optimizer, build_stage3_scheduler
from safetensors.torch import save_file
from torch.nn.utils.rnn import pad_sequence

from .base import Snapshot, delta, joint, recipe


def atomic(path, data, safe=False):
    tmp = path.with_suffix(".tmp")
    (save_file if safe else torch.save)(data, str(tmp))
    tmp.replace(path)


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def pcm(path):
    x, sr = sf.read(path, dtype="float32")
    if sr != 16000 or x.ndim != 1 or len(x) < 3200:
        raise ValueError(path)
    return torch.from_numpy(x)


def stage1_batch(paths, model, teacher):
    waves = [pcm(p) for p in paths]
    x = pad_sequence(waves, batch_first=True)
    lengths = torch.tensor([len(w) // 3200 * 2 for w in waves])
    n = int(lengths.max())
    mask = (torch.arange(n)[None, :] < lengths[:, None]).cuda()
    fe = CausalWhisperFeatureExtractor()
    mel = torch.cat([fe.extract(w[: n * 1600]) for w in x]).cuda()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        with torch.no_grad():
            target = teacher(x, valid_frames=n)
        z = model(mel).embeddings
        terms = feature_distillation_terms(z[mask][None], target[mask][None])
    size = mask.sum()
    total = size.clone()
    if dist.is_initialized():
        dist.all_reduce(total)
    (terms.loss * size / total).backward()
    return torch.stack([terms.l1.detach(), terms.cosine_penalty.detach()]) * size / total


def update(model, opt, sched, stats, world, rank, step, source):
    if world > 1:
        dist.all_reduce(stats)
    for group in opt.param_groups:
        if world > 1:
            # Losses already use global denominators. Sum each gradient exactly once.
            params = group["params"]
            used = torch.tensor(
                [p.grad is not None for p in params], device="cuda", dtype=torch.int32
            )
            dist.all_reduce(used)
            for p, active in zip(params, used.tolist()):
                if active:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    dist.all_reduce(p.grad)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    if sched:
        sched.step()
    opt.zero_grad(set_to_none=True)
    if rank == 0:
        print(
            step,
            source,
            "loss components",
            stats.tolist(),
            "norm",
            float(norm),
            "peak GiB",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["distill", "joint"])
    for k in ("base", "data", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    world = int(os.getenv("WORLD_SIZE", "1"))
    if world not in (1, 2, 4):
        raise ValueError("use 1, 2 or 4 GPUs")
    torch.cuda.set_device(int(os.getenv("LOCAL_RANK", "0")))
    if world > 1:
        dist.init_process_group("nccl")
    rank = int(os.getenv("RANK", "0"))
    torch.manual_seed(1337)
    out = a.out / ("smoke" if a.smoke else "full")
    out.mkdir(exist_ok=True, parents=True)
    encoder = out / "encoder.safetensors"
    first = a.stage == "distill"
    artifact = encoder if first else out / "d2.safetensors"
    if artifact.exists():
        return
    names = ["libri", "avqa"] if first else ["instruct", "soda", "avqa_joint"]
    sizes = [35245, 35245] if first else [149998, 41776, 35245]
    pools = {}
    for name, count in zip(names, sizes):
        pool = rows(a.data / (name + ".jsonl"))
        if not pool or (not a.smoke and len(pool) != count):
            raise ValueError((name, len(pool), count))
        if not a.smoke:
            if len({str(r["id"]) for r in pool}) != count:
                raise ValueError("source IDs must be unique")
            if not first and any(r["renderer"] != "kokoro" for r in pool):
                raise ValueError("production requires Kokoro")
        pools[name] = pool
    sched = None
    if first:
        cfg = recipe()["aut_optim"]
        m = Snapshot(a.base).tower()
        teacher = OfficialWhisperTeacher(
            copy.deepcopy(m.speech_encoder), copy.deepcopy(m.speech_projector), frames_per_unit=2
        ).cuda()
        policy = configure_aut_trainability(m, cfg)
        promote_aut_masters(m)
        m.cuda()
        opt = build_aut_optimizer(policy, cfg)
        limit = 5 if a.smoke else 30000
    else:
        from .timeline import cohort, segment_step

        m = joint(a.base, encoder).cuda()
        opt = build_stage3_optimizer(m.trainability, recipe())
        sched = build_stage3_scheduler(opt, recipe())
        limit = 10000
    if {id(p) for g in opt.param_groups for p in g["params"]} != {
        id(p) for p in m.parameters() if p.requires_grad
    }:
        raise RuntimeError("optimizer and model parameters disagree")
    m.train()
    resume = out / (a.stage + ".pt")
    step = index = 0
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if state["model"].keys() != delta(m).keys():
            raise ValueError("resume mismatch")
        m.load_state_dict(state["model"], strict=False)
        opt.load_state_dict(state["opt"])
        if sched:
            sched.load_state_dict(state["sched"])
        step, index = state["step"], state["index"]
        del state
    last = step
    while step < limit:
        rng = random.Random(1337 + index)
        if first:
            source = "libri" if index % 5 < 4 else "avqa"
            paths = [r["path"] for r in rng.choices(pools[source], k=4)]
            stats = stage1_batch(paths[rank::world], m, teacher)
            step += 1
            update(m, opt, sched, stats, world, rank, step, source)
        else:
            order = (
                ["instruct", "soda", "avqa_joint"]
                if a.smoke
                else ["instruct"] * 2 + ["soda"] + ["avqa_joint"] * 16
            )
            source = order[index % len(order)]
            batch = cohort(pools[source], source, index, a.smoke)
            for start in range(0, max(x.frames for x in batch), 900):
                stats = segment_step(m, batch, start, rank, world)
                step += 1
                update(m, opt, sched, stats, world, rank, step, source)
                if step == limit:
                    break
        index += 1
        if not first and a.smoke and index == 3:
            break
        if not a.smoke and step - last >= 500 and step < limit:
            if rank == 0:
                atomic(
                    resume,
                    dict(
                        step=step,
                        index=index,
                        model=delta(m),
                        opt=opt.state_dict(),
                        sched=sched.state_dict() if sched else None,
                    ),
                )
            last = step
            if world > 1:
                dist.barrier()
    if rank == 0:
        atomic(artifact, m.state_dict() if first else delta(m), safe=True)
        (out / (a.stage + ".json")).write_text(
            json.dumps(dict(steps=step, latency_ms=200, smoke=a.smoke, config=recipe()), indent=2)
        )
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
