"""Local ICTNLP 1.5B snapshot -> D2 modules. No D2 release required."""

import json
from pathlib import Path

import torch
from d2_llama.model.encoder import (
    BlockCausalWhisper,
    GroupedSpeechProjector,
    configure_aut_trainability,
)
from d2_llama.model.loading import training_config
from d2_llama.model.precision import promote_aut_masters
from d2_llama.model.trainability import configure_stage3_trainability
from d2_llama.model.xl import DynamicD2Model
from d2_llama.prompts import configure_task_prompts
from safetensors import safe_open
from safetensors.torch import load_file
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer
from transformers.modeling_utils import no_init_weights
from whisper.model import AudioEncoder


def recipe():
    cfg = training_config()
    cfg["optim"]["cosine_end_update"] = 10000
    cfg["model"].update(
        thinker_hidden_size=1536,
        official_model_id="ICTNLP/LLaMA-Omni2-1.5B-Bilingual",
        official_model_revision=None,
    )
    return cfg


def tokenizer(root):
    tok = Qwen2Tokenizer.from_pretrained(str(root), local_files_only=True)
    if len(tok) != 151666 or tok.convert_tokens_to_ids("<|im_end|>") != 151645:
        raise ValueError("unexpected Qwen vocabulary")
    return tok


class Snapshot:
    def __init__(self, root):
        self.root = Path(root)
        self.cfg = Qwen2Config.from_json_file(str(self.root / "config.json"))
        c = self.cfg
        if (
            c.hidden_size,
            c.vocab_size,
            c.stream_params,
            c.unit_vocab_size,
            c.speech_generator["vocab_size"],
            c.tie_word_embeddings,
        ) != (1536, 151936, "(3,10)", 6561, 158227, True):
            raise ValueError("expected bilingual Omni2 1.5B")
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def restore(self, mod, prefix):
        names = {prefix + k: k for k in mod.state_dict()}
        shards = {self.index[k] for k in names}
        sd = {}
        for shard in shards:
            with safe_open(self.root / shard, framework="pt") as f:
                for k, key in names.items():
                    if self.index[k] == shard:
                        sd[key] = f.get_tensor(k)
        mod.load_state_dict(sd, strict=True)
        return mod

    def tower(self):
        enc = self.restore(AudioEncoder(128, 1500, 1280, 20, 32), "model.speech_encoder.")
        proj = self.restore(GroupedSpeechProjector(output_width=1536), "model.speech_projector.")
        return BlockCausalWhisper(enc, proj, latency_ms=200)


class SpeechIDs:
    eos_token_id = 151643

    def convert_tokens_to_ids(self, t):
        return {"<|im_end|>": 151645, "<sep>": 151665}[t]


class Generator(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.tokenizer = SpeechIDs()
        self.model = Qwen2ForCausalLM(Qwen2Config(**c.speech_generator))
        self.input_proj = nn.Sequential(nn.Linear(1536, 3072), nn.ReLU(), nn.Linear(3072, 896))
        self.gate = nn.Sequential(nn.Linear(1792, 896), nn.Sigmoid())

    def fusion(self, rep, emb):
        g = self.gate(torch.cat([rep, emb], dim=-1))
        return rep * g + emb * (1 - g)


class Backbone(Qwen2ForCausalLM):
    def get_model(self):
        return self.model

    def get_speech_generator(self):
        return self.speech_generator


def joint(root, encoder):
    src = Snapshot(root)
    tok = tokenizer(root)
    cfg = recipe()
    tower = src.tower()
    configure_aut_trainability(tower, cfg["aut_optim"])
    promote_aut_masters(tower)
    tower.load_state_dict(load_file(str(encoder)), strict=True, assign=True)
    with no_init_weights():
        base = Backbone(src.cfg)
        base.speech_generator = Generator(src.cfg)
    src.restore(base.bfloat16(), "")
    base.tie_weights()
    base.speech_generator.model.tie_weights()
    model = DynamicD2Model(base, tower)
    model.trainability = configure_stage3_trainability(model, tok, cfg)
    configure_task_prompts(model, tok)
    model.tokenizer = tok
    return model


def delta(model):
    return {
        n: p.detach().contiguous().cpu() for n, p in model.named_parameters() if p.requires_grad
    }


def load_duplex(root, output, device="cuda"):
    output = Path(output)
    model = joint(root, output / "encoder.safetensors")
    sd = load_file(str(output / "d2.safetensors"))
    if set(sd) != {n for n, p in model.named_parameters() if p.requires_grad}:
        raise ValueError("incomplete D2 adapter")
    model.load_state_dict(sd, strict=False)
    return model.to(device).eval().requires_grad_(False)
