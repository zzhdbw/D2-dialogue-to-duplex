import unittest
from unittest.mock import patch

import numpy as np
import torch

from .base import recipe
from .timeline import INTERRUPT, PAD, RESPONSE, F, bounds, build, denominators


class Timing(unittest.TestCase):
    def test_boundary(self):
        x = np.zeros(1600)
        x[:160] = 1
        x[480:800] = 0.01
        self.assertEqual(bounds(x), (480, 800))
        with self.assertRaises(ValueError):
            bounds(np.zeros(320))

    def test_interruption(self):
        user = {"path": "user"}
        assistant = {
            "path": "answer",
            "lexical": [11, 12, 13],
            "audio_ids": [151700] * 75 + [151643],
        }
        pool = [{"turns": [user, assistant] * 2}]

        def read(t):
            return np.full(F * (10 if t == user else 30), 0.1, dtype=np.float32)

        with (
            patch("conversion.timeline.read", read),
            patch("conversion.timeline.random.Random.random", return_value=0.2),
        ):
            b = build(pool, "conversation", 1337, True)
        e, f = b.episodes
        self.assertEqual(b.y[0, e.stop_frame], INTERRUPT)
        self.assertEqual(b.y[0, f.first_frame - 1], RESPONSE)
        self.assertEqual(b.y[0, f.first_frame + 3], PAD)
        self.assertEqual(e.slots()[-1][0], e.stop_frame)
        self.assertEqual(e.slots()[-1][-1], 151643)
        self.assertEqual(int((b.y == RESPONSE).sum()), 2)
        self.assertEqual(float(b.w[0, e.stop_frame]), 20)
        self.assertEqual(f.first_frame - e.stop_frame, 10)
        self.assertGreater(denominators([b], 0, b.frames)[1], 75)
        self.assertEqual(b.own.shape[-1], b.frames * 10)
        split = e.first_frame + 5
        self.assertEqual(
            sum(denominators([b], a, z)[1] for a, z in [(0, split), (split, b.frames)]),
            denominators([b], 0, b.frames)[1],
        )

    def test_xl(self):
        from d2_llama.model.xl import xl_decoder
        from transformers import Qwen2Config, Qwen2Model

        cfg = Qwen2Config(
            vocab_size=40,
            num_hidden_layers=2,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
        )
        model = Qwen2Model(cfg).eval()
        x = torch.randn(1, 11, 32, requires_grad=True)
        y = model(inputs_embeds=x, use_cache=False).last_hidden_state
        a, state = xl_decoder(model, x[:, :5], memory_tokens=12)
        b, state = xl_decoder(model, x[:, 5:], state, memory_tokens=12)
        torch.testing.assert_close(torch.cat([a, b], 1), y, atol=1e-5, rtol=1e-5)
        b.sum().backward()
        self.assertEqual(x.grad[:, :5].abs().sum(), 0)
        self.assertEqual(recipe()["optim"]["cosine_end_update"], 10000)


if __name__ == "__main__":
    unittest.main()
