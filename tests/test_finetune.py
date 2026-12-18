import io
import json
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

import train


class FineTuneTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.pt"
        self.last = self.root / "last.pt"
        self.episode = self.root / "episode.json"
        self.episode.write_text(json.dumps({
            "V": {"0": {}, "1": {"server": True, "c_v": 20}, "2": {}},
            "E": [{"u": u, "v": u+1, "b_l": 20, "d_l": 1} for u in (0, 1)],
            "F": [{"c_f": 2, "d_f": {"1": 1}}],
            "R": [{"T": 0, "st_r": 0, "d_r": 2, "F_r": [0], "b_r": 1, "d_max": 10}],
        }))

    def invoke(self, *args):
        argv = ["train.py", "--device", "cpu", "--train-file", str(self.episode),
                "--val-file", str(self.episode), "--checkpoint", str(self.last),
                "--csv", str(self.root / "train.csv"), "--log-dir", str(self.root / "tb"),
                "--save-replay-buffer", "--epochs", "1", "--finetune-from", str(self.source),
                *args]
        with patch.object(sys, "argv", argv):
            train.main()

    def test_transfer_resets_training_state_and_syncs_targets(self):
        cfg = train.Config(objective="pareto")
        cpu = torch.device("cpu")
        scales = dict(cfg.normalization_scales(), bandwidth=123.0)
        source = dict(vgae=train.MNVGAE(cfg).state_dict(), normalization_scales=scales,
                      epoch=40, global_ep=800, best_val_ar=1.0, best_val_cost=0.0,
                      vgae_opt={"invalid": True}, rng_states={"invalid": True})
        for key, agent in (("hl", train.HLAgent(cfg, cpu)), ("ll", train.LLAgent(cfg, cpu))):
            source[key + "_q"] = agent.q_net.state_dict()
            source[key + "_target_q"] = {}
            source[key + "_opt"] = {"invalid": True}
            source[key + "_buffer"] = ["old"]
            source[key + "_train_steps"] = 99
            source["epsilon_" + key] = 0.9
        torch.save(source, self.source)
        self.invoke()
        saved = torch.load(self.last, weights_only=True, map_location=cpu)
        self.assertEqual((saved["epoch"], saved["global_ep"]), (1, 1))
        self.assertEqual(saved["normalization_scales"], scales)
        self.assertEqual(saved["finetune_source"]["epoch"], 40)
        self.assertEqual(saved["warmup_epochs"], 0)
        self.assertTrue((self.root / "last_best.pt").is_file())
        # One SFC is too short for any gradient update.
        for name in ("vgae", "hl_q", "ll_q"):
            for k, value in source[name].items():
                self.assertTrue(torch.equal(value, saved[name][k]))
        for key in ("hl", "ll"):
            self.assertEqual(saved["epsilon_" + key], cfg.qnet.eps_end)
            self.assertEqual(saved[key + "_train_steps"], 0)
            self.assertFalse(saved[key + "_opt"]["state"])
            self.assertNotIn("old", saved[key + "_buffer"])
            for k, value in source[key + "_q"].items():
                self.assertTrue(torch.equal(value, saved[key + "_target_q"][k]))

    def test_rejects_conflicting_arguments_and_source_overwrite(self):
        self.source.touch()
        for args in (("--resume-train",), ("--pretrained-vgae", "other.pt"),
                     ("--ll-checkpoint", "other.pt"), ("--checkpoint", str(self.source)),
                     ("--best-checkpoint", str(self.source))):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.invoke(*args)
            self.assertEqual(error.exception.code, 2)

    def test_rejects_encoder_only_checkpoint(self):
        torch.save({"vgae": {}}, self.source)
        with self.assertRaisesRegex(ValueError, "full HRL checkpoint"):
            self.invoke()
        self.assertFalse(self.last.exists())
