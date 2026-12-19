"""SAGE trajectory likelihood, two-stage training and Grid9 planning."""

import json
import math
from pathlib import Path

import pytest
import torch
from helpers import _load_recipe, _toy_args, _train

from cleanjepa.configs import load_config
from cleanjepa.models.sage import (
    ActionPrior,
    SageConfig,
    SubgoalGenerator,
    sample_plans,
    trajectory_loss,
)
from cleanjepa.planners import CEMSolver


def test_trajectory_mixture():
    # Each mode misses exactly one step by 2. Switching modes mid-plan would give zero error.
    means = torch.tensor([[[[0.0], [2.0]], [[2.0], [0.0]]]])
    logits = torch.tensor([[0.0, 1.0]])
    loss = trajectory_loss(logits, means, torch.zeros_like(means), torch.zeros(1, 2, 1))
    assert loss.item() == pytest.approx(math.log(2 * math.pi) + 2 + 0.05)
    plans = sample_plans(logits, means, torch.full_like(means, -100.0), 20, torch.Generator())
    assert torch.equal(plans[:, 0], means[:, 1])
    assert (plans.sum(2) == 2).all()


def test_grid9_config():
    path = Path(__file__).resolve().parents[1] / "configs" / "sage_grid9.yaml"
    cfg = load_config(_load_recipe("train_sage").TrainConfig, path)
    cfg.model.validate()
    assert cfg.model.horizon == 4


def test_local_goal():
    gen = SubgoalGenerator(4, SageConfig(horizon=2, hidden_dim=8, generator_depth=1))
    torch.nn.init.zeros_(gen.delta_head.weight)
    torch.nn.init.ones_(gen.delta_head.bias)
    goal = torch.zeros(3, 1, 4)
    local = gen(torch.zeros(3, 3, 4), goal, torch.tensor([1, 2, 3]))
    assert torch.equal(local[:2], goal[:2])
    assert (local[2] == 1).all()


def test_cem_local_scoring(monkeypatch):
    cfg = SageConfig(horizon=2, hidden_dim=8, generator_depth=1, prior_depth=1)
    gen, prior = SubgoalGenerator(4, cfg), ActionPrior(4, 2, cfg)
    torch.nn.init.zeros_(gen.delta_head.weight)
    torch.nn.init.ones_(gen.delta_head.bias)
    model = torch.nn.Linear(4, 4)
    model.encode_pixels = model.rollout = torch.clone
    pools = []

    def score(model, history, past, candidates, goal, *args, **kwargs):
        assert (goal == 1).all()
        pools.append(candidates.clone())
        return torch.arange(candidates.size(1)).expand(len(goal), -1)

    monkeypatch.setattr("cleanjepa.planners.cem.rollout_costs", score)
    solver = CEMSolver(model, 2, 6, 2, 2, sage=(gen, prior))
    plan = solver.plan(torch.zeros(2, 3, 4), torch.zeros(2, 1, 4), 2, steps_to_goal=torch.tensor([3, 4]))
    assert len(pools) == 2
    assert torch.equal(pools[1][:, 0], pools[0][:, :2].mean(1))
    assert torch.equal(plan, pools[1][:, :2].mean(1))


def test_train_resume_plan(tmp_path, monkeypatch):
    wm = tmp_path / "wm"
    _train(
        monkeypatch,
        _load_recipe("train_wm"),
        *_toy_args(tmp_path, episodes=10, steps=9),
        "--epochs",
        "1",
        "--save-dir",
        str(wm),
    )
    train = _load_recipe("train_sage").main
    args = [
        "--ckpt", str(wm / "epoch_01.pt"),
        "--device", "cpu",
        "--model.hidden-dim", "16",
        "--model.heads", "2",
        "--model.generator-depth", "1",
        "--model.prior-depth", "1",
        "--model.horizon", "2",
        "--model.max-offset", "4",
        "--pairs", "12",
        "--val-pairs", "6",
        "--batch-size", "4",
        "--generator-epochs", "2",
        "--prior-epochs", "2",
    ]  # fmt: skip
    out = tmp_path / "heads"
    train([*args, "--save-dir", str(out)])
    final = out / "epoch_04.pt"
    ref = torch.load(final, weights_only=True)
    frozen = torch.load(wm / "epoch_01.pt", map_location="cpu", weights_only=True)
    for name, weight in frozen["model"].items():
        assert torch.equal(ref["model"][name], weight)
    for epoch in (1, 3):
        dest = tmp_path / str(epoch)
        resume = [*args, "--save-dir", str(dest), "--resume", str(out / f"epoch_0{epoch}.pt")]
        with pytest.raises(SystemExit, match="mismatch"):
            train([*resume, "--lr", "0.5"])
        train(resume)
        restored = torch.load(dest / final.name, weights_only=True)
        for key in ("generator", "prior"):
            for name, weight in ref[key].items():
                assert torch.equal(restored[key][name], weight)
    plan = _load_recipe("eval_plan").main
    path = tmp_path / "result.json"
    opts = [
        "--planner", "sage",
        "--env", "grid9-l0",
        "--walk", "4",
        "--device", "cpu",
        "--num-eval", "3",
        "--budget", "3",
        "--num-samples", "6",
        "--topk", "2",
        "--n-steps", "2",
        "--out", str(path),
        "--ckpt", str(final),
    ]  # fmt: skip
    with pytest.raises(SystemExit, match="horizon"):
        plan(opts)
    plan([*opts, "--horizon", "2"])
    assert len(json.loads(path.read_text())["episode_successes"]) == 3
