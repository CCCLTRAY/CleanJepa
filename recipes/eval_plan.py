"""Closed-loop goal-reaching evaluation of a world model in any planning world: toy, Grid9, or swm.

One loop for every world (`cleanjepa.worlds.planning`): each task pairs a start state with a goal
frame; `MPCPolicy` plans `--horizon` model steps from the current frames to the goal frame, executes
the first `receding_horizon` of them, and replans, for at most `--budget` steps. A task succeeds when
its world reaches the goal at any step; the episode then stops. Results use the
`cleanjepa.result/v1` format, with the result kind of the world (`plan_toy`, `plan_grid9`,
`plan_swm`).

Worlds (`--env`), each with its own task protocol, in its class docstring:
  toy           `ToyPlanningWorld`: reach a position in the toy square world (exact dynamics).
  grid9-l0..l5  `Grid9PlanningWorld`: reach a cell in a Grid9 level after a 12-move random walk.
                `--far` uses the harder distant-goal protocol (walk 200, at least 12 cells away;
                L0 gets a 16-step budget) and warm-starts CEM. It is defined for L0, L1, L2, and
                L4 only: on L3 the block rarely moves 12 cells, and on L5 the lookup baseline still
                solves almost every task, so neither level would measure distant-goal planning.
  pusht, tworoom, reacher, cube
                `SwmPlanningWorld`: LeWM's evaluation in stable-worldmodel, with start and goal
                states from `--data` (`cleanjepa.worlds.swm` lists its differences from LeWM's
                eval.py). swm runs the episodes; it needs `stable-worldmodel[env]`. LeWM draws
                the tasks from every episode of the file, so a model trained on it has seen them;
                `--held-out` draws them only from the episodes that the checkpoint's run held out
                for validation (`split_episodes`, with its `--val-group-key` groups), which needs
                `--data` to be the file that run trained on.
Unset flags take the world's defaults (`WORLD_DEFAULTS`, and `ENV_PRESETS` for swm).

Metrics: `success_rate`; `random/success_rate`, uniform random actions on the same tasks with the
same dynamics draws (the chance level, all worlds); `lookup/success_rate`, `LookupPolicy`
copying the actions recorded in the training file `--data` on the same tasks, with no model (the
memory level: on Grid9 with `--data`; on swm with `--lookup`, where under `--held-out` it copies
only the episodes that the checkpoint trained on); the world's final distance (`final_dist`,
`final_l1`); and `plan_ms`, the mean wall time of one planner call for all tasks that replan at once.
Without `--ckpt` only the baselines run.

Uncertainty: the `--num-eval` tasks are a sample, so a success rate over them is uncertain for a
single checkpoint too. Outside the metrics, the result keeps whether each policy solved each task
(`episode_successes`, `random/episode_successes`, `lookup/episode_successes`) and an `uncertainty`
entry: `ci95`, the 95% Wilson interval of each success rate over its tasks (`wilson`), printed after
the rate; and `paired_p`, for each baseline the exact p-value of McNemar's test that the model and
the baseline are equally good, from their outcomes on the same tasks (`paired_p`), printed as
`p vs <baseline>`. Both count the tasks as independent draws. Neither covers the spread across
training seeds, which `summarize_results.py` reports.

Planners: `cem` (`--topk` elites, the best tenth by default; LeWM's 30 on swm; `--warm-start`
carries the unexecuted plan tail into the next initial mean), `sage` (Grid9 only, use a
`train_sage.py` checkpoint with its trained horizon), `mppi` (`--mppi-noise-std`, the
fixed sampling std), `grad`
(JEPAWorldModel only), `direct` (`train_wm.py --intact` checkpoints only: INTACT's search-free
`DirectPlanner` takes the actor's mean action for the goal intent; the actor's previous action is
the last of the history's past actions, zeros on swm), `lewam` (LeWAM checkpoints only:
`LeWAMPlanner` refines `--num-proposals` samples of LeWAM's own policy with `--n-steps` Adam steps),
and `playwm` (`train_wm.py --playwm` checkpoints only: `PlayWMPlanner` rolls out proposer-guided
candidates and scores them with the steps-to-goal critic). Toy and Grid9 show the
planner the model's frame history, whose first frames repeat the start frame with the world's rest
action between copies (`LeWAMPlanner` treats them as padding); swm shows only the newest frame, as
LeWM's evaluation does.

Precision: `--amp bf16` runs the encoder and world-model rollout under autocast; goal costs and the
CEM/MPPI elite or weight computations stay FP32. The default is `none`, so existing protocols and
timings keep their FP32 behavior. `--compile-rollout` compiles batched rollouts with
`torch.compile(mode="reduce-overhead")` on CUDA for `cem`, `mppi`, `playwm`, and `hjepa`
(staying eager on CPU).

Memory: `--max-batch` caps how many candidate rollouts are evaluated at once and is the
peak-memory knob; it splits the rollouts into chunks and leaves the plan unchanged. `--num-samples`
(candidates per CEM iteration) also sets memory, but changes the planner. Patch representations
need far more memory per candidate than CLS. When planning runs out of memory, lower `--max-batch`
first, for example:
  python recipes/eval_plan.py --env grid9-l1 --ckpt runs/grid9_l1/epoch_10.pt --max-batch 4
The swm lookup (`--lookup`) holds the `thumbnails` of every frame of `--data`, its episodes padded
to the longest: 3 * (`--img-size` / `--lookup-pool`)^2 float64 numbers per frame. While it runs, it
also holds a few float64 distances from every task to every frame.

Toy and Grid9 have no official evaluation code: their protocol follows LeWM's MPC evaluation on
worlds whose dynamics are known exactly.

Examples:
  python recipes/train_wm.py --preset lewm --data CleanJepa/grid9-l1-maze/grid_l1.h5 --frameskip 1 --amp bf16 \\
      --save-dir runs/grid9_l1
  python recipes/eval_plan.py --env grid9-l1 --ckpt runs/grid9_l1/epoch_10.pt --out runs/grid9_l1/plan.json
  python recipes/eval_plan.py --env grid9-l1 --data CleanJepa/grid9-l1-maze/grid_l1.h5  # Random and lookup baselines.

  python recipes/eval_plan.py --env toy --ckpt runs/toy/epoch_30.pt --out runs/toy/plan.json

  MUJOCO_GL=egl python recipes/eval_plan.py --env pusht --ckpt runs/pusht_lewm/epoch_10.pt \\
      --data /path/to/pusht_expert_train.h5 --out runs/pusht_lewm/eval_seed42.json
  MUJOCO_GL=egl python recipes/eval_plan.py --env pusht --data /path/to/pusht_expert_train.h5 \\
      --lookup  # Random and lookup baselines.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection
from pathlib import Path

import torch

from cleanjepa import file_fingerprint, import_encoder_modules, pick_device
from cleanjepa.configs import from_dict
from cleanjepa.data import held_out_episodes, resolve_data
from cleanjepa.hub import load_world_model_for_eval
from cleanjepa.models import HJEPAWorldModel, LeWAM
from cleanjepa.models.sage import ActionPrior, SageConfig, SubgoalGenerator
from cleanjepa.planners import (
    CEMSolver,
    HierarchicalPlanner,
    LeWAMPlanner,
    MPCPolicy,
    build_planner,
)
from cleanjepa.results import make_result, paired_p, wilson, write_result
from cleanjepa.worlds import (
    Grid9PlanningWorld,
    LookupPolicy,
    PlanningWorld,
    RandomPolicy,
    SwmPlanningWorld,
    ToyPlanningWorld,
    thumbnails,
)
from cleanjepa.worlds.grid9 import LEVELS
from cleanjepa.worlds.swm import ENV_PRESETS, HDF5EvalDataset

GRID9_ENVS = tuple(f"grid9-{level}" for level in LEVELS)
# Distant goals only measure planning where the baselines do not already solve the level: L3's block
# rarely moves 12 cells (many tasks start at their goal), and L5's lookup still solves almost all.
FAR_ENVS = ("grid9-l0", "grid9-l1", "grid9-l2", "grid9-l4")
ENVS = ("toy", *GRID9_ENVS, *ENV_PRESETS)

# Defaults of the flags left unset, per world family.
WORLD_DEFAULTS: dict[str, dict] = {
    "toy": {"num_eval": 100, "num_samples": 300, "n_steps": 30, "seed": 0},
    "grid9": {"num_eval": 50, "horizon": 8, "budget": 25, "num_samples": 200, "n_steps": 5, "seed": 0},
    "swm": {"num_eval": 50, "num_samples": 300, "n_steps": 30, "topk": 30, "seed": 42},
}


def family(env: str) -> str:
    return "toy" if env == "toy" else "grid9" if env in GRID9_ENVS else "swm"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Closed-loop planning evaluation in toy, Grid9, and swm worlds.")
    p.add_argument("--env", choices=ENVS, required=True)
    p.add_argument(
        "--ckpt", type=str, default=None,
        help="World-model `.pt` checkpoint, `cleanjepa/v2` bundle, or Hub repo ID; omit to run only the baselines.",
    )  # fmt: skip
    p.add_argument(
        "--data", type=str, default=None,
        help="HDF5 file, a local path or <owner>/<repo>/<file> on the Hub. swm: the start and goal states come from it, "
        "and the actions that --lookup copies. "
        "Grid9: the training file whose recorded actions the lookup baseline copies (omit to skip that baseline).",
    )  # fmt: skip
    p.add_argument(
        "--encoder-module", action="append", default=[], metavar="MODULE",
        help="Import MODULE before building the model, for an encoder it registers with register_encoder (repeatable).",
    )  # fmt: skip
    p.add_argument("--planner", choices=["cem", "sage", "mppi", "grad", "direct", "lewam", "playwm", "hjepa"], default="cem")
    p.add_argument("--num-eval", type=int, default=None, help="Number of tasks (toy: 100, otherwise 50).")
    p.add_argument("--horizon", type=int, default=None, help="Planned model steps (toy: --reach-steps, Grid9: 8, swm: 5).")
    p.add_argument("--budget", type=int, default=None, help="Executed steps per task (toy: 2 * --reach-steps, Grid9: 25, swm: 50).")
    p.add_argument("--num-samples", type=int, default=None, help="CEM/MPPI candidates per iteration (Grid9: 200, otherwise 300).")
    p.add_argument("--n-steps", type=int, default=None, help="Planner iterations per replanning step (Grid9: 5, otherwise 30).")
    p.add_argument("--topk", type=int, default=None, help="CEM elites (swm: 30, otherwise the best tenth).")
    p.add_argument("--var-scale", type=float, default=1.0, help="CEM initial std (normalized action units).")
    p.add_argument("--warm-start", action="store_true", help="CEM: carry the unexecuted plan tail as the next initial mean.")
    p.add_argument("--max-batch", type=int, default=None, help="Candidate rollouts at once (bounds memory).")
    p.add_argument("--mppi-noise-std", type=float, default=1.0, help="mppi: fixed sampling std of the action perturbations.")
    p.add_argument("--amp", choices=["none", "bf16"], default="none",
                   help="Autocast dtype for planner rollouts; costs stay FP32 (default: none).")  # fmt: skip
    p.add_argument(
        "--compile-rollout", action="store_true",
        help="Compile batched rollouts on CUDA for cem, mppi, playwm, and hjepa (eager on CPU).",
    )  # fmt: skip
    p.add_argument("--num-proposals", type=int, default=32, help="lewam: policy samples per replanning step.")
    p.add_argument("--grad-tr", type=float, default=0.0, help="lewam: trust-region weight to the policy sample.")
    p.add_argument("--playwm-sigma", type=float, default=0.5, help="playwm: noise scale on proposer actions.")
    p.add_argument("--playwm-hold", type=int, default=1, help="playwm: steps each noise draw is held.")
    p.add_argument("--playwm-score", choices=["final", "min"], default="final",
                   help="playwm: score candidates by final step or min steps over horizon.")  # fmt: skip
    p.add_argument("--upper-horizon", type=int, default=None, help="hjepa: planning horizon for levels 2..N.")
    p.add_argument("--cost-level", type=int, default=None, help="hjepa: Level-1 cost-ladder projection target level.")
    p.add_argument("--action-cost-weight", type=float, default=0.0, help="hjepa: cross-level macro-action MSE weight.")
    p.add_argument("--seed", type=int, default=None, help="Seeds the tasks and the planner (swm: 42, otherwise 0).")
    p.add_argument("--device", type=str, default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, or cuda.")
    p.add_argument("--out", type=str, default=None, help="Optional cleanjepa.result/v1 JSON output path.")
    p.add_argument("--dry-run", action="store_true", help="Run the checks and task selection only (no rollouts).")
    toy = p.add_argument_group("toy")
    toy.add_argument("--reach-steps", type=int, default=3, help="K: every goal is reachable within K actions.")
    toy.add_argument("--threshold", type=float, default=0.1, help="Success distance in position units.")
    toy.add_argument("--size", type=int, default=16, help="Rendered frame size (resized to the model's).")
    toy.add_argument("--step-size", type=float, default=0.15)
    grid9 = p.add_argument_group("grid9")
    grid9.add_argument("--walk", type=int, default=12, help="Random moves from the start to the goal.")
    grid9.add_argument("--min-dist", type=int, default=None, help="Least goal distance in cells (default: 4, L3: 2).")
    grid9.add_argument("--far", action="store_true",
                       help="Distant Grid9 goals (L0/L1/L2/L4): walk 200, min-dist 12, L0 budget 16; "
                            "CEM warm-starts.")  # fmt: skip
    swm = p.add_argument_group("swm")
    swm.add_argument("--goal-offset", type=int, default=None, help="Steps from start to goal (preset: 25).")
    swm.add_argument("--receding-horizon", type=int, default=None, help="Blocks executed per plan (preset: 5).")
    swm.add_argument("--action-block", type=int, default=None, help="Env steps per block (preset: 5).")
    swm.add_argument("--img-size", type=int, default=224, help="Env render size (frames are resized to the model's).")
    swm.add_argument("--held-out", action="store_true",
                     help="Draw the tasks only from the episodes the checkpoint held out for validation.")  # fmt: skip
    swm.add_argument("--lookup", action="store_true",
                     help="Also run the lookup baseline, which copies the actions recorded in --data.")  # fmt: skip
    swm.add_argument("--lookup-pool", type=int, default=28,
                     help="Side in pixels of the squares whose mean colors the lookup compares (default: 28; larger squares need less memory).")  # fmt: skip
    args = p.parse_args(argv)

    kind = family(args.env)
    defaults = dict(WORLD_DEFAULTS[kind])
    if kind == "toy":
        defaults.update(horizon=args.reach_steps, budget=2 * args.reach_steps)
    if kind == "swm":
        defaults.update({k: v for k, v in ENV_PRESETS[args.env].items() if k != "env_name"})
        if args.data is None:
            p.error(f"--env {args.env} needs --data")
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if args.topk is None:
        args.topk = max(1, args.num_samples // 10)
    if args.far:
        if kind != "grid9":
            p.error("--far applies to --env grid9-<level> only")
        if args.env not in FAR_ENVS:
            reason = {
                "grid9-l3": "a 200-move random walk rarely moves the block 12 cells, so tasks often start at their goal",
                "grid9-l5": "the lookup baseline still solves almost every task",
            }.get(args.env, "the distant-goal protocol is not defined for this level")
            p.error(f"--far is not defined for {args.env}: {reason}.")
        args.walk, args.min_dist = 200, 12
        if args.env == "grid9-l0":
            args.budget = 16
        if args.planner == "cem":
            args.warm_start = True
    if args.planner == "sage":
        if kind != "grid9" or not args.ckpt or not Path(args.ckpt).is_file() or args.far:
            p.error("SAGE needs a train_sage.py --ckpt and a standard Grid9 environment")
        if args.var_scale != 1.0:
            p.error("--var-scale does not apply to SAGE's learned proposals")
    if args.warm_start and args.planner != "cem":
        p.error("--warm-start is implemented for --planner cem only")
    if args.max_batch is not None and args.max_batch < 1:
        p.error(f"--max-batch must be >= 1, got {args.max_batch}")
    if args.compile_rollout and args.planner not in ("cem", "mppi", "playwm", "hjepa"):
        p.error("--compile-rollout applies to --planner cem, mppi, playwm, and hjepa only")
    if args.held_out and kind != "swm":
        p.error("--held-out applies to the swm worlds, whose tasks come from --data")
    if args.held_out and args.ckpt is None:
        p.error("--held-out needs --ckpt to know which episodes were held out for validation")
    if args.lookup and kind != "swm":
        p.error("--lookup applies to the swm worlds; on Grid9 the lookup runs whenever --data is given")
    if kind == "swm" and not 1 <= args.receding_horizon <= args.horizon:
        p.error(f"--receding-horizon={args.receding_horizon} must be in [1, --horizon={args.horizon}]")
    return args


def make_world(args: argparse.Namespace) -> PlanningWorld:
    kind = family(args.env)
    if kind == "toy":
        return ToyPlanningWorld(args.num_eval, args.reach_steps, args.threshold, args.step_size, args.size, args.seed)
    if kind == "grid9":
        return Grid9PlanningWorld(args.env.removeprefix("grid9-"), args.num_eval, args.walk, args.min_dist, args.seed)
    try:
        import h5py  # noqa: F401
        import hdf5plugin  # noqa: F401
        import numpy  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Install the HDF5 extras (`pip install -e '.[wm]'`) to evaluate in swm ({exc}).") from exc
    path, source = resolve_data(args.data)
    episodes = held_out_episodes(args.ckpt, path) if args.held_out else None
    try:
        world = SwmPlanningWorld(args.env, path, args.num_eval, args.goal_offset, args.action_block,
                                 args.receding_horizon, args.img_size, args.seed, episodes)  # fmt: skip
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    world.data = {"path": args.data, "fingerprint": file_fingerprint(path), "source": source}
    return world


def load_recording(
    path: str, pool: int = 8, skip: Collection[int] = (), size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read a training file as the padded episodes that `LookupPolicy` takes.

    Grid9's files list their episodes in `ep_len` and `ep_offset`. LeWM's give every row its
    `episode_idx` and `step_idx`, and store NaN as the action of an episode's last step, which
    `LookupPolicy` never plays: no stretch starts at an episode's last frame.

    Args:
        path: HDF5 file with `pixels` (N, H, W, 3) uint8 and `action` (N, A).
        pool: The `thumbnails` pool.
        skip: Episodes to leave out: `episode_idx` values, or for Grid9 positions in `ep_len`.
        size: H and W that the frames must have, those of the frames the lookup compares them with.

    Returns:
        `thumbnails` (E, T, D) of the frames, actions (E, T, A), and lengths (E,), where T is the
        longest episode. Rows after an episode's length are padding. LeWM's episodes are in order
        of `episode_idx`.
    """
    try:
        import h5py
        import hdf5plugin  # noqa: F401
    except ImportError as exc:
        raise SystemExit(f"Install the HDF5 extras (`pip install -e '.[wm]'`) for the lookup baseline ({exc}).") from exc
    skipped = set(skip)
    with h5py.File(path, "r") as f:
        if size is not None and f["pixels"].shape[1:3] != (size, size):
            raise SystemExit(f"The lookup compares {size}x{size} frames (--img-size) with those of {path}, which "
                             f"are {f['pixels'].shape[1]}x{f['pixels'].shape[2]}; they must be the same size.")  # fmt: skip
        if "ep_len" in f:
            episodes = dict(enumerate(zip(f["ep_offset"][:].tolist(), f["ep_len"][:].tolist(), strict=True)))
        else:  # LeWM's layout: `HDF5EvalDataset` finds the rows of each episode and checks they are contiguous.
            lewm = HDF5EvalDataset(path)
            episodes = {e: (lewm.offsets[e], lewm.lengths[e]) for e in sorted(lewm.offsets)}
        offsets, lengths = torch.tensor([rows for e, rows in episodes.items() if e not in skipped]).T  # (2, E)
        actions = torch.from_numpy(f["action"][:]).float()  # (N, A)
        chunks = (torch.from_numpy(f["pixels"][i : i + 1000]) for i in range(0, len(actions), 1000))  # (n, H, W, 3)
        frames = torch.cat([thumbnails(chunk.permute(0, 3, 1, 2), pool) for chunk in chunks])  # (N, D)
    rows = (offsets[:, None] + torch.arange(int(lengths.max()))).clamp(max=len(actions) - 1)  # (E, T)
    return frames[rows], actions[rows], lengths


def model_action_dim(model: torch.nn.Module) -> int:
    """Action dimension of one model step: frameskip x raw action dim."""
    action_dim = getattr(model, "action_dim", None)
    if action_dim is None:
        raise TypeError(f"{type(model).__name__} does not expose an integer 'action_dim' attribute.")
    return int(action_dim)


def check_compatible(cfg: dict, model: torch.nn.Module, world: PlanningWorld) -> None:
    """Reject checkpoints whose actions cannot drive the world."""
    if cfg.get("synthetic"):
        raise SystemExit("This checkpoint was trained on synthetic data (the removed --synthetic flag), so it cannot be evaluated in an environment.")
    if cfg.get("frameskip") != world.action_block:
        raise SystemExit(f"Checkpoint frameskip={cfg.get('frameskip')} does not match the world's action_block={world.action_block}.")
    action_dim = model_action_dim(model)
    if action_dim != world.action_dim * world.action_block:
        raise SystemExit(
            f"Checkpoint action_dim={action_dim} does not match the world: {world.action_dim} x {world.action_block}."
        )


def make_planner(
    args: argparse.Namespace,
    model: torch.nn.Module,
    cfg: dict,
    device: torch.device,
    *,
    receding_horizon: int = 1,
    action_block: int = 1,
) -> object:
    lewam = isinstance(model, LeWAM)
    hjepa = isinstance(model, HJEPAWorldModel)
    if args.planner == "lewam" and not lewam:
        raise SystemExit("--planner lewam needs a train_lewam.py checkpoint.")
    if args.planner == "hjepa" and not hjepa:
        raise SystemExit("--planner hjepa needs a train_hjepa.py checkpoint.")
    if args.planner == "direct" and getattr(model, "intent_actor", None) is None:
        raise SystemExit("--planner direct needs a train_wm.py --intact checkpoint.")
    if args.planner == "playwm" and getattr(model, "goal_critic", None) is None:
        raise SystemExit("--planner playwm needs a train_wm.py --playwm checkpoint.")
    if args.planner == "grad" and lewam:
        raise SystemExit("--planner grad differentiates JEPAWorldModel.predict; use lewam, cem, or mppi for LeWAM.")
    if args.amp != "none" and args.planner in ("lewam", "direct"):
        raise SystemExit(f"--amp {args.amp} does not apply to --planner {args.planner}, which does not roll out candidates.")
    compile_rollout = bool(getattr(args, "compile_rollout", False))
    if compile_rollout and args.planner not in ("cem", "mppi", "playwm", "hjepa"):
        raise SystemExit(
            f"--compile-rollout does not apply to --planner {args.planner}; use cem, mppi, playwm, or hjepa."
        )
    if args.planner == "lewam":
        flow_rng = torch.Generator(device=device).manual_seed(args.seed)
        return LeWAMPlanner(model, horizon=args.horizon, num_proposals=args.num_proposals, grad_steps=args.n_steps,
                            trust_region=args.grad_tr, h_max=cfg["h_max"], generator=flow_rng)  # fmt: skip
    if args.planner == "hjepa":
        return HierarchicalPlanner(
            model,
            horizon=args.horizon,
            upper_horizon=args.upper_horizon,
            num_samples=args.num_samples,
            n_steps=args.n_steps,
            var_scale=args.var_scale,
            cost_level=args.cost_level,
            action_cost_weight=args.action_cost_weight,
            receding_horizon=receding_horizon,
            action_block=action_block,
            max_batch=args.max_batch,
            amp=args.amp,
            compile_rollout=compile_rollout,
            seed=args.seed,
        )
    if args.planner == "sage":
        payload = torch.load(args.ckpt, map_location="cpu", weights_only=True, mmap=True)
        if "sage_config" not in payload:
            raise SystemExit("--planner sage needs a train_sage.py checkpoint")
        settings = payload["sage_config"]
        spec = from_dict(SageConfig, settings["model"])
        spec.validate()
        if args.horizon != spec.horizon or not 1 <= args.walk <= spec.max_offset:
            raise SystemExit(f"SAGE requires --horizon {spec.horizon} and --walk in [1, {spec.max_offset}]")
        if payload["epoch"] <= settings["generator_epochs"]:
            raise SystemExit("SAGE requires a checkpoint with a trained action prior")
        gen = SubgoalGenerator(model.embed_dim, spec)
        prior = ActionPrior(model.embed_dim, model.action_dim, spec)
        gen.load_state_dict(payload["generator"])
        prior.load_state_dict(payload["prior"])
        return CEMSolver(model, args.horizon, args.num_samples, args.topk, args.n_steps,
                         min_std=1e-6, max_batch=args.max_batch, amp=args.amp,
                         sage=(gen.to(device).eval(), prior.to(device).eval()), seed=args.seed)
    if args.planner == "cem":
        return CEMSolver(model, horizon=args.horizon, num_samples=args.num_samples, topk=args.topk,
                         n_steps=args.n_steps, var_scale=args.var_scale, max_batch=args.max_batch, amp=args.amp,
                         compile_rollout=compile_rollout)  # fmt: skip
    return build_planner(
        args.planner, model, args.horizon, args.num_samples, args.n_steps, args.max_batch,
        intent_mode=cfg.get("intact_mode", "goal_displacement"), noise_std=args.mppi_noise_std, amp=args.amp,
        compile_rollout=compile_rollout,
        playwm_sigma=args.playwm_sigma, playwm_hold=args.playwm_hold, playwm_score=args.playwm_score, seed=args.seed,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    world = make_world(args)
    config: dict[str, object] = {k: getattr(args, k) for k in (
        "env", "ckpt", "planner", "num_eval", "horizon", "budget", "num_samples", "n_steps", "topk",
        "warm_start", "far", "held_out", "amp", "max_batch", "compile_rollout", "seed",
    )}  # fmt: skip
    config.update(world.protocol)
    if args.planner == "mppi":
        config["mppi_noise_std"] = args.mppi_noise_std
    if args.planner == "lewam":
        config.update(num_proposals=args.num_proposals, grad_tr=args.grad_tr)
    if args.planner == "playwm":
        config["playwm"] = {"sigma": args.playwm_sigma, "hold": args.playwm_hold, "score": args.playwm_score}
    if args.planner == "hjepa":
        config["hjepa"] = {
            "upper_horizon": args.upper_horizon,
            "cost_level": args.cost_level,
            "action_cost_weight": args.action_cost_weight,
        }

    device = model = cfg = action_stats = None  # Without --ckpt only the baselines run.
    if args.ckpt is None:
        config["planner"] = None
    else:
        device = pick_device(args.device)
        import_encoder_modules(args.encoder_module)
        model, cfg, action_stats = load_world_model_for_eval(args.ckpt, device)
        check_compatible(cfg, model, world)
        config["model"] = {k: cfg.get(k) for k in (
            "arch", "preset", "encoder", "rep", "head", "reg", "embed_dim", "history_size", "img_size", "patch_size",
            "frameskip", "epochs", "seed",
        )}  # fmt: skip
        config["train_data"] = cfg.get("data")
        config["device"] = device.type  # plan_ms depends on it.
    print(f"[CleanJepa Eval] env={args.env} tasks={world.num_tasks} planner={config['planner']} seed={args.seed}")

    if args.planner == "sage":
        config["sage_checkpoint"] = file_fingerprint(args.ckpt)
        if args.dry_run:
            make_planner(args, model, cfg, device)
    if args.dry_run:
        result = make_result(f"{world.kind}_preflight", {}, config, world.data, device=device)
        result.update(status="preflight_only", has_action_stats=action_stats is not None)
        if args.out:
            write_result(args.out, result)
        print("[CleanJepa Eval] dry run done. No rollouts were run; this is not a benchmark result.")
        return

    metrics: dict[str, float] = {}
    extra: dict[str, object] = {}
    solved: dict[str, list[bool]] = {}  # Success rate -> whether its policy solved each task.
    paired: dict[str, float] = {}  # Baseline's success rate -> p-value of the model against it.
    if world.random_actions(torch.Generator()) is not None:
        chance = world.rollout(RandomPolicy(world, torch.Generator().manual_seed(args.seed + 2)), args.budget)
        metrics["random/success_rate"] = chance["success"].float().mean().item()
        solved["random/success_rate"] = chance["success"].tolist()
    kind = family(args.env)
    if (kind == "grid9" and args.data is not None) or args.lookup:
        path, source = resolve_data(args.data)
        pool = 8 if kind == "grid9" else args.lookup_pool  # Grid9: one square per cell.
        config["lookup_data"] = {"path": args.data, "fingerprint": file_fingerprint(path), "source": source}
        config["lookup_pool"] = pool
        # The model never trained on the episodes held out from its run, so the lookup may not copy them either.
        skip = held_out_episodes(args.ckpt, path) if args.held_out else ()
        recording = load_recording(path, pool, skip, None if kind == "grid9" else args.img_size)
        lookup = LookupPolicy(*recording, args.budget, torch.Generator().manual_seed(args.seed + 3), pool)
        copied = world.rollout(lookup, args.budget)
        metrics["lookup/success_rate"] = copied["success"].float().mean().item()
        solved["lookup/success_rate"] = copied["success"].tolist()

    if model is not None:
        if action_stats is None:
            raise SystemExit("The checkpoint has no action_stats, so planned actions cannot be mapped to the world's units.")
        torch.manual_seed(args.seed)
        policy = MPCPolicy(
            make_planner(
                args, model, cfg, device,
                receding_horizon=world.receding_horizon, action_block=world.action_block,
            ),
            action_stats["mean"], action_stats["std"], cfg["img_size"], device,
            history_size=model.history_size if world.use_history else 1, action_block=world.action_block,
            receding_horizon=world.receding_horizon, rest_action=world.rest_action, goal_steps=world.goal_steps,
            warm_start=args.warm_start, eval_budget=args.budget,
        )  # fmt: skip
        out = world.rollout(policy, args.budget)
        metrics["success_rate"] = out["success"].float().mean().item()
        paired = {name: paired_p(out["success"].tolist(), baseline) for name, baseline in solved.items()}
        solved["success_rate"] = out["success"].tolist()
        for k, v in out.items():
            if k not in ("success", "steps", "env_seeds"):
                metrics[k] = v.float().mean().item()
        metrics["plan_ms"] = 1000 * sum(policy.plan_seconds) / max(len(policy.plan_seconds), 1)
        extra["planner_calls"] = len(policy.plan_seconds)
        if "env_seeds" in out:
            extra["env_seeds"] = out["env_seeds"].tolist()

    ci95 = {name: list(wilson(sum(outcomes), len(outcomes))) for name, outcomes in solved.items()}
    result = make_result(world.kind, metrics, config, world.data, device=device)
    result.update({name.replace("success_rate", "episode_successes"): outcomes for name, outcomes in solved.items()})
    result.update(extra, uncertainty={"ci95": ci95, "paired_p": paired})
    for k, v in metrics.items():
        interval = f" ({ci95[k][0]:.2f} to {ci95[k][1]:.2f})" if k in ci95 else ""
        print(f"{k:28s} {v:.4f}{interval}")
    for k, p in paired.items():
        print(f"{'p vs ' + k:28s} {p:.2g}")
    if args.out:
        write_result(args.out, result)


if __name__ == "__main__":
    main()
