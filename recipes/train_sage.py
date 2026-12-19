r"""Train SAGE on a frozen LeWM (Cheng et al., arXiv:2607.17973).

    python recipes/train_wm.py --preset lewm --frameskip 1 --amp bf16 \
        --data CleanJepa/grid9-l1-maze/grid_l1.h5 --save-dir runs/maze
    python recipes/train_sage.py --config configs/sage_grid9.yaml \
        --ckpt runs/maze/epoch_10.pt --save-dir runs/maze-sage
    python recipes/eval_plan.py --env grid9-l1 --planner sage --horizon 4 \
        --ckpt runs/maze-sage/epoch_09.pt --out runs/maze-sage/result.json

Grid9 adaptation: train one option length per run on equal-length RGB episodes,
without proprioception. Predict the goal residual, then train the trajectory prior
on frozen generated targets. Grid9 executes one move per plan. Its walk length is
an offset proxy, not the shortest path. Use the same --horizon for the CEM control.

The checkpoint includes the frozen backbone and both heads. Resume a training
checkpoint with --resume and the original arguments. Validation uses the backbone's
held-out episodes. For matched runs, keep the exact backbone and training file. A fresh bf16
backbone can differ across runs. Override --model.horizon and the evaluation
--horizon together for the 2- and 8-step variants.
"""

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor
from torch.nn import functional as F

from cleanjepa import file_fingerprint, gpu_normalize_pixels, pick_device, run_metadata
from cleanjepa.checkpoint import save_world_model
from cleanjepa.configs import config_mismatches, parse_config_cli, to_dict
from cleanjepa.data import held_out_episodes, resolve_data
from cleanjepa.hub import load_world_model_for_eval
from cleanjepa.models import JEPAWorldModel
from cleanjepa.models.sage import ActionPrior, SageConfig, SubgoalGenerator, trajectory_loss
from cleanjepa.training import append_jsonl, prepare_save_dir, prune_checkpoints, seed_epoch


@dataclass
class TrainConfig:
    """Grid9 SAGE training settings."""

    ckpt: str = ""
    data: str = ""
    save_dir: str = ""
    resume: str = ""
    device: str = "auto"
    model: SageConfig = field(default_factory=SageConfig)
    generator_epochs: int = 6
    prior_epochs: int = 3
    batch_size: int = 128
    pairs: int = 400000
    val_pairs: int = 40000
    lr: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 148
    keep_last: int = 0


@torch.no_grad()
def _encode(
    path: str, wm: JEPAWorldModel, stats: dict, size: int, held: list[int], device: torch.device
):
    """Encode each split once, keeping the reference's frame order and batch boundaries."""
    import h5py
    import numpy as np

    splits = []
    with h5py.File(path) as db:
        ids = db["episode_idx" if "episode_idx" in db else "ep_idx"][:]
        episodes, counts = np.unique(ids, return_counts=True)
        length = int(counts[0])
        if not (
            np.all(counts == length)
            and np.array_equal(ids, np.repeat(episodes, length))
            and np.array_equal(db["step_idx"][:], np.tile(np.arange(length), len(episodes)))
        ):
            raise ValueError("Expected ordered, equal-length Grid9 episodes")
        actions = torch.from_numpy(db["action"][:]).float().to(device)
        if actions.shape != (len(ids), wm.action_dim) or not torch.isfinite(actions).all():
            raise ValueError("Expected finite Grid9 action vectors")
        actions = (actions - stats["mean"].to(device)) / stats["std"].to(device)
        pixels = db["pixels"][:]
        val = np.isin(ids, held)
        for mask in (~val, val):
            px = pixels[mask]
            # Static levels have many repeated frames. Restore their multiplicity before sampling.
            inverse = None
            if db.attrs.get("level") != "l2":
                hashes = [hashlib.sha256(x).digest() for x in px]
                _, index, inverse = np.unique(hashes, return_index=True, return_inverse=True)
                px = px[index]
            encoded = []
            for part in torch.from_numpy(px).split(192):
                x = gpu_normalize_pixels(
                    part.to(device).permute(0, 3, 1, 2)[:, None], img_size=size
                )
                encoded.append(wm.encode_pixels(x)[:, 0].float())
            z = torch.cat(encoded)
            if inverse is not None:
                z = z[torch.as_tensor(inverse.ravel(), device=device)]
            splits.append(
                (
                    z.reshape(-1, length, wm.embed_dim),
                    actions[torch.as_tensor(mask, device=device)].reshape(
                        -1, length, wm.action_dim
                    ),
                )
            )
    return splits


def _pairs(z: Tensor, history: int, offsets: range, limit: int, rng: torch.Generator) -> Tensor:
    """Balance unique (episode, current frame, goal offset) triples across offsets."""
    rows = []
    for dt in offsets:
        starts = z.size(1) - dt - history + 1
        if starts <= 0 or limit < len(offsets):
            raise ValueError("Need a full history and goal for every offset and enough pairs")
        ids = torch.randperm(len(z) * starts, device=z.device, generator=rng)[
            : limit // len(offsets)
        ]
        rows.append(
            torch.stack((ids // starts, history - 1 + ids % starts, torch.full_like(ids, dt)), 1)
        )
    return torch.cat(rows)


def main(argv: list[str] | None = None) -> None:
    """Fit the generator and prior in sequence, checkpointing each epoch."""
    cfg = parse_config_cli(TrainConfig, argv)
    cfg.model.validate()
    if (
        not cfg.ckpt
        or not cfg.save_dir
        or cfg.keep_last < 0
        or cfg.lr <= 0
        or cfg.weight_decay < 0
        or min(cfg.generator_epochs, cfg.prior_epochs, cfg.batch_size) < 1
    ):
        raise SystemExit(
            "Provide --ckpt, --save-dir, positive epochs, batch size and lr, nonnegative weight decay and retention"
        )
    device = pick_device(cfg.device)
    wm, args, stats = load_world_model_for_eval(cfg.ckpt, device)
    if (
        not isinstance(wm, JEPAWorldModel)
        or wm.representation != "cls"
        or wm.action_dim != 2
        or args["frameskip"] != 1
        or stats is None
    ):
        raise SystemExit("SAGE requires a Grid9 CLS world model with frameskip 1 and action stats")
    wm.eval().requires_grad_(False)
    path, source = resolve_data(cfg.data or args["data"])
    held = held_out_episodes(cfg.ckpt, path)
    fingerprint = file_fingerprint(path)
    backbone = Path(cfg.ckpt)
    identity = file_fingerprint(backbone / "model.safetensors" if backbone.is_dir() else backbone)
    out = Path(cfg.save_dir)
    provenance = run_metadata(device)
    settings = to_dict(cfg)
    start = step = 0
    resume = None
    if cfg.resume:
        resume = torch.load(cfg.resume, map_location="cpu", weights_only=True)
        diff = config_mismatches(
            resume["sage_config"], settings, ignore={"resume", "save_dir", "keep_last"}
        )
        if diff or resume["backbone"] != identity or resume["data_fingerprint"] != fingerprint:
            raise SystemExit(f"--resume mismatch in SAGE settings, backbone or dataset: {diff}")
        start, step = resume["epoch"], resume["global_step"]
    prepare_save_dir(out, cfg.resume or None, step)
    splits = _encode(path, wm, stats, args["img_size"], held, device)
    latent_std = float(splits[1][0].flatten(0, 1).std(0).mean())
    torch.manual_seed(cfg.seed)
    gen = SubgoalGenerator(wm.embed_dim, cfg.model).to(device)
    torch.manual_seed(cfg.seed + 1)
    prior = ActionPrior(wm.embed_dim, wm.action_dim, cfg.model).to(device)
    if resume:
        gen.load_state_dict(resume["generator"])
        prior.load_state_dict(resume["prior"])
    k = cfg.model.horizon
    hist = torch.arange(1 - wm.history_size, 1, device=device)
    times = torch.arange(k, device=device)
    for phase, net in enumerate((gen, prior)):
        if phase:
            gen.requires_grad_(False).eval()
        first = cfg.generator_epochs if phase else 0
        last = first + (cfg.prior_epochs if phase else cfg.generator_epochs)
        if start >= last:
            continue
        opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        if start > first:
            opt.load_state_dict(resume["optimizer"])
        # Separate streams preserve the reference shuffle order even with validation or resume.
        rng = torch.Generator(device=device).manual_seed(cfg.seed + phase)
        offsets = range(k + 1 - phase, cfg.model.max_offset + 1)
        train = _pairs(splits[0][0], wm.history_size, offsets, cfg.pairs, rng)
        val = _pairs(
            splits[1][0],
            wm.history_size,
            offsets,
            cfg.val_pairs,
            torch.Generator(device=device).manual_seed(cfg.seed + phase),
        )
        for epoch in range(first + 1, last + 1):
            order = torch.randperm(len(train), device=device, generator=rng)
            if epoch <= start:
                continue
            seed_epoch(cfg.seed, epoch)
            metrics = {"val_latent_std": latent_std}
            for name, (z, a), rows in zip(
                ("train", "val"), splits, (train[order], val), strict=True
            ):
                training = name == "train"
                net.train(training)
                total = z.new_zeros(())
                for j, batch in enumerate(rows.split(cfg.batch_size)):
                    ep, t, dt = batch.T
                    history = z[ep[:, None], t[:, None] + hist]
                    goal = z[ep, t + dt][:, None]
                    with torch.set_grad_enabled(training and phase == 0):
                        local = gen(history, goal, dt)
                    with torch.set_grad_enabled(training):
                        if phase == 0:
                            target = z[ep, t + k][:, None]
                            loss = F.smooth_l1_loss(local, target, beta=0.05) + 0.1 * (
                                1 - F.cosine_similarity(local.flatten(1), target.flatten(1)).mean()
                            )
                        else:
                            params = prior(history, local, goal, dt)
                            actions = a[ep[:, None], t[:, None] + times]
                            loss = trajectory_loss(*params, actions)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            net.parameters(), 1.0, error_if_nonfinite=True
                        )
                        opt.step()
                        step += 1
                        if j % 500 == 0:
                            print(phase, epoch, j, float(loss.detach()), flush=True)
                    total += loss.detach() * len(batch)
                metrics[name] = float(total) / len(rows)
            print(epoch, metrics, flush=True)
            append_jsonl(out / "metrics.jsonl", dict(step=step, epoch=epoch, **metrics))
            save_world_model(
                out / f"epoch_{epoch:02d}.pt",
                wm,
                args,
                stats,
                optimizer=opt,
                epoch=epoch,
                global_step=step,
                provenance=provenance,
                data_fingerprint=fingerprint,
                extra=dict(
                    sage_config=settings,
                    backbone=identity,
                    generator=gen.state_dict(),
                    prior=prior.state_dict(),
                    data_source=source,
                ),
            )
            prune_checkpoints(out, keep_last=cfg.keep_last)


if __name__ == "__main__":
    main()
