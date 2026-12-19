"""HDF5 trajectory dataset for JEPA world models (LeWM format) and episode splits.

Files come from `resolve_data` (`cleanjepa.data.hub`): a local path or a dataset on the Hugging Face Hub.
"""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Hashable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from cleanjepa.accel import IMAGENET_MEAN, IMAGENET_STD
from cleanjepa.provenance import file_fingerprint


def split_episodes(
    episode_ids: Collection[int],
    val_fraction: float,
    seed: int = 0,
    groups: Mapping[int, Hashable] | None = None,
) -> tuple[list[int], list[int]]:
    """Split episode ids into (train, val) at random, keeping at least one episode on each side.

    Splitting by episode rather than by window keeps overlapping windows of one trajectory from
    landing on both sides, so validation measures generalization to unseen trajectories. Episodes
    that are not independent, such as noisy replays of one demonstration, would still land on both
    sides: with `groups`, whole groups are split instead, `val_fraction` of them.

    Args:
        episode_ids: Episodes to split.
        val_fraction: Share of the episodes (or groups) to hold out, in (0, 1).
        seed: Fixes which episodes are held out.
        groups: Optional group of each episode id (`episode_groups`). Groups of one episode are
            split as without `groups`.

    Returns:
        (train, val) sorted episode ids.
    """
    ids = sorted(int(i) for i in episode_ids)
    # Each group is a list of its episodes, in the order of its first episode.
    members: dict[Hashable, list[int]] = {}
    for i in ids:
        members.setdefault(i if groups is None else groups[i], []).append(i)
    units = list(members.values())
    if not 0 < val_fraction < 1 or len(units) < 2:
        what = "episodes" if groups is None else "groups"
        raise ValueError(
            f"Need 0 < val_fraction < 1 and at least 2 {what}, got {val_fraction} and {len(units)}"
        )
    order = torch.randperm(len(units), generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = min(len(units) - 1, max(1, round(val_fraction * len(units))))
    val = sorted(i for k in order[:n_val] for i in units[k])
    return sorted(set(ids) - set(val)), val


def episode_groups(path: str, key: str | None = None) -> dict[int, int]:
    """Group the episodes of an HDF5 trajectory file by the value of column `key` at their first step.

    In LeWM's Push-T file, every demonstration is replayed many times with different noise, from
    the same start `state`; grouping by that column keeps the replays on one side of
    `split_episodes`. A start is only a sign of a replay where episodes rarely start alike: in a
    small discrete world, unrelated episodes share start states too.

    Args:
        path: HDF5 file with `episode_idx` (or `ep_idx`), `step_idx`, and the column `key`.
        key: Column to group by, or None to give every episode a group of its own.

    Returns:
        {episode id: group id}, the same group for episodes whose first rows of `key` are equal.

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`, `numpy`).
    """
    import h5py
    import hdf5plugin  # noqa: F401
    import numpy as np

    with h5py.File(path, "r") as f:
        ep = f["episode_idx" if "episode_idx" in f else "ep_idx"][:]
        if key is None:
            return {int(e): int(e) for e in np.unique(ep)}
        if key not in f:
            raise ValueError(f"{path} has no column {key!r} to group episodes by")
        order = np.lexsort((f["step_idx"][:], ep))  # Rows by episode, then by step.
        begins = np.r_[True, ep[order][1:] != ep[order][:-1]]
        first = np.sort(order[begins])  # First row of each episode, in increasing order for h5py.
        start = f[key][first]
    _, group = np.unique(start.reshape(len(first), -1), axis=0, return_inverse=True)
    return dict(zip(ep[first].tolist(), group.ravel().tolist(), strict=True))


def held_out_episodes(ckpt: str, path: str) -> list[int]:
    """The episodes of `path` that the run which wrote `ckpt` held out for validation.

    Repeats that run's split of the same file: `split_episodes` over its episodes, with the
    `episode_groups` of its `val_group_key`. Checkpoints written before that setting existed were
    split without groups.
    """
    source = Path(ckpt)
    if source.is_dir():
        config_path = source / "config.json"
        if not config_path.is_file():
            raise SystemExit(f"--held-out: {ckpt} is not a cleanjepa/v2 bundle (missing config.json).")
        bundle = json.loads(config_path.read_text(encoding="utf-8"))
        cfg = bundle.get("config")
        if not isinstance(cfg, dict):
            raise SystemExit(f"--held-out: {ckpt}'s config.json has no world-model config.")
        metadata = bundle.get("metadata")
        trained_on = metadata.get("data_fingerprint") if isinstance(metadata, dict) else None
    else:
        if not source.is_file():
            raise SystemExit(f"--held-out: {ckpt} is neither a checkpoint nor a v2 bundle directory.")
        payload = torch.load(str(source), map_location="cpu", mmap=True)  # Only settings, not weights, are read.
        cfg, trained_on = payload["args"], payload.get("data_fingerprint")
    if trained_on is not None and trained_on != file_fingerprint(path):
        raise SystemExit(f"--held-out: the checkpoint was trained on another file than {path}, so its split does not apply.")
    if not cfg.get("val_fraction"):
        raise SystemExit("--held-out: the checkpoint was trained with --val-fraction 0, so it held out no episodes.")
    try:
        groups = episode_groups(path, cfg.get("val_group_key") or None)
    except ValueError as exc:
        raise SystemExit(f"--held-out: {exc}") from exc
    return split_episodes(list(groups), cfg["val_fraction"], cfg.get("val_split_seed", 0), groups)[1]


class HDF5TrajectoryDataset(Dataset):
    """Standard HDF5 trajectory dataset compatible with LeWM / stable-worldmodel `*_c1.h5` files.

    Args:
        episodes: Optional episode ids to keep (e.g. one side of `split_episodes`). Action statistics
            are always computed over the whole file, so train and validation sets normalize alike.
        prev_action: Also return `prev_action`, (frameskip * A,) the normalized action block before
            the window (raw zeros at an episode start), for INTACT's actor.

    Requires optional `[wm]` extras (`h5py`, `hdf5plugin`, `numpy`).
    """

    def __init__(
        self,
        path: str,
        num_steps: int = 4,
        frameskip: int = 5,
        img_size: int = 224,
        return_uint8: bool = False,
        episodes: Collection[int] | None = None,
        prev_action: bool = False,
    ):
        super().__init__()
        import h5py
        import hdf5plugin  # noqa: F401
        import numpy as np

        self.path = path
        self.num_steps = num_steps
        self.frameskip = frameskip
        self.img_size = img_size
        self.return_uint8 = return_uint8
        self.prev_action = prev_action
        self._file = None
        self._pid: int | None = None

        with h5py.File(path, "r") as f:
            ep_key = "episode_idx" if "episode_idx" in f else "ep_idx"
            ep = f[ep_key][:]
            self.all_episodes = np.unique(ep)
            step = f["step_idx"][:]
            actions = f["action"][:]
            valid = actions[~np.isnan(actions).any(axis=-1)]
            self.act_mean = torch.from_numpy(valid.mean(axis=0).astype("float32"))
            self.act_std = torch.from_numpy((valid.std(axis=0) + 1e-6).astype("float32"))
            self.raw_action_dim = int(actions.shape[-1])
            self.action_dim = self.raw_action_dim * frameskip

            # Ensure all num_steps action blocks [start + t*frameskip : start + (t+1)*frameskip] stay within the episode.
            span = num_steps * frameskip - 1
            idx = np.arange(max(0, len(ep) - span))
            ok = (ep[idx + span] == ep[idx]) & (step[idx + span] == step[idx] + span)
            if episodes is not None:
                ok &= np.isin(ep[idx], np.asarray(list(episodes)))
            self.indices = idx[ok]
            if len(self.indices) == 0:
                raise ValueError(f"{path} has no episode with {num_steps * frameskip} consecutive steps")
            # A window has a previous action block when the frameskip steps before it are in its episode.
            before = self.indices - frameskip
            self.has_prev = (before >= 0) & (ep[before.clip(0)] == ep[self.indices])
            self.has_prev &= step[before.clip(0)] == step[self.indices] - frameskip

        self.mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    def _open(self):
        pid = os.getpid()
        if self._file is None or self._pid != pid:
            import h5py
            import hdf5plugin  # noqa: F401

            self._file = h5py.File(self.path, "r")
            self._pid = pid
        return self._file

    def __getstate__(self) -> dict[str, Any]:
        # An open h5py handle cannot be pickled; a copy sent to a spawned worker reopens the file.
        return {**self.__dict__, "_file": None, "_pid": None}

    def __len__(self) -> int:
        return len(self.indices)

    def frame_indices(self, i: int) -> np.ndarray:
        """Absolute frame rows read by window `i`: `(num_steps,)` int64 indices."""
        start = int(self.indices[i])
        return start + np.arange(self.num_steps, dtype=np.int64) * self.frameskip

    def _prepare_pixels(self, px: torch.Tensor) -> torch.Tensor:
        """Raw `(N, H, W, C)` frames -> `(N, C, H, W)` uint8 or normalized float."""
        px = px.permute(0, 3, 1, 2)
        if not self.return_uint8:
            px = px.float() / 255.0
            if px.shape[-1] != self.img_size or px.shape[-2] != self.img_size:
                px = torch.nn.functional.interpolate(
                    px, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False
                )
            px = (px - self.mean) / self.std
        return px

    def read_frames(self, rows: Iterable[int]) -> torch.Tensor:
        """Read absolute frame rows -> `(len(rows), C, H, W)` pixels, prepared like `__getitem__`."""
        rows = np.asarray(list(rows), dtype=np.int64)
        if rows.size == 0:
            dtype = torch.uint8 if self.return_uint8 else torch.float32
            return torch.empty((0, 3, self.img_size, self.img_size), dtype=dtype)
        if (rows < 0).any():
            raise IndexError("frame rows must be non-negative")
        unique, inverse = np.unique(rows, return_inverse=True)
        raw = torch.from_numpy(self._open()["pixels"][unique])  # (U, H, W, C)
        return self._prepare_pixels(raw)[torch.from_numpy(inverse)]

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        """Window i -> pixels (T, C, H, W) (uint8 or normalized float) and actions (T, frameskip * A)."""
        f = self._open()
        start = int(self.indices[i])
        T, fs = self.num_steps, self.frameskip
        # One strided read for the frames and one slice for the actions. Pixels are stored in compressed
        # chunks of many frames that do not fit the default 1 MB HDF5 chunk cache, so a separate read
        # per frame decompressed the same chunk again for every frame of the window.
        px = self._prepare_pixels(
            torch.from_numpy(f["pixels"][start : start + (T - 1) * fs + 1 : fs])  # (T, H, W, C)
        )

        act = torch.from_numpy(f["action"][start : start + T * fs]).float()  # (T * frameskip, A)
        # Normalize first (as LeWM does), so a missing action becomes the mean action.
        act = torch.nan_to_num((act - self.act_mean) / self.act_std, nan=0.0)
        # Row-major reshape: step t holds the frameskip raw actions start + t * fs .. start + (t + 1) * fs - 1.
        out = {"pixels": px, "action": act.reshape(T, fs * act.size(-1))}
        if self.prev_action:
            # The action block before the window (INTACT's previous action); at an episode start the raw
            # action is zero, as the official INTACT loader pads, then normalized like every action.
            if self.has_prev[i]:
                prev = torch.from_numpy(f["action"][start - fs : start]).float()
            else:
                prev = torch.zeros(fs, act.size(-1))
            prev = torch.nan_to_num((prev - self.act_mean) / self.act_std, nan=0.0)
            out["prev_action"] = prev.reshape(fs * act.size(-1))
        return out
