"""Receding-horizon model predictive control (MPC) with a JEPA world model and a planner.

The control loop of LeWM's planning evaluation (LeJEPA / LeWM, "LeWorldModel"): plan from the
current frames to a goal frame, execute the first planned steps, then plan again. It is shared by
every world in `cleanjepa.worlds` and by `recipes/eval_plan.py`.
"""

from __future__ import annotations

import time

import torch

from cleanjepa.accel import gpu_normalize_pixels, synchronize
from cleanjepa.planners.cem import CEMSolver
from cleanjepa.planners.hjepa import HierarchicalPlanner
from cleanjepa.planners.lewam import LeWAMPlanner


class MPCPolicy:
    """Plan to a goal frame, buffer the kept steps per task, and replan when a task's buffer is empty.

    Planners work in normalized actions (`train_wm.py` normalizes with the dataset's mean and std); the
    policy maps the kept steps back to raw actions with the checkpoint's `action_stats`. Only active
    tasks whose buffer is empty are planned, so finished tasks cost nothing.

    History: with `history_size` H > 1 the planner sees the H newest frames and the H - 1 normalized
    actions between them (`past_actions`); before the first step the start frame is repeated H times
    with `rest_action` between copies, which needs `action_block` 1 (one frame per raw action). With
    H = 1 it sees only the newest frame and no past actions, as in LeWM's evaluation. A
    `LeWAMPlanner` also gets `history_pad` (the repeated start frames are padding, as in LeWAM
    training) and, with `goal_steps`, `steps_to_goal`.

    Args:
        planner: `plan(init_pixels, goal_pixels, action_dim, ...)` -> (B, T, action_block * A)
            normalized actions (CEMSolver, MPPISolver, GradientPlanner, LeWAMPlanner).
        act_mean: (A,) raw action mean of the training data.
        act_std: (A,) raw action std of the training data.
        img_size: The model's input size; frames are resized to it.
        device: Device of the planner's model.
        history_size: H, frames shown to the planner.
        action_block: Raw actions per model step (the checkpoint's frameskip).
        receding_horizon: Model steps executed per plan.
        rest_action: (A,) raw action that leaves the world unchanged (default: zeros).
        goal_steps: Model steps from the start to the goal, if the task defines it.
        warm_start: Carry the unexecuted tail of each plan into the next plan's initial mean,
            as LeWM's CEM solver does. Needs a planner with `supports_warm_start`; the default
            keeps the fixed zero mean.
    """

    def __init__(
        self,
        planner: object,
        act_mean: torch.Tensor,
        act_std: torch.Tensor,
        img_size: int,
        device: torch.device | str = "cpu",
        history_size: int = 1,
        action_block: int = 1,
        receding_horizon: int = 1,
        rest_action: torch.Tensor | None = None,
        goal_steps: int | None = None,
        warm_start: bool = False,
        eval_budget: int | None = None,
    ):
        if history_size > 1 and action_block != 1:
            raise ValueError(f"A frame history (history_size={history_size}) needs action_block 1, got {action_block}")
        if receding_horizon < 1:
            raise ValueError(f"receding_horizon must be >= 1, got {receding_horizon}")
        if warm_start and not getattr(planner, "supports_warm_start", False):
            raise ValueError("warm_start=True needs a planner with supports_warm_start (CEMSolver)")
        self.planner = planner
        self.device = torch.device(device)
        self.mean = act_mean.detach().float().to(self.device)
        self.std = act_std.detach().float().to(self.device)
        self.img_size, self.history_size = img_size, history_size
        self.action_block, self.receding_horizon, self.goal_steps = action_block, receding_horizon, goal_steps
        rest = torch.zeros_like(self.mean) if rest_action is None else rest_action.float().to(self.device)
        self.rest = (rest - self.mean) / self.std  # (A,) normalized
        self.warm_start = warm_start
        self.eval_budget = eval_budget
        self.next_init: torch.Tensor | None = None  # (B, unfilled steps, A) carried plan tail
        self.goal_px: torch.Tensor | None = None  # (B, 1, C, h, w) normalized goal frames
        self.frames: torch.Tensor | None = None  # (B, H, C, h, w) normalized history, oldest first
        self.past: torch.Tensor | None = None  # (B, H - 1, A) normalized actions between the frames
        self.last: torch.Tensor | None = None  # (B, A) normalized action that led to the newest frame
        self.plan_seconds: list[float] = []  # Wall time of each planner call.

    def _normalize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, C, H_img, W_img) uint8 -> (B, 1, C, h, w) normalized model inputs."""
        return gpu_normalize_pixels(frames.to(self.device)[:, None], img_size=self.img_size)

    def set_goal(self, goal_frames: torch.Tensor) -> None:
        """Set the goal frames, (B, C, H_img, W_img) uint8, and start a new episode."""
        self.goal_px = self._normalize_frames(goal_frames)
        self.frames = None
        self.next_init = None

    def act(self, frames: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
        """One raw action per task.

        Args:
            frames: (B, C, H_img, W_img) uint8 current frames.
            active: (B,) bool, tasks still running.

        Returns:
            (B, A) raw actions on the CPU; NaN rows for inactive tasks.
        """
        if self.goal_px is None:
            raise RuntimeError("Call set_goal before act")
        frame = self._normalize_frames(frames)  # (B, 1, C, h, w)
        active = active.to(self.device, torch.bool)
        B, H, A = frame.size(0), self.history_size, self.mean.numel()
        if self.frames is None:
            self.frames = frame.expand(-1, H, -1, -1, -1).contiguous()
            self.past = self.rest.expand(B, H - 1, A).contiguous()
            self.buffer = torch.zeros(B, self.receding_horizon * self.action_block, A, device=self.device)
            self.filled = torch.zeros(B, dtype=torch.long, device=self.device)  # Buffered raw actions.
            self.used = torch.zeros(B, dtype=torch.long, device=self.device)  # Of which executed.
            self.raw_steps = torch.zeros(B, dtype=torch.long, device=self.device)
        else:
            self.frames = torch.cat([self.frames[:, 1:], frame], dim=1)
            if H > 1:
                self.past = torch.cat([self.past[:, 1:], self.last[:, None]], dim=1)

        need = (active & (self.used == self.filled)).nonzero().squeeze(1)
        if len(need):
            extra: dict[str, torch.Tensor] = {}
            if H > 1:
                extra["past_actions"] = self.past[need]
            if self.warm_start and self.next_init is not None:
                extra["init_mean"] = self.next_init[need]
            sage = isinstance(self.planner, CEMSolver) and self.planner.sage is not None
            if sage or isinstance(self.planner, LeWAMPlanner):
                moves = self.raw_steps[need] // self.action_block  # Model steps executed so far.
                if not sage:
                    real = (moves + 1).clamp(max=H)  # Frames that are real observations.
                    extra["history_pad"] = torch.arange(H, device=self.device) < (H - real)[:, None]
                if self.goal_steps is not None:
                    extra["steps_to_goal"] = (self.goal_steps - moves).clamp(min=1).float()
                elif sage:
                    raise ValueError("SAGE requires goal_steps")
            elif isinstance(self.planner, HierarchicalPlanner) and self.eval_budget is not None:
                extra["steps_taken"] = int(self.raw_steps[need[0]].item())
                extra["eval_budget"] = int(self.eval_budget)
            synchronize(self.device)
            t0 = time.perf_counter()
            plan = self.planner.plan(self.frames[need], self.goal_px[need], action_dim=self.action_block * A, **extra)
            synchronize(self.device)
            self.plan_seconds.append(time.perf_counter() - t0)
            # (n, T, action_block * A) -> (n, kept * action_block, A): block t holds raw steps
            # t * action_block .. (t + 1) * action_block - 1 (row-major, as in training).
            keep = plan[:, : self.receding_horizon].detach().float()
            raw = keep.reshape(len(need), -1, A) * self.std + self.mean
            self.buffer[need, : raw.size(1)] = raw
            self.filled[need], self.used[need] = raw.size(1), 0
            if self.warm_start:
                rest = plan[:, self.receding_horizon :].detach().float()
                if self.next_init is None:
                    self.next_init = torch.zeros(B, rest.size(1), rest.size(2), device=rest.device, dtype=rest.dtype)
                self.next_init[need] = rest

        idx = self.used.clamp(max=self.buffer.size(1) - 1)
        action = self.buffer[torch.arange(B, device=self.device), idx]  # (B, A)
        action = torch.where(active[:, None], action, torch.full_like(action, float("nan")))
        self.used += active.long()
        self.raw_steps += active.long()
        self.last = torch.nan_to_num((action - self.mean) / self.std)
        return action.cpu()

    def record(self, executed: torch.Tensor) -> None:
        """Record the raw actions (B, A) the world actually executed (after clipping or
        discretization), so the history shows what happened rather than what was planned."""
        self.last = (executed.float().to(self.device) - self.mean) / self.std
