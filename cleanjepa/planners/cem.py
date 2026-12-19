"""Batched Cross-Entropy Method (CEM) planner for latent JEPA world models."""

from __future__ import annotations

import torch

from cleanjepa.models.jepa import JEPAWorldModel
from cleanjepa.models.sage import ActionPrior, SubgoalGenerator, sample_plans
from cleanjepa.planners._common import check_amp, compile_rollout_fn, prepare_context, rollout_costs
from cleanjepa.utils import eval_mode


class CEMSolver:
    """Latent-space MPC with Gaussian or SAGE initialization (Cheng et al., arXiv:2607.17973).

    SAGE uses its local target for both the trajectory prior and the rollout cost. After
    the first fit it retains the elite mean as candidate zero in each refinement.

    Args:
        model: Trained JEPAWorldModel.
        horizon: Number of future action steps to optimize.
        num_samples: Candidate trajectories sampled per iteration.
        topk: Number of elite trajectories used to refit mean/std.
        n_steps: Number of CEM refinement iterations.
        var_scale: Initial sampling standard deviation.
        min_std: Lower bound on sampling std to avoid premature collapse.
        action_clip: Optional symmetric bound [-action_clip, action_clip] on sampled actions.
        max_batch: Candidate rollouts evaluated at once (None: all B * S); bounds memory, same result.
        amp: Run encoder and rollout under bf16 autocast (`none` or `bf16`); costs and the elite
            updates stay FP32.
        sage: Frozen subgoal generator and action prior, or None for ordinary CEM.
        seed: Random stream for SAGE proposals and refinement.
        compile_rollout: Compile the batched rollout with `torch.compile(mode="reduce-overhead")`
            on CUDA, which captures CUDA graphs for fixed shapes. CPU and unsupported devices stay
            eager.
    """

    supports_warm_start = True

    def __init__(
        self,
        model: JEPAWorldModel,
        horizon: int = 5,
        num_samples: int = 300,
        topk: int = 30,
        n_steps: int = 30,
        var_scale: float = 1.0,
        min_std: float = 1e-3,
        action_clip: float | None = None,
        max_batch: int | None = None,
        amp: str = "none",
        compile_rollout: bool = False,
        sage: tuple[SubgoalGenerator, ActionPrior] | None = None,
        seed: int = 0,
    ):
        if not 1 <= topk <= num_samples:
            raise ValueError(f"topk={topk} must be in [1, num_samples={num_samples}]")
        self.sage = sage
        self.rng = None
        if sage is not None:
            if any(head.cfg.horizon != horizon for head in sage) or n_steps < 1:
                raise ValueError("SAGE requires the trained horizon and at least one CEM round")
            self.supports_warm_start = False
            self.rng = torch.Generator(device=next(model.parameters()).device).manual_seed(seed)
        self.model = model
        self.horizon = horizon
        self.num_samples = num_samples
        self.topk = topk
        self.n_steps = n_steps
        self.var_scale = var_scale
        self.min_std = min_std
        self.action_clip = action_clip
        self.max_batch = max_batch
        self.amp = check_amp(amp)
        self.compile_rollout = bool(compile_rollout)
        self._compiled_rollout = None

    @torch.no_grad()
    def plan(
        self,
        init_pixels: torch.Tensor,
        goal_pixels: torch.Tensor,
        action_dim: int,
        past_actions: torch.Tensor | None = None,
        init_mean: torch.Tensor | None = None,
        steps_to_goal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Optimize an action sequence of shape (B, horizon, action_dim) to reach goal_pixels.

        Args:
            init_pixels: (B, H, C, H_img, W_img) history frames.
            goal_pixels: (B, 1, C, H_img, W_img) target goal frame.
            action_dim: Dimensionality of each action step.
            past_actions: Optional (B, H - 1, action_dim) past transitions between history frames.
            steps_to_goal: (B,) remaining goal offsets for SAGE.
            init_mean: Optional (B, h, action_dim) warm-start mean with h <= horizon. Missing
                steps are zero-padded, as LeWM does with a non-Actionable model. The sampling std
                is still initialized to `var_scale`; only the mean carries over.
        """
        with eval_mode(self.model):
            B = init_pixels.size(0)
            S = self.num_samples
            device = init_pixels.device

            # One copy of the history per batch item; rollout_costs gathers it per chunk of candidates.
            init_emb, past, goal_emb = prepare_context(
                self.model, init_pixels, goal_pixels, action_dim, past_actions, 1, amp=self.amp
            )

            if self.sage is not None:
                if steps_to_goal is None or init_mean is not None:
                    raise ValueError("SAGE needs remaining goal steps and does not use a warm start")
                generator, prior = self.sage
                local = generator(init_emb, goal_emb, steps_to_goal)
                params = prior(init_emb, local, goal_emb, steps_to_goal)
                candidates = sample_plans(*params, S, self.rng)
                goal_emb = local
            else:
                mean = self._initial_mean(init_mean, B, action_dim, device)
                std = torch.full((B, self.horizon, action_dim), self.var_scale, device=device)

            for iteration in range(self.n_steps):
                if iteration or self.sage is None:
                    noise = torch.randn(B, S, self.horizon, action_dim, device=device, generator=self.rng)
                    candidates = mean.unsqueeze(1) + std.unsqueeze(1) * noise
                    if self.sage is not None:
                        candidates[:, 0] = mean
                if self.action_clip is not None:
                    candidates = candidates.clamp(-self.action_clip, self.action_clip)
                costs = rollout_costs(
                    self.model, init_emb, past, candidates, goal_emb, self.max_batch, amp=self.amp,
                    rollout_fn=self._rollout_for(device),
                )  # (B, S)

                elite_idx = costs.topk(self.topk, dim=1, largest=False).indices  # (B, topk)
                gather_idx = elite_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, self.horizon, action_dim)
                elites = torch.gather(candidates, dim=1, index=gather_idx)

                mean = elites.mean(dim=1)
                # The unbiased std of a single elite is NaN, which clamp_min would propagate.
                std = elites.std(dim=1, correction=min(1, self.topk - 1)).clamp_min(self.min_std)

            return mean

    def _rollout_for(self, device: torch.device):
        """The eager or compiled rollout callable for `device`."""
        if not self.compile_rollout or device.type != "cuda":
            return self.model.rollout
        if self._compiled_rollout is None:
            self._compiled_rollout = compile_rollout_fn(self.model.rollout)
        return self._compiled_rollout

    def _initial_mean(
        self, init_mean: torch.Tensor | None, batch: int, action_dim: int, device: torch.device
    ) -> torch.Tensor:
        """Return (B, horizon, A): the carried plan tail, zero-padded to the horizon."""
        if init_mean is None:
            return torch.zeros(batch, self.horizon, action_dim, device=device)
        if init_mean.ndim != 3 or init_mean.size(0) != batch or init_mean.size(2) != action_dim:
            raise ValueError(
                f"init_mean must have shape (B, h, A) = ({batch}, h, {action_dim}), got {tuple(init_mean.shape)}"
            )
        if init_mean.size(1) > self.horizon:
            raise ValueError(f"init_mean has {init_mean.size(1)} steps, but horizon={self.horizon}")
        mean = init_mean.detach().to(device=device, dtype=torch.float32)
        if mean.size(1) < self.horizon:
            mean = torch.cat(
                [mean, torch.zeros(batch, self.horizon - mean.size(1), action_dim, device=device)], dim=1
            )
        return mean
