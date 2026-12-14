from __future__ import annotations

import torch


class ValueStagnationTracker:
    def __init__(
        self,
        num_envs: int,
        window_size: int = 5,
        epsilon: float = 1e-3,
        penalty_weight: float = 0.2,
        device: torch.device | str = "cpu",
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be at least 1")
        self.num_envs = num_envs
        self.window_size = window_size
        self.epsilon = epsilon
        self.penalty_weight = penalty_weight
        self.device = torch.device(device)

        self.values = torch.zeros(
            num_envs, window_size + 1, device=self.device, dtype=torch.float32
        )
        self.phases = torch.full(
            (num_envs, window_size + 1),
            -1,
            device=self.device,
            dtype=torch.long,
        )
        self.count = torch.zeros(num_envs, device=self.device, dtype=torch.long)

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        if env_idx is None:
            self.values.zero_()
            self.phases.fill_(-1)
            self.count.zero_()
            return

        env_idx = env_idx.to(device=self.device)
        if env_idx.dtype == torch.bool:
            env_idx = env_idx.nonzero(as_tuple=False).flatten()
        else:
            env_idx = env_idx.to(dtype=torch.long)
        self.values[env_idx] = 0
        self.phases[env_idx] = -1
        self.count[env_idx] = 0

    def update(
        self,
        values: torch.Tensor,
        phases: torch.Tensor,
    ):
        values = torch.as_tensor(
            values, device=self.device, dtype=torch.float32
        ).reshape(-1)
        phases = torch.as_tensor(
            phases, device=self.device, dtype=torch.long
        ).reshape(-1)
        if values.shape[0] != self.num_envs or phases.shape[0] != self.num_envs:
            raise ValueError("values and phases must have shape [num_envs]")

        self.values[:, :-1] = self.values[:, 1:].clone()
        self.phases[:, :-1] = self.phases[:, 1:].clone()
        self.values[:, -1] = values
        self.phases[:, -1] = phases
        self.count = torch.clamp(self.count + 1, max=self.window_size + 1)

        same_phase = (self.phases == phases.unsqueeze(1)).all(dim=1)
        ready = (self.count >= self.window_size + 1) & same_phase
        improvement = self.values[:, -1] - self.values[:, 0]
        step_improvements = self.values[:, 1:] - self.values[:, :-1]
        stagnation = torch.relu(self.epsilon - step_improvements).sum(dim=1)
        penalty = -self.penalty_weight * stagnation
        penalty = torch.where(ready, penalty, torch.zeros_like(penalty))
        return penalty, improvement, ready
