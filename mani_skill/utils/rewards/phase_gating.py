from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch


class ThresholdPhaseGate:
    def __init__(
        self,
        phase_configs: Sequence[Mapping],
        num_envs: int,
        device: torch.device | str,
        threshold: float = 0.8,
        consecutive_steps: int = 3,
    ) -> None:
        if not phase_configs:
            raise ValueError("phase_configs must contain at least one phase")
        if consecutive_steps < 1:
            raise ValueError("consecutive_steps must be at least 1")

        self.phase_configs = list(phase_configs)
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.consecutive_steps = consecutive_steps
        self.num_phases = len(self.phase_configs)
        self.phase_names = [str(cfg["name"]) for cfg in self.phase_configs]
        self.goal_frames = [cfg.get("goal_frame") for cfg in self.phase_configs]
        self.relation_weights = torch.tensor(
            [float(cfg.get("relation_weight", 1.0)) for cfg in self.phase_configs],
            device=self.device,
            dtype=torch.float32,
        )
        self.thresholds = torch.tensor(
            [float(cfg.get("threshold", threshold)) for cfg in self.phase_configs],
            device=self.device,
            dtype=torch.float32,
        )

        self.phase_index = torch.zeros(
            num_envs, device=self.device, dtype=torch.long
        )
        self.consecutive_count = torch.zeros(
            num_envs, device=self.device, dtype=torch.long
        )
        self.done = torch.zeros(num_envs, device=self.device, dtype=torch.bool)

    def reset(self, env_idx: torch.Tensor | None = None) -> None:
        if env_idx is None:
            self.phase_index.zero_()
            self.consecutive_count.zero_()
            self.done.zero_()
            return

        env_idx = env_idx.to(device=self.device, dtype=torch.long)
        self.phase_index[env_idx] = 0
        self.consecutive_count[env_idx] = 0
        self.done[env_idx] = False

    def update(
        self,
        relation_reward: torch.Tensor,
        success: torch.Tensor | None = None,
    ) -> None:
        relation_reward = torch.as_tensor(
            relation_reward, device=self.device, dtype=torch.float32
        ).reshape(-1)
        if relation_reward.shape[0] != self.num_envs:
            raise ValueError(
                f"Expected relation_reward shape [{self.num_envs}], got {relation_reward.shape}"
            )

        active = ~self.done
        threshold = self.thresholds[self.phase_index]
        threshold_hit = active & (relation_reward >= threshold)
        self.consecutive_count = torch.where(
            threshold_hit, self.consecutive_count + 1, torch.zeros_like(self.consecutive_count)
        )

        can_switch = self.phase_index < (self.num_phases - 1)
        switch = can_switch & (self.consecutive_count >= self.consecutive_steps)
        self.phase_index = self.phase_index + switch.to(torch.long)
        self.consecutive_count = torch.where(
            switch, torch.zeros_like(self.consecutive_count), self.consecutive_count
        )

        final_phase = self.phase_index == (self.num_phases - 1)
        final_threshold = final_phase & (
            self.consecutive_count >= self.consecutive_steps
        )
        if success is not None:
            success = torch.as_tensor(
                success, device=self.device, dtype=torch.bool
            ).reshape(-1)
            if success.shape[0] != self.num_envs:
                raise ValueError(
                    f"Expected success shape [{self.num_envs}], got {success.shape}"
                )
            self.done = self.done | final_threshold | success
        else:
            self.done = self.done | final_threshold

    def get_goal_frames(self) -> torch.Tensor:
        frames = torch.tensor(
            [-1 if frame is None else int(frame) for frame in self.goal_frames],
            device=self.device,
            dtype=torch.long,
        )
        return frames[self.phase_index]

    def get_relation_weights(self) -> torch.Tensor:
        return self.relation_weights[self.phase_index]

    def get_phase_names(self) -> list[str]:
        return [self.phase_names[int(index)] for index in self.phase_index.cpu()]
