from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


def _ensure_batched(points: torch.Tensor) -> torch.Tensor:
    if points.ndim == 2:
        return points.unsqueeze(0)
    if points.ndim != 3:
        raise ValueError(f"Expected points with shape [N, 3] or [B, N, 3], got {points.shape}")
    return points


def _ensure_mask(mask: torch.Tensor | None, points: torch.Tensor) -> torch.Tensor:
    batch_size, num_points, _ = points.shape
    if mask is None:
        return torch.ones(
            (batch_size, num_points), dtype=torch.bool, device=points.device
        )
    mask = mask.to(device=points.device, dtype=torch.bool)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.shape != (batch_size, num_points):
        raise ValueError(
            f"Mask shape {mask.shape} does not match points shape {points.shape}"
        )
    return mask


def soft_cross_distance_field(
    query: torch.Tensor,
    source: torch.Tensor,
    query_mask: torch.Tensor | None = None,
    source_mask: torch.Tensor | None = None,
    temperature: float = 0.02,
    eps: float = 1e-8,
):
    query = _ensure_batched(query)
    source = _ensure_batched(source)
    query_mask = _ensure_mask(query_mask, query)
    source_mask = _ensure_mask(source_mask, source)

    squared_distance = torch.cdist(query, source).square()
    valid_pair = query_mask.unsqueeze(-1) & source_mask.unsqueeze(1)
    logits = (-squared_distance / (temperature**2)).masked_fill(
        ~valid_pair, -torch.inf
    )

    source_count = source_mask.sum(dim=1).clamp_min(1).to(query.dtype)
    log_normalizer = torch.logsumexp(logits, dim=-1) - source_count.log().unsqueeze(1)
    field = -temperature * log_normalizer
    field_mask = query_mask & source_mask.any(dim=1).unsqueeze(1)
    field = field.masked_fill(~field_mask, 0)
    return field, field_mask


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    count = mask.sum(dim=1).clamp_min(1).to(values.dtype)
    return (values * mask.to(values.dtype)).sum(dim=1) / count


def _rbf_mmd(
    x: torch.Tensor,
    y: torch.Tensor,
    x_mask: torch.Tensor,
    y_mask: torch.Tensor,
    bandwidth_scales: tuple[float, ...] = (0.5, 1.0, 2.0),
    eps: float = 1e-8,
):
    combined = torch.cat([x, y], dim=1)
    combined_mask = torch.cat([x_mask, y_mask], dim=1)
    mean = _masked_mean(combined, combined_mask)
    centered = (combined - mean.unsqueeze(1)).masked_fill(~combined_mask, 0)
    variance = _masked_mean(centered.square(), combined_mask)
    base_bandwidth = variance.sqrt().clamp_min(eps)

    xx = torch.cdist(x.unsqueeze(-1), x.unsqueeze(-1)).square()
    yy = torch.cdist(y.unsqueeze(-1), y.unsqueeze(-1)).square()
    xy = torch.cdist(x.unsqueeze(-1), y.unsqueeze(-1)).square()

    xx_pair_mask = x_mask.unsqueeze(-1) & x_mask.unsqueeze(1)
    yy_pair_mask = y_mask.unsqueeze(-1) & y_mask.unsqueeze(1)
    xy_pair_mask = x_mask.unsqueeze(-1) & y_mask.unsqueeze(1)

    xx_count = xx_pair_mask.sum(dim=(1, 2)).clamp_min(1).to(x.dtype)
    yy_count = yy_pair_mask.sum(dim=(1, 2)).clamp_min(1).to(x.dtype)
    xy_count = xy_pair_mask.sum(dim=(1, 2)).clamp_min(1).to(x.dtype)

    mmd = torch.zeros_like(mean)
    for scale in bandwidth_scales:
        bandwidth = base_bandwidth * scale
        denominator = 2 * bandwidth.square().clamp_min(eps)

        k_xx = torch.exp(-xx / denominator[:, None, None])
        k_yy = torch.exp(-yy / denominator[:, None, None])
        k_xy = torch.exp(-xy / denominator[:, None, None])

        term_xx = (
            (k_xx * xx_pair_mask.to(x.dtype)).sum(dim=(1, 2)) / xx_count
        )
        term_yy = (
            (k_yy * yy_pair_mask.to(y.dtype)).sum(dim=(1, 2)) / yy_count
        )
        term_xy = (
            (k_xy * xy_pair_mask.to(x.dtype)).sum(dim=(1, 2)) / xy_count
        )
        mmd = mmd + term_xx + term_yy - 2 * term_xy

    mmd = mmd / len(bandwidth_scales)
    valid = x_mask.any(dim=1) & y_mask.any(dim=1)
    mmd = mmd.clamp_min(0).masked_fill(~valid, 0)
    return mmd


class PointCloudRelationReward(nn.Module):
    def __init__(
        self,
        temperature: float = 0.02,
        sigma: float = 1.5,
        w_go: float = 1.0,
        w_oe: float = 1.0,
        w_ge: float = 1.0,
        bandwidth_scales: tuple[float, ...] = (0.5, 1.0, 2.0),
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.temperature = temperature
        self.sigma = sigma
        self.w_go = w_go
        self.w_oe = w_oe
        self.w_ge = w_ge
        self.bandwidth_scales = bandwidth_scales
        self.eps = eps

    def _relation_components(self, observation: Mapping[str, torch.Tensor]):
        gripper = observation["P_gripper"]
        obj = observation["P_obj"]
        env = observation["P_env"]
        gripper_mask = observation.get("M_gripper")
        obj_mask = observation.get("M_obj")
        env_mask = observation.get("M_env")

        components = {}
        for name, query, source, query_mask, source_mask in (
            ("g2o", gripper, obj, gripper_mask, obj_mask),
            ("o2g", obj, gripper, obj_mask, gripper_mask),
            ("o2e", obj, env, obj_mask, env_mask),
            ("e2o", env, obj, env_mask, obj_mask),
            ("g2e", gripper, env, gripper_mask, env_mask),
            ("e2g", env, gripper, env_mask, gripper_mask),
        ):
            components[name] = soft_cross_distance_field(
                query,
                source,
                query_mask,
                source_mask,
                temperature=self.temperature,
                eps=self.eps,
            )
        return components

    def _mmd(
        self,
        current_components,
        goal_components,
        name: str,
    ):
        current_field, current_mask = current_components[name]
        goal_field, goal_mask = goal_components[name]
        if goal_field.shape[0] == 1 and current_field.shape[0] > 1:
            goal_field = goal_field.expand(current_field.shape[0], -1)
            goal_mask = goal_mask.expand(current_mask.shape[0], -1)
        return _rbf_mmd(
            current_field,
            goal_field,
            current_mask,
            goal_mask,
            bandwidth_scales=self.bandwidth_scales,
            eps=self.eps,
        )

    def encode(self, observation: Mapping[str, torch.Tensor]):
        return self._relation_components(observation)

    def forward(
        self,
        current: Mapping[str, torch.Tensor],
        goal: Mapping[str, torch.Tensor],
        goal_components=None,
    ):
        current_components = self._relation_components(current)
        goal_components = (
            self.encode(goal) if goal_components is None else goal_components
        )

        g2o_mmd = self._mmd(current_components, goal_components, "g2o")
        o2g_mmd = self._mmd(current_components, goal_components, "o2g")
        o2e_mmd = self._mmd(current_components, goal_components, "o2e")
        e2o_mmd = self._mmd(current_components, goal_components, "e2o")
        g2e_mmd = self._mmd(current_components, goal_components, "g2e")
        e2g_mmd = self._mmd(current_components, goal_components, "e2g")

        go_distance = g2o_mmd + o2g_mmd
        oe_distance = o2e_mmd + e2o_mmd
        ge_distance = g2e_mmd + e2g_mmd
        relation_distance = (
            self.w_go * go_distance
            + self.w_oe * oe_distance
            + self.w_ge * ge_distance
        )
        reward = torch.exp(-relation_distance / (2 * self.sigma**2))

        return {
            "reward": reward,
            "relation_distance": relation_distance,
            "go_distance": go_distance,
            "oe_distance": oe_distance,
            "ge_distance": ge_distance,
            "g2o_mmd": g2o_mmd,
            "o2g_mmd": o2g_mmd,
            "o2e_mmd": o2e_mmd,
            "e2o_mmd": e2o_mmd,
            "g2e_mmd": g2e_mmd,
            "e2g_mmd": e2g_mmd,
        }
