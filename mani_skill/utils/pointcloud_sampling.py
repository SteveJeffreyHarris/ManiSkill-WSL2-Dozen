from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _fps_kernel(
        points_ptr,
        valid_ptr,
        indices_ptr,
        mask_ptr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        batch = tl.program_id(0)
        offsets = tl.arange(0, BLOCK_N)
        in_range = offsets < N
        valid = tl.load(
            valid_ptr + batch * N + offsets,
            mask=in_range,
            other=False,
        )
        x = tl.load(
            points_ptr + batch * N * 3 + offsets * 3,
            mask=in_range,
            other=0.0,
        )
        y = tl.load(
            points_ptr + batch * N * 3 + offsets * 3 + 1,
            mask=in_range,
            other=0.0,
        )
        z = tl.load(
            points_ptr + batch * N * 3 + offsets * 3 + 2,
            mask=in_range,
            other=0.0,
        )

        valid_indices = tl.where(valid, offsets, N)
        current = tl.min(valid_indices, axis=0)
        current = tl.minimum(current, N - 1)
        min_distances = tl.full((BLOCK_N,), float("inf"), tl.float32)

        for index in range(K):
            has_unselected = tl.max(min_distances, axis=0) > -float("inf")
            current_valid = tl.load(valid_ptr + batch * N + current) & has_unselected
            tl.store(indices_ptr + batch * K + index, current)
            tl.store(mask_ptr + batch * K + index, current_valid)

            current_x = tl.load(points_ptr + batch * N * 3 + current * 3)
            current_y = tl.load(points_ptr + batch * N * 3 + current * 3 + 1)
            current_z = tl.load(points_ptr + batch * N * 3 + current * 3 + 2)
            distances = (
                (x - current_x) * (x - current_x)
                + (y - current_y) * (y - current_y)
                + (z - current_z) * (z - current_z)
            )
            distances = tl.where(valid, distances, -float("inf"))
            min_distances = tl.minimum(min_distances, distances)
            min_distances = tl.where(offsets == current, -float("inf"), min_distances)
            current = tl.argmax(min_distances, axis=0)


def _random_pre_sample(
    points: torch.Tensor,
    valid: torch.Tensor,
    max_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, num_points, _ = points.shape
    max_points = min(max_points, num_points)
    scores = torch.rand(
        (batch_size, num_points),
        device=points.device,
        dtype=points.dtype,
    )
    scores = scores.masked_fill(~valid, -torch.inf)
    indices = scores.topk(max_points, dim=1).indices
    sampled_points = torch.gather(
        points,
        1,
        indices.unsqueeze(-1).expand(-1, -1, 3),
    )
    sampled_valid = torch.gather(valid, 1, indices)
    return sampled_points, sampled_valid


def _fps_torch(
    points: torch.Tensor,
    valid: torch.Tensor,
    num_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, max_points, _ = points.shape
    num_points = min(num_points, max_points)
    indices = torch.zeros(
        (batch_size, num_points),
        device=points.device,
        dtype=torch.long,
    )
    selected_valid = torch.zeros(
        (batch_size, num_points),
        device=points.device,
        dtype=torch.bool,
    )

    for batch in range(batch_size):
        valid_indices = valid[batch].nonzero(as_tuple=False).flatten()
        if valid_indices.numel() == 0:
            continue
        current = valid_indices[0]
        distances = torch.full(
            (max_points,),
            torch.inf,
            device=points.device,
            dtype=points.dtype,
        )
        for index in range(num_points):
            indices[batch, index] = current
            selected_valid[batch, index] = valid[batch, current]
            diff = points[batch] - points[batch, current]
            distances = torch.minimum(distances, diff.square().sum(dim=1))
            distances = distances.masked_fill(~valid[batch], -torch.inf)
            distances[current] = -torch.inf
            if not torch.isfinite(distances).any():
                break
            current = distances.argmax()

    return indices, selected_valid


def farthest_point_sampling(
    points: torch.Tensor,
    valid: torch.Tensor,
    num_points: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"Expected points shape [B, N, 3], got {points.shape}")
    if valid.shape != points.shape[:2]:
        raise ValueError(f"Expected valid shape {points.shape[:2]}, got {valid.shape}")
    if num_points < 1:
        raise ValueError("num_points must be at least 1")

    batch_size, max_points, _ = points.shape
    output_points = torch.zeros(
        (batch_size, num_points, 3),
        device=points.device,
        dtype=points.dtype,
    )
    output_mask = torch.zeros(
        (batch_size, num_points),
        device=points.device,
        dtype=torch.bool,
    )
    sampled_count = min(num_points, max_points)

    if points.is_cuda and triton is not None:
        indices = torch.zeros(
            (batch_size, sampled_count),
            device=points.device,
            dtype=torch.long,
        )
        selected_valid = torch.zeros(
            (batch_size, sampled_count),
            device=points.device,
            dtype=torch.bool,
        )
        block_n = triton.next_power_of_2(max_points)
        _fps_kernel[(batch_size,)](
            points,
            valid,
            indices,
            selected_valid,
            N=max_points,
            K=sampled_count,
            BLOCK_N=block_n,
            num_warps=4 if block_n <= 2048 else 8,
        )
    else:
        indices, selected_valid = _fps_torch(points, valid, sampled_count)

    output_points[:, :sampled_count] = torch.gather(
        points,
        1,
        indices.unsqueeze(-1).expand(-1, -1, 3),
    )
    output_mask[:, :sampled_count] = selected_valid
    output_points = output_points.masked_fill(~output_mask.unsqueeze(-1), 0)
    return output_points, output_mask


def sample_fixed_points(
    points: torch.Tensor,
    valid: torch.Tensor,
    num_points: int,
    max_pre_sample: int = 8192,
) -> tuple[torch.Tensor, torch.Tensor]:
    sampled_points, sampled_valid = _random_pre_sample(points, valid, max_pre_sample)
    return farthest_point_sampling(sampled_points, sampled_valid, num_points)
