from __future__ import annotations

import torch

from mani_skill.utils.pointcloud_sampling import (
    farthest_point_sampling,
    sample_fixed_points,
)


def main() -> None:
    torch.manual_seed(0)
    points = torch.randn(2, 256, 3, dtype=torch.float32)
    valid = torch.ones(2, 256, dtype=torch.bool)
    valid[0, 180:] = False

    cpu_points, cpu_mask = farthest_point_sampling(points, valid, 64)
    assert cpu_points.shape == (2, 64, 3)
    assert cpu_mask.shape == (2, 64)
    assert cpu_mask[0].sum().item() == 64
    assert torch.all(cpu_points[0, 0] == points[0, 0])
    assert torch.unique(cpu_points[0], dim=0).shape[0] > 1

    if torch.cuda.is_available():
        cuda_points, cuda_mask = farthest_point_sampling(
            points.cuda(),
            valid.cuda(),
            64,
        )
        assert torch.allclose(cpu_points, cuda_points.cpu(), atol=1e-6)
        assert torch.equal(cpu_mask, cuda_mask.cpu())

    sampled, mask = sample_fixed_points(points, valid, 32, max_pre_sample=128)
    assert sampled.shape == (2, 32, 3)
    assert mask.shape == (2, 32)
    assert mask.sum().item() == 64

    empty_points, empty_mask = farthest_point_sampling(
        points,
        torch.zeros_like(valid),
        8,
    )
    assert torch.count_nonzero(empty_points).item() == 0
    assert empty_mask.sum().item() == 0

    print("point cloud sampling tests passed")


if __name__ == "__main__":
    main()
