"""point-to-voxel on the GPU against the CPU implementation."""

import numpy as np
import pytest
import torch

from spconv.pytorch.utils import PointToVoxel


def _voxel_dict(voxels, indices, num_points):
    res = {}
    for v, i, n in zip(voxels, indices, num_points):
        # points inside a voxel may come in any order on the GPU
        pts = v[:n]
        res[tuple(i.tolist())] = pts[np.lexsort(pts.T[::-1])]
    return res


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("empty_mean", [False, True])
def test_point2voxel_gpu_vs_cpu(empty_mean):
    np.random.seed(50051)
    # room for every voxel and every point, so the result doesn't depend on
    # the order the GPU processes points in
    pc = np.random.uniform(-2, 8, size=[20000, 4]).astype(np.float32)
    results = []
    for device in [torch.device("cpu:0"), torch.device("cuda:0")]:
        gen = PointToVoxel(vsize_xyz=[0.25, 0.25, 0.25],
                           coors_range_xyz=[0, 0, 0, 10, 10, 10],
                           num_point_features=4,
                           max_num_voxels=100000,
                           max_num_points_per_voxel=64,
                           device=device)
        voxels, indices, num_points, pc_voxel_id = gen.generate_voxel_with_id(
            torch.from_numpy(pc).to(device), empty_mean=empty_mean)
        results.append((voxels.cpu().numpy(), indices.cpu().numpy(),
                        num_points.cpu().numpy(), pc_voxel_id.cpu().numpy()))
    (v_c, i_c, n_c, id_c), (v_g, i_g, n_g, id_g) = results
    assert v_c.shape[0] == v_g.shape[0] > 0
    d_c = _voxel_dict(v_c, i_c, n_c)
    d_g = _voxel_dict(v_g, i_g, n_g)
    assert d_c.keys() == d_g.keys()
    for k in d_c:
        np.testing.assert_allclose(d_c[k], d_g[k])
    if empty_mean:
        # padding rows hold the voxel mean on both devices
        for v, n in zip(v_g, n_g):
            np.testing.assert_allclose(v[n:], np.broadcast_to(v[:n].mean(0), v[n:].shape), rtol=1e-5, atol=1e-5)
    # every point maps to the voxel with its coordinate, or -1 outside
    for ids, inds in ((id_c, i_c), (id_g, i_g)):
        inside = ids >= 0
        coord = np.floor(pc[:, :3] / 0.25).astype(np.int32)[:, ::-1]
        np.testing.assert_array_equal(inds[ids[inside]], coord[inside])
