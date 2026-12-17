"""SimpleExternalSpconvMatmul (cuBLASLt) in a Native SubMConv3d forward,
against the implicit GEMM kernels. The class is in JIT builds only."""

import numpy as np
import pytest
import torch

import spconv.pytorch as spconv
from spconv.core import ConvAlgo
from spconv.core_cc.csrc.sparse import convops
from spconv.pytorch import ops

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not hasattr(convops, "SimpleExternalSpconvMatmul"),
                       reason="SimpleExternalSpconvMatmul is not built"),
]


def _subm_forward(dtype, C, K, algo, matmul_cls=None):
    np.random.seed(50005)
    torch.manual_seed(50005)
    shape = [32, 32, 32]
    coords = np.unique(np.random.randint(0, 32, size=[6000, 3]), axis=0)
    indices = np.concatenate([np.zeros([coords.shape[0], 1]), coords], axis=1)
    indices = torch.from_numpy(indices).int().cuda()
    features = torch.randn(indices.shape[0], C).cuda().to(dtype)
    net = spconv.SubMConv3d(C, K, 3, bias=False, indice_key="subm0",
                            algo=algo).cuda().to(dtype)
    x = spconv.SparseConvTensor(features, indices, shape, 1)
    created = []
    torch_matmul_cls = ops.TorchSpconvMatmul
    if matmul_cls is not None:

        def make(alloc):
            mm = matmul_cls(alloc)
            created.append(mm)
            return mm

        ops.TorchSpconvMatmul = make
    try:
        with torch.no_grad():
            out = net(x).features.float().cpu().numpy()
    finally:
        ops.TorchSpconvMatmul = torch_matmul_cls
    return out, created


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("C, K", [(32, 64), (16, 48)])
def test_simple_external_matmul(dtype, C, K):
    if not ops.SPCONV_CPP_GEMM:
        pytest.skip("the C++ GEMM path is disabled")
    ref, _ = _subm_forward(dtype, C, K, ConvAlgo.MaskImplicitGemm)
    out, created = _subm_forward(dtype, C, K, ConvAlgo.Native,
                                 convops.SimpleExternalSpconvMatmul)
    assert created
    tol = 1e-4 if dtype == torch.float32 else 2e-2
    np.testing.assert_allclose(out, ref, atol=tol, rtol=tol)
