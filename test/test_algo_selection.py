"""Kernel selection on AMD GPUs: f16 must use the GPU's matrix instruction
kernels, and int8 inference must find kernels.
"""

import pytest
import torch
from cumm import tensorview as tv
from cumm.conv.bases import NHWC, ConvOpType
from cumm.gemm.algospec.core import GemmAlgo, ShuffleStrideType

from spconv.constants import CUMM_HIP_BUILD

pytestmark = pytest.mark.skipif(
    not CUMM_HIP_BUILD or not torch.cuda.is_available(),
    reason="selection by gfx target applies to ROCm builds on an AMD GPU")


def _matrix_family():
    from cumm.gemm.algospec.core import get_available_algo_str_from_gfx
    algos = get_available_algo_str_from_gfx(tv.get_device_arch())
    for name in (GemmAlgo.AmdMfma.value, GemmAlgo.AmdWmma.value):
        if name in algos:
            return name
    pytest.skip(f"{tv.get_device_arch()} has no matrix instruction kernels")


def _conv_algos(dtype, c, k, op_type=ConvOpType.kForward, bias=None,
                scale=None, out_dtype=None, mask_width=-1):
    from spconv.algo import CONV_CPP
    n = 1000
    inp = tv.zeros([n, c], dtype, 0)
    weight = tv.zeros([k, 3, 3, 3, c], dtype, 0)
    out = tv.zeros([n, k], dtype if out_dtype is None else out_dtype, 0)
    if op_type == ConvOpType.kBackwardInput:
        inp, out = out, inp
    return CONV_CPP.get_all_available(
        inp, weight, out, NHWC.layout_type.value, NHWC.layout_type.value,
        NHWC.layout_type.value, NHWC.interleave, NHWC.interleave,
        NHWC.interleave, torch.cuda.get_device_capability(), op_type.value,
        mask_width, True, False, use_tf32=False,
        bias=bias if bias is not None else tv.Tensor(),
        scale=scale if scale is not None else tv.Tensor())


@pytest.mark.parametrize("op_type",
                         [ConvOpType.kForward, ConvOpType.kBackwardInput])
def test_f16_conv_uses_matrix_kernels(op_type):
    family = _matrix_family()
    desps = _conv_algos(tv.float16, 64, 64, op_type)
    assert desps
    assert {d.algo for d in desps} == {family}


def test_f16_conv_unaligned_channels_use_matrix_kernels():
    family = _matrix_family()
    # kernels with access_per_vector=0 load one element at a time
    desps = _conv_algos(tv.float16, 47, 47)
    assert desps
    assert {d.algo for d in desps} == {family}
    assert all(d.access_per_vector == 0 for d in desps)
    # tile K 64 kernels load full vectors only
    assert {d.tile_shape[2] for d in desps} == {32}


# backward weight kernels run with the mask width of the forward kernel,
# which is its tile M: 32, 64 or 128 for the matrix instruction kernels
@pytest.mark.parametrize("mask_width", [32, 64, 128])
@pytest.mark.parametrize("c, k", [(64, 64), (47, 47)])
def test_f16_conv_backward_weight_uses_matrix_kernels(c, k, mask_width):
    family = _matrix_family()
    desps = _conv_algos(tv.float16, c, k, ConvOpType.kBackwardWeight,
                        mask_width=mask_width)
    assert desps
    assert {d.algo for d in desps} == {family}


def test_f16_gemm_uses_matrix_kernels():
    from spconv.algo import GEMM_CPP
    family = _matrix_family()
    a = tv.zeros([1000, 64], tv.float16, 0)
    b = tv.zeros([64, 64], tv.float16, 0)
    c = tv.zeros([1000, 64], tv.float16, 0)
    desps = GEMM_CPP.get_all_available(a, b, c, False, True, False,
                                       torch.cuda.get_device_capability(),
                                       ShuffleStrideType.ShuffleAC.value,
                                       False)
    assert desps
    assert desps[0].algo == family


def _matrix_tile_ks(family):
    # WMMA tables add tile K 64 kernels (gfx1250 steps K by 32 in them);
    # MFMA tables have tile K 32 only
    return {32, 64} if family == GemmAlgo.AmdWmma.value else {32}


@pytest.mark.parametrize("op_type",
                         [ConvOpType.kForward, ConvOpType.kBackwardInput])
@pytest.mark.parametrize("c", [64, 128])
def test_f16_conv_matrix_tile_k(op_type, c):
    family = _matrix_family()
    desps = _conv_algos(tv.float16, c, c, op_type)
    assert {d.tile_shape[2] for d in desps} == _matrix_tile_ks(family)


def test_f16_conv_backward_weight_follows_forward_tiles():
    family = _matrix_family()
    fwd_desps = _conv_algos(tv.float16, 64, 64)
    mask_widths = {d.tile_shape[0] for d in fwd_desps}
    assert mask_widths == {32, 64, 128}
    for mask_width in mask_widths:
        desps = _conv_algos(tv.float16, 64, 64, ConvOpType.kBackwardWeight,
                            mask_width=mask_width)
        assert desps
        assert {d.algo for d in desps} == {family}
        assert all(mask_width % d.tile_shape[2] == 0 for d in desps)


@pytest.mark.parametrize("trans_a, trans_b, shuffle_type", [
    (False, True, ShuffleStrideType.ShuffleAC),
    (False, False, ShuffleStrideType.ShuffleAC),
    (True, False, ShuffleStrideType.ShuffleAB),
])
def test_f16_gemm_matrix_tile_k(trans_a, trans_b, shuffle_type):
    from spconv.algo import GEMM_CPP
    family = _matrix_family()
    a = tv.zeros([1000, 64], tv.float16, 0)
    b = tv.zeros([1000 if trans_a else 64, 64], tv.float16, 0)
    c = tv.zeros([64 if trans_a else 1000, 64], tv.float16, 0)
    desps = GEMM_CPP.get_all_available(a, b, c, trans_a, trans_b, False,
                                       torch.cuda.get_device_capability(),
                                       shuffle_type.value, False)
    matrix_desps = [d for d in desps if d.algo == family]
    assert {d.tile_shape[2] for d in matrix_desps} == _matrix_tile_ks(family)


def test_int8_inference_has_kernels():
    bias = tv.zeros([64], tv.float32, 0)
    scale = tv.zeros([64], tv.float32, 0)
    desps = _conv_algos(tv.int8, 64, 64, bias=bias, scale=scale)
    assert desps
    assert all(d.is_int8_inference for d in desps)
    assert {d.algo for d in desps} == {GemmAlgo.SimtDP4A.value}


def test_available_algo_str_follows_gfx():
    from cumm.gemm.algospec.core import get_available_algo_str_from_gfx
    from spconv.algo import CONV_CPP, GEMM_CPP
    expected = get_available_algo_str_from_gfx(
        tv.get_device_arch().split(":")[0])
    arch = torch.cuda.get_device_capability()
    assert GEMM_CPP.get_available_algo_str_from_arch(arch) == expected
    assert CONV_CPP.get_available_algo_str_from_arch(arch) == expected
