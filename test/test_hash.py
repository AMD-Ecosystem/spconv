"""the GPU hash table against a Python dict."""

import numpy as np
import pytest
import torch

from spconv.pytorch.hash import HashTable


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("k_dtype", [torch.int32, torch.int64])
def test_hash_table_gpu(k_dtype):
    dev = torch.device("cuda:0")
    rng = np.random.default_rng(50051)
    n = 50000
    keys_np = rng.choice(2**30 if k_dtype == torch.int32 else 2**40, size=n, replace=False)
    values_np = rng.integers(0, 2**40, size=n)
    ref = dict(zip(keys_np.tolist(), values_np.tolist()))
    table = HashTable(dev, k_dtype, torch.int64, max_size=2 * n)
    keys = torch.from_numpy(keys_np).to(dev, k_dtype)
    values = torch.from_numpy(values_np).to(dev, torch.int64)
    table.insert(keys, values)

    # half present keys, half missing ones
    missing = np.setdiff1d(rng.choice(2**30, size=n), keys_np)[:n // 2]
    query_np = np.concatenate([keys_np[::2], missing])
    vq, is_empty = table.query(torch.from_numpy(query_np).to(dev, k_dtype))
    vq, is_empty = vq.cpu().numpy(), is_empty.cpu().numpy().astype(bool)
    expected_empty = np.array([k not in ref for k in query_np.tolist()])
    np.testing.assert_array_equal(is_empty, expected_empty)
    np.testing.assert_array_equal(vq[~is_empty], [ref[k] for k in query_np[~is_empty].tolist()])

    ks, vs, cnt = table.items()
    cnt = cnt.item()
    assert cnt == n
    assert dict(zip(ks[:cnt].cpu().tolist(), vs[:cnt].cpu().tolist())) == ref

    # values become 0..n-1 in table order
    table.assign_arange_()
    ks, vs, cnt = table.items()
    assert sorted(vs[:cnt.item()].cpu().tolist()) == list(range(n))

    # inserting only existing keys leaves the table as it is
    is_empty = table.insert_exist_keys(keys, values)
    assert not is_empty.cpu().numpy().astype(bool).any()
    ks, vs, cnt = table.items()
    assert cnt.item() == n
