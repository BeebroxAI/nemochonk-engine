#!/usr/bin/env python3
"""Focused tests for the independent block oracle's numerical primitives."""

import importlib.util
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("reference_block", Path(__file__).parent.parent / "scripts/reference_block.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_hadamard():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((3, 128), dtype=np.float32)
    transformed = module.hadamard(x)
    np.testing.assert_allclose(module.hadamard(transformed) / 128, x, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(np.sum(transformed ** 2, axis=1), 128 * np.sum(x ** 2, axis=1), rtol=2e-6)


def test_tile_windows():
    rows, cols, offsets, hi, lo = module.tile_format(6)
    assert rows.shape == cols.shape == (256,)
    assert len(np.unique(rows * 16 + cols)) == 256
    # K2=6: p0 ends at bit three, so its 16-bit window wraps across the tile.
    assert (offsets[0], hi[0], lo[0]) == (19, 23, 0)
    assert (offsets[1], hi[1], lo[1]) == (22, 23, 0)
    rows, cols, offsets, hi, lo = module.tile_format(10)
    assert len(np.unique(rows * 16 + cols)) == 256
    assert (offsets[0], hi[0], lo[0]) == (21, 39, 0)


def test_fp8_edges():
    values = np.array([0.0, -0.0, 2.0 ** -10, 2.0 ** -9, 1.0, 448.0, 500.0], dtype=np.float32)
    result = module.fp8_round(values)
    np.testing.assert_array_equal(result[:2], [0.0, -0.0])
    assert abs(result[2]) == 0.0  # half of the smallest subnormal ties to even zero
    assert abs(result[3]) == 2.0 ** -9
    assert result[4] == 1.0 and result[5] == 448.0 and result[6] == 448.0


def test_codebook_zero():
    expected = np.float16(float(module.f16_scalar(0x6400)) * float(module.f16_scalar(0x1EEE)) + float(module.f16_scalar(0xC931)))
    assert module.codebook()[0] == expected


if __name__ == "__main__":
    for test in (test_hadamard, test_tile_windows, test_fp8_edges, test_codebook_zero):
        test()
        print(test.__name__, "PASS")
