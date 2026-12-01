import math

import numpy as np
import torch

from ecg_representation.dataset import box_of, generate_dataset, generate_one_at_a_time, load_dataset, save_dataset, select
from ecg_representation.generator import generate_beat, phase_grid

N = 64
RR_RANGE = (0.6, 1.3)


def _small_dataset(box, n_beats=20, seed=0, chunk_size=8):
    return generate_dataset(box, n_beats, RR_RANGE, z0=0.0, n_samples=N, seed=seed, chunk_size=chunk_size)


def test_dataset_contents(default_box):
    data = _small_dataset(default_box)
    assert data["beats"].shape == (20, N) and data["beats"].dtype == np.float32
    assert data["params"].shape == (20, 15) and data["rr"].shape == (20,)
    assert np.all((data["rr"] >= 0.6) & (data["rr"] <= 1.3))
    assert sorted(np.bincount(data["split"]).tolist()) == [3, 3, 14]
    assert float(data["z0"]) == 0.0 and int(data["seed"]) == 0
    assert torch.equal(box_of(data).low, default_box.low)


def test_each_beat_is_the_decoding_of_its_own_parameters_and_rr(default_box):
    data = _small_dataset(default_box, n_beats=6, chunk_size=4)
    phase = phase_grid(N, dtype=torch.float64)
    for k in range(6):
        alone = generate_beat(torch.from_numpy(data["params"][k]), phase, 2 * math.pi / float(data["rr"][k]), 0.0)
        assert np.allclose(data["beats"][k], alone.numpy(), atol=1e-6)


def test_split_is_seventy_fifteen_fifteen(default_box):
    data = _small_dataset(default_box, n_beats=200)
    assert np.bincount(data["split"]).tolist() == [140, 30, 30]
    assert [len(select(data, split)[0]) for split in ("train", "val", "test")] == [140, 30, 30]


def test_generation_is_reproducible_and_saved(tmp_path, default_box):
    a = _small_dataset(default_box, n_beats=6, seed=3)
    b = _small_dataset(default_box, n_beats=6, seed=3)
    for key in ("params", "rr", "split", "beats"):
        assert np.array_equal(a[key], b[key])
    save_dataset(tmp_path / "data.npz", a)
    loaded = load_dataset(tmp_path / "data.npz")
    x, params, rr = select(loaded, "train")
    mask = a["split"] == 0
    assert np.array_equal(x.numpy(), a["beats"][mask]) and np.array_equal(rr.numpy(), a["rr"][mask])
    assert params.shape == (int(mask.sum()), 15)


def test_one_at_a_time(default_box):
    data = generate_one_at_a_time(default_box, 5, RR_RANGE, z0=0.0, n_samples=N, seed=0)
    params, varied = data["params"], data["varied"]
    assert data["beats"].shape == (75, N) and np.array_equal(varied, np.repeat(np.arange(15), 5))
    reference, low, high = default_box.reference.numpy(), default_box.low.numpy(), default_box.high.numpy()
    for k in range(75):
        others = np.arange(15) != varied[k]
        assert np.array_equal(params[k, others], reference[others])
        assert low[varied[k]] <= params[k, varied[k]] <= high[varied[k]]
    assert np.all((data["rr"] >= 0.6) & (data["rr"] <= 1.3))
