"""Tests for the domain randomization engine."""

import numpy as np
import pytest

from src.randomization.dr_engine import (
    generate_random_samples,
    get_bucketed_val,
)


class TestGenerateRandomSamples:
    """Tests for generate_random_samples."""

    def test_uniform_additive(self):
        params = {
            "range": [-1.0, 1.0],
            "distribution": "uniform",
            "operation": "additive",
        }
        samples = generate_random_samples(params, (1000,), 0)
        assert samples.shape == (1000,)
        assert np.all(samples >= -1.0)
        assert np.all(samples <= 1.0)

    def test_uniform_scaling(self):
        params = {
            "range": [0.5, 1.5],
            "distribution": "uniform",
            "operation": "scaling",
        }
        samples = generate_random_samples(params, (1000,), 0)
        assert samples.shape == (1000,)
        assert np.all(samples >= 0.5)
        assert np.all(samples <= 1.5)

    def test_gaussian(self):
        params = {
            "range": [0.0, 0.1],
            "distribution": "gaussian",
            "operation": "additive",
        }
        samples = generate_random_samples(params, (10000,), 0)
        assert abs(np.mean(samples)) < 0.05
        assert np.std(samples) < 0.2

    def test_loguniform(self):
        params = {
            "range": [0.01, 10.0],
            "distribution": "loguniform",
            "operation": "scaling",
        }
        samples = generate_random_samples(params, (1000,), 0)
        assert np.all(samples >= 0.01)
        assert np.all(samples <= 10.0)

    def test_linear_schedule(self):
        params = {
            "range": [-1.0, 1.0],
            "distribution": "uniform",
            "operation": "additive",
            "schedule": "linear",
            "schedule_steps": 1000,
        }
        # At step 0, schedule_scaling = 0 -> no randomization
        samples_start = generate_random_samples(params, (100,), 0)
        assert np.allclose(samples_start, 0.0, atol=1e-10)

        # At step 1000, full randomization
        samples_end = generate_random_samples(params, (100,), 1000)
        assert not np.allclose(samples_end, 0.0)

    def test_constant_schedule(self):
        params = {
            "range": [-1.0, 1.0],
            "distribution": "uniform",
            "operation": "additive",
            "schedule": "constant",
            "schedule_steps": 500,
        }
        # Before schedule_steps, no randomization
        samples_before = generate_random_samples(params, (100,), 400)
        assert np.allclose(samples_before, 0.0, atol=1e-10)

        # After schedule_steps, full randomization
        samples_after = generate_random_samples(params, (100,), 600)
        assert not np.allclose(samples_after, 0.0)

    def test_extern_sample(self):
        params = {
            "range": [0.0, 1.0],
            "distribution": "uniform",
            "operation": "additive",
        }
        extern = np.array([0.5, 0.5, 0.5])
        result = generate_random_samples(params, (3,), 0, extern_sample=extern)
        np.testing.assert_array_almost_equal(result, [0.5, 0.5, 0.5])

    def test_unknown_distribution_raises(self):
        params = {
            "range": [0.0, 1.0],
            "distribution": "unknown",
            "operation": "additive",
        }
        with pytest.raises(ValueError, match="Unknown distribution"):
            generate_random_samples(params, (10,), 0)


class TestGetBucketedVal:
    """Tests for get_bucketed_val."""

    def test_uniform_bucketing(self):
        params = {
            "range": [0.0, 1.0],
            "distribution": "uniform",
            "num_buckets": 10,
        }
        val = get_bucketed_val(0.55, params)
        assert val == 0.5

    def test_gaussian_bucketing(self):
        params = {
            "range": [0.0, 0.25],  # mean=0, var=0.25 -> stddev=0.5
            "distribution": "gaussian",
            "num_buckets": 10,
        }
        val = get_bucketed_val(0.0, params)
        assert isinstance(val, float)

    def test_boundary_bucketing(self):
        params = {
            "range": [0.0, 1.0],
            "distribution": "uniform",
            "num_buckets": 5,
        }
        # Value at the lower edge
        val = get_bucketed_val(0.0, params)
        assert val == 0.0

        # Value near the upper edge
        val = get_bucketed_val(0.99, params)
        assert val == 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
