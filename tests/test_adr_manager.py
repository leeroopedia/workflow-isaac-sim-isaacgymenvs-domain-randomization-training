"""Tests for the ADR manager."""

import numpy as np
import pytest
import torch

from src.randomization.adr_manager import ADRManager, RolloutWorkerModes


@pytest.fixture
def adr_cfg():
    """Sample ADR configuration."""
    return {
        "use_adr": True,
        "update_adr_ranges": True,
        "worker_adr_boundary_fraction": 0.4,
        "adr_queue_threshold_length": 10,
        "adr_objective_threshold_low": 5.0,
        "adr_objective_threshold_high": 20.0,
        "adr_rollout_perf_alpha": 0.99,
        "adr_extended_boundary_sample": False,
        "clear_other_queues": False,
        "params": {
            "test_param": {
                "range_path": "sim_params.gravity.range",
                "init_range": [0.0, 0.1],
                "limits": [0.0, 1.0],
                "delta": 0.05,
                "delta_style": "additive",
            },
        },
    }


@pytest.fixture
def dr_params():
    """Sample DR parameter dictionary."""
    return {
        "sim_params": {
            "gravity": {
                "range": [0.0, 0.1],
                "operation": "additive",
                "distribution": "gaussian",
            }
        }
    }


class TestADRManager:
    """Tests for the ADR manager."""

    def test_initialization(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        assert manager.num_params == 1
        assert manager.num_envs == 100
        assert len(manager.objective_queues) == 2  # 2 * num_params

    def test_worker_types(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        boundary_count = (manager.worker_types == RolloutWorkerModes.ADR_BOUNDARY).sum()
        assert boundary_count == 40  # 40% of 100

    def test_get_current_ranges(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        ranges = manager.get_current_ranges()
        assert "test_param" in ranges
        assert ranges["test_param"] == [0.0, 0.1]

    def test_modify_adr_param_expand_upper(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        new_val, clamped = manager.modify_adr_param(
            "test_param", "increase_upper", 0.05, [0.0, 1.0]
        )
        assert new_val == pytest.approx(0.15)
        assert not clamped

    def test_modify_adr_param_clamp(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        # Try to expand beyond limits
        new_val, clamped = manager.modify_adr_param(
            "test_param", "increase_upper", 2.0, [0.0, 1.0]
        )
        assert new_val == pytest.approx(1.0)
        assert clamped

    def test_sample_adr_value(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        values = manager.sample_adr_value("test_param", size=1000)
        assert np.all(values >= 0.0)
        assert np.all(values <= 0.1)

    def test_adr_update_expand(self, adr_cfg, dr_params):
        # Use small queue length for testing
        adr_cfg["adr_queue_threshold_length"] = 5
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")

        # Force all boundary envs to test upper boundary (mode=1)
        boundary_envs = torch.where(
            manager.worker_types == RolloutWorkerModes.ADR_BOUNDARY
        )[0]
        manager.adr_modes[boundary_envs] = 1  # upper boundary

        # Fill queue with high performance
        adr_objective = torch.full((100,), 25.0)

        for _ in range(5):
            metrics = manager.adr_update(boundary_envs, adr_objective)

        # Range should have expanded
        ranges = manager.get_current_ranges()
        assert ranges["test_param"][1] > 0.1

    def test_checkpoint_roundtrip(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")

        # Modify state
        manager.modify_adr_param("test_param", "increase_upper", 0.05, [0.0, 1.0])
        manager.rollout_perf = 15.0

        # Save and restore
        state = manager.get_env_state()
        manager2 = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        manager2.set_env_state(state)

        assert manager2.get_current_ranges() == manager.get_current_ranges()
        assert manager2.rollout_perf == 15.0

    def test_sync_ranges_to_dr_params(self, adr_cfg, dr_params):
        manager = ADRManager(adr_cfg, dr_params, num_envs=100, device="cpu")
        manager.modify_adr_param("test_param", "increase_upper", 0.05, [0.0, 1.0])

        updated = manager.sync_ranges_to_dr_params()
        assert updated["sim_params"]["gravity"]["range"] == [0.0, pytest.approx(0.15)]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
