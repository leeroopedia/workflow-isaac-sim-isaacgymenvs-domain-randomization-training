"""Tests for configuration utilities."""

import pytest
from src.utils.config import merge_configs


class TestMergeConfigs:
    """Tests for config merging."""

    def test_simple_override(self):
        base = {"a": 1, "b": 2}
        override = {"b": 10}
        result = merge_configs(base, override)
        assert result == {"a": 1, "b": 10}

    def test_nested_merge(self):
        base = {"a": {"b": 1, "c": 2}}
        override = {"a": {"c": 10}}
        result = merge_configs(base, override)
        assert result == {"a": {"b": 1, "c": 10}}

    def test_new_keys(self):
        base = {"a": 1}
        override = {"b": 2}
        result = merge_configs(base, override)
        assert result == {"a": 1, "b": 2}

    def test_deep_merge(self):
        base = {"task": {"name": "test", "params": {"lr": 0.001, "epochs": 100}}}
        override = {"task": {"params": {"lr": 0.01}}}
        result = merge_configs(base, override)
        assert result["task"]["name"] == "test"
        assert result["task"]["params"]["lr"] == 0.01
        assert result["task"]["params"]["epochs"] == 100

    def test_no_mutation(self):
        base = {"a": {"b": 1}}
        override = {"a": {"c": 2}}
        merge_configs(base, override)
        assert "c" not in base["a"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
