"""Checks imports and presence of model interfaces only, not algorithm quality."""
import importlib
import pytest

@pytest.mark.parametrize("module", ["content", "user_cf", "clustering", "association", "common.baseline"])
def test_model_interface_exists(module):
    cls = importlib.import_module("recsys." + module).Recommender
    assert callable(cls.fit) and callable(cls.recommend)
