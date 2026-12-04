"""Shared fixtures for tests. """
import pytest


@pytest.fixture
def context():
    return {
        "n_classes": 2,
        "n_samples": 200,
        "n_features": 8,
        "random_state": 7,
        "n_jobs": 1,
    }
