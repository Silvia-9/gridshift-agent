from pathlib import Path

import pytest

from gridshift.data_loader import load_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ASSUMPTIONS = ROOT / "config" / "assumptions.json"


@pytest.fixture(scope="session")
def loaded():
    return load_config(DATA / "facility_config.json", ASSUMPTIONS)


@pytest.fixture(scope="session")
def cfg(loaded):
    return loaded.config


@pytest.fixture(scope="session")
def battery(cfg):
    return cfg.battery


@pytest.fixture(scope="session")
def solar(cfg):
    return cfg.solar
