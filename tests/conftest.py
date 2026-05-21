from pathlib import Path

import pytest

SAMPLES_DIR = Path(__file__).parent / "samples"


@pytest.fixture
def samples_dir() -> Path:
    return SAMPLES_DIR


@pytest.fixture
def sample_cni_path(samples_dir: Path) -> Path:
    p = samples_dir / "cni_sample.jpg"
    if not p.exists():
        pytest.skip("Échantillon CNI absent (samples/cni_sample.jpg)")
    return p


@pytest.fixture
def sample_rib_path(samples_dir: Path) -> Path:
    p = samples_dir / "rib_sample.jpg"
    if not p.exists():
        pytest.skip("Échantillon RIB absent (samples/rib_sample.jpg)")
    return p


@pytest.fixture
def sample_justif_path(samples_dir: Path) -> Path:
    p = samples_dir / "justif_sample.jpg"
    if not p.exists():
        pytest.skip("Échantillon justificatif absent (samples/justif_sample.jpg)")
    return p
