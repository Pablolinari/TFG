"""Tests de HammImageDataset (src/data.py) sobre el HAM10000 completo.

Ejecutar desde codigo/:
    uv run pytest -v
"""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import v2

from data import HammImageDataset, get_transforms

ROOT = Path(__file__).parents[1] / "data" / "HAM10000"
CSV = ROOT / "HAM10000_metadata.csv"
IMG_DIR = ROOT / "raw"
CLASES = sorted(["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"])

pytestmark = pytest.mark.skipif(
    not CSV.exists() or not IMG_DIR.exists(), reason="HAM10000 no descargado"
)


@pytest.fixture(scope="module")
def ds():
    return HammImageDataset(CSV, IMG_DIR)


def test_len(ds):
    assert len(ds) == 10015


def test_clases(ds):
    assert ds.classes == CLASES


def test_getitem_imagen(ds):
    img, _ = ds[0]
    assert isinstance(img, torch.Tensor)
    assert img.dtype == torch.uint8
    assert img.shape == (3, 450, 600)  # C, H, W


def test_getitem_etiqueta(ds):
    _, label = ds[0]
    assert isinstance(label, int)
    assert ds.classes[label] == ds.get_metadata(0)["dx"]


def test_ultimo_indice(ds):
    img, _ = ds[len(ds) - 1]
    assert img.shape[0] == 3


def test_class_counts(ds):
    counts = ds.class_counts()
    assert set(counts.index) == set(CLASES)
    assert counts.sum() == len(ds)
    assert counts["nv"] == 6705  # clase mayoritaria
    assert counts["df"] == 115  # clase minoritaria


def test_get_metadata(ds):
    fila = ds.get_metadata(0)
    for col in ["lesion_id", "image_id", "dx", "age", "sex", "localization"]:
        assert col in fila.index


def test_transform():
    tf = v2.Compose([v2.Resize((224, 224)), v2.ToDtype(torch.float32, scale=True)])
    ds = HammImageDataset(CSV, IMG_DIR, transform=tf)
    img, _ = ds[0]
    assert img.shape == (3, 224, 224)
    assert img.dtype == torch.float32
    assert 0.0 <= img.min() and img.max() <= 1.0


def test_dataloader():
    tf = v2.Compose([v2.Resize((224, 224)), v2.ToDtype(torch.float32, scale=True)])
    ds = HammImageDataset(CSV, IMG_DIR, transform=tf)
    imgs, labels = next(iter(DataLoader(ds, batch_size=4)))
    assert imgs.shape == (4, 3, 224, 224)
    assert labels.shape == (4,)
    assert labels.dtype == torch.int64


def test_class_weights(ds):
    w = ds.class_weights()
    assert w.shape == (len(CLASES),)
    nv, df = CLASES.index("nv"), CLASES.index("df")
    assert w[df] > w[nv]
    # suma ponderada por frecuencia = n_total -> media de pesos por muestra = 1
    assert torch.isclose(ds.sample_weights().mean(), torch.tensor(1.0))


def test_index_of_classes(ds):
    idx = ds.index_of_classes(["df", "vasc"])
    counts = ds.class_counts()
    assert len(idx) == counts["df"] + counts["vasc"]
    assert all(ds.get_metadata(i)["dx"] in ("df", "vasc") for i in idx)


def test_repr(ds):
    r = repr(ds)
    assert "n=10015" in r and "nv=6705" in r


@pytest.mark.parametrize("train", [True, False])
def test_get_transforms(train):
    ds = HammImageDataset(CSV, IMG_DIR, transform=get_transforms(train))
    img, _ = ds[0]
    assert img.shape == (3, 224, 224)
    assert img.dtype == torch.float32
    assert img.min() < 0  # normalizada con media/std de ImageNet, no en [0, 1]
