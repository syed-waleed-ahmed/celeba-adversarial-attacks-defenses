import pytest
import torch
from torch.utils.data import DataLoader

from data.data_loader import AttributeDataset
from data.normalization import channel_stats, denormalize


class FakeCelebA:
    """Three images with the labels of three attributes, in the form torchvision gives them."""

    attr_names = ["Bald", "Smiling", "Young"]
    attributes = torch.tensor([[0, 1, 1], [0, 0, 1], [1, 1, 0]])

    def __len__(self):
        return len(self.attributes)

    def __getitem__(self, index):
        return torch.zeros(3, 8, 8), self.attributes[index]


def test_the_label_is_the_chosen_attribute():
    dataset = AttributeDataset(FakeCelebA(), "Smiling")

    images, labels = next(iter(DataLoader(dataset, batch_size=3)))

    assert images.shape == (3, 3, 8, 8)
    assert labels.tolist() == [1, 0, 1]
    assert labels.dtype == torch.long  # cross_entropy takes no other integer type


def test_an_unknown_attribute_is_rejected_with_the_known_ones():
    with pytest.raises(ValueError, match="'Smile' not found.*Smiling"):
        AttributeDataset(FakeCelebA(), "Smile")


def test_denormalize_reverses_the_normalization():
    pixels = torch.rand(2, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    mean, std = channel_stats(pixels.device)

    assert torch.allclose(denormalize((pixels - mean) / std), pixels, atol=1e-6)
