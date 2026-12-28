"""The classifier: a ResNet-18 that already learned to see on ImageNet."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from skyrescue.data.common import CLASSES

PRETRAINED = ResNet18_Weights.IMAGENET1K_V1


def build_model(weights: ResNet18_Weights | None = PRETRAINED) -> nn.Module:
    """Load ResNet-18 and swap its last layer (1000 ImageNet classes) for our five.

    All layers stay trainable, so the early ones can adapt to views from above.
    Tests pass weights=None, because they must not download anything.
    """
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    return model
