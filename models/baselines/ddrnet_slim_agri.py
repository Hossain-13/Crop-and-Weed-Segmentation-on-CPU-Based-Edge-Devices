from __future__ import annotations
from torch import nn
from models.extra.realtime_idea_baselines import DDRNetSlimAgri

def build_model(num_classes:int=3, input_channels:int=5, pretrained:bool=False, **kwargs)->nn.Module:
    return DDRNetSlimAgri(num_classes=num_classes, input_channels=input_channels, **kwargs)
