"""Official and trusted-library model factories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from utils.model_utils import LogitsOnlyWrapper, replace_first_conv


@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str
    source: str
    official_status: str
    cpu_note: str
    builder: Callable[..., nn.Module]


def _reject_model_kwargs(model_name: str, model_kwargs: dict[str, Any] | None) -> None:
    if model_kwargs:
        raise ValueError(f"Model '{model_name}' does not support model_kwargs: {sorted(model_kwargs)}")


def build_torchvision_segmentation(
    builder_name: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs(builder_name, model_kwargs)
    import torchvision

    builder = getattr(torchvision.models.segmentation, builder_name)
    weights_backbone = "DEFAULT" if pretrained else None
    kwargs = {
        "weights": None,
        "weights_backbone": weights_backbone,
        "num_classes": num_classes,
    }
    if builder_name.startswith(("fcn_", "deeplabv3_")):
        kwargs["aux_loss"] = None
    model = builder(**kwargs)
    replace_first_conv(model, input_channels, builder_name)
    return LogitsOnlyWrapper(model)


def build_smp_model(
    arch: str,
    encoder_name: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs(f"{arch}_{encoder_name}", model_kwargs)
    try:
        import segmentation_models_pytorch as smp
    except ImportError as exc:
        raise ImportError(
            "SMP models require segmentation-models-pytorch. Install dependencies from requirements.txt."
        ) from exc
    encoder_weights = "imagenet" if pretrained else None
    model_cls = getattr(smp, arch)
    return model_cls(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=input_channels,
        classes=num_classes,
    )


def build_segformer_b0(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs("segformer_b0", model_kwargs)
    from models.segformer_b0 import build_model

    return build_model(num_classes=num_classes, input_channels=input_channels, pretrained=pretrained)


def build_segformer_variant(
    variant: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs(f"segformer_{variant}", model_kwargs)
    from models.segformer_b0 import build_segformer_variant as build_variant

    return build_variant(variant, num_classes=num_classes, input_channels=input_channels, pretrained=pretrained)


def build_pidnet_s(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs("pidnet_s", model_kwargs)
    from models.pidnet_s import build_model

    return build_model(num_classes=num_classes, input_channels=input_channels, pretrained=pretrained)


def build_timm_fpn_model(
    backbone_name: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    _reject_model_kwargs(backbone_name, model_kwargs)
    from models.timm_fpn import build_timm_fpn

    return build_timm_fpn(
        backbone_name=backbone_name,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
    )


def build_agri_mamba_lite_model(
    variant: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.agri_mamba_lite import build_model

    kwargs = dict(model_kwargs or {})
    kwargs.setdefault("variant", variant)
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_agri_mamba_lite_configured_model(
    default_kwargs: dict[str, Any],
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.agri_mamba_lite import build_model

    kwargs = dict(default_kwargs)
    kwargs.update(model_kwargs or {})
    kwargs.setdefault("variant", "s")
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )



def build_milioto_bonnet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.milioto_bonnet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )

def build_frontiers_attention_lite_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.frontiers_attention_lite import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )

def build_official_deeplabv3plus_resnet50_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.official_deeplabv3plus_resnet50 import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )

def build_official_maskformer_resnet50_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.official_maskformer_resnet50 import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )

def build_hctnet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.hctnet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )

def build_reslmffnet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.reslmffnet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_lightm_unet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.lightm_unet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_egcm_unet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.egcm_unet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_fast_scnn_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.fast_scnn_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_pidnet_s_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.pidnet_s_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_lmcsnet_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.baselines.lmcsnet_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_proposed_tradeoff_fusion_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs=None,
):
    from models.proposed.proposed_tradeoff_fusion import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )



def build_pp_liteseg_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs=None,
):
    from models.baselines.pp_liteseg_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )



def build_stdc_seg_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs=None,
):
    from models.baselines.stdc_seg_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )



def build_ddrnet_slim_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs=None,
):
    from models.baselines.ddrnet_slim_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )



def build_bisenetv2_agri_model(
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs=None,
):
    from models.baselines.bisenetv2_agri import build_model

    kwargs = dict(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_cpu_mamba_fpn_model(
    default_kwargs: dict[str, Any],
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.mamba_models.hybrid_fpn import build_model

    kwargs = dict(default_kwargs)
    kwargs.update(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def build_smp_mamba_model(
    default_kwargs: dict[str, Any],
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    from models.mamba_models.smp_mamba import build_model

    kwargs = dict(default_kwargs)
    kwargs.update(model_kwargs or {})
    return build_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        **kwargs,
    )


def _tv(name: str):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_torchvision_segmentation(
        name,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _smp(arch: str, encoder: str):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_smp_model(
        arch,
        encoder,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _segformer(variant: str):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_segformer_variant(
        variant,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _timm_fpn(backbone_name: str):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_timm_fpn_model(
        backbone_name,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _agri_mamba_lite(variant: str):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_agri_mamba_lite_model(
        variant,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _agri_mamba_lite_with(**default_kwargs):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_agri_mamba_lite_configured_model(
        default_kwargs,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )



def _milioto_bonnet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_milioto_bonnet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _frontiers_attention_lite():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_frontiers_attention_lite_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _official_deeplabv3plus_resnet50():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_official_deeplabv3plus_resnet50_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _official_maskformer_resnet50():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_official_maskformer_resnet50_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _hctnet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_hctnet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _reslmffnet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_reslmffnet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _lightm_unet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_lightm_unet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _egcm_unet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_egcm_unet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _fast_scnn_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_fast_scnn_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _pidnet_s_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_pidnet_s_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _lmcsnet_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_lmcsnet_agri_model(
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )

def _cpu_mamba_fpn(**default_kwargs):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_cpu_mamba_fpn_model(
        default_kwargs,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def _smp_mamba(**default_kwargs):
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_smp_mamba_model(
        default_kwargs,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )



def _proposed_tradeoff_fusion():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_proposed_tradeoff_fusion_model(
        num_classes,
        input_channels,
        pretrained,
        model_kwargs=model_kwargs,
    )



def _pp_liteseg_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_pp_liteseg_agri_model(
        num_classes,
        input_channels,
        pretrained,
        model_kwargs=model_kwargs,
    )



def _stdc_seg_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_stdc_seg_agri_model(
        num_classes,
        input_channels,
        pretrained,
        model_kwargs=model_kwargs,
    )



def _ddrnet_slim_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_ddrnet_slim_agri_model(
        num_classes,
        input_channels,
        pretrained,
        model_kwargs=model_kwargs,
    )



def _bisenetv2_agri():
    return lambda num_classes, input_channels, pretrained, model_kwargs=None: build_bisenetv2_agri_model(
        num_classes,
        input_channels,
        pretrained,
        model_kwargs=model_kwargs,
    )


MODEL_SPECS: dict[str, ModelSpec] = {
    "fcn_resnet50": ModelSpec(
        "fcn_resnet50",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/fcn.html",
        "Official TorchVision FCN with ResNet-50 backbone.",
        "CPU-capable but comparatively heavy.",
        _tv("fcn_resnet50"),
    ),
    "fcn_resnet101": ModelSpec(
        "fcn_resnet101",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/fcn.html",
        "Official TorchVision FCN with ResNet-101 backbone.",
        "CPU-capable but one of the heaviest baselines.",
        _tv("fcn_resnet101"),
    ),
    "deeplabv3_resnet50": ModelSpec(
        "deeplabv3_resnet50",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/deeplabv3.html",
        "Official TorchVision DeepLabV3 with ResNet-50 backbone.",
        "Strong baseline; slower CPU inference than mobile backbones.",
        _tv("deeplabv3_resnet50"),
    ),
    "deeplabv3_resnet101": ModelSpec(
        "deeplabv3_resnet101",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/deeplabv3.html",
        "Official TorchVision DeepLabV3 with ResNet-101 backbone.",
        "High-capacity baseline; heavy for CPU reporting.",
        _tv("deeplabv3_resnet101"),
    ),
    "deeplabv3_mobilenetv3_large": ModelSpec(
        "deeplabv3_mobilenetv3_large",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/deeplabv3.html",
        "Official TorchVision DeepLabV3 with MobileNetV3-Large backbone.",
        "Good CPU trade-off among official TorchVision models.",
        _tv("deeplabv3_mobilenet_v3_large"),
    ),
    "lraspp_mobilenetv3_large": ModelSpec(
        "lraspp_mobilenetv3_large",
        "torchvision",
        "https://docs.pytorch.org/vision/stable/models/lraspp.html",
        "Official TorchVision LR-ASPP with MobileNetV3-Large backbone.",
        "Lightweight CPU-oriented baseline.",
        _tv("lraspp_mobilenet_v3_large"),
    ),
    "unet_mobilenet_v2": ModelSpec(
        "unet_mobilenet_v2",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of U-Net with MobileNetV2 encoder.",
        "Light encoder-decoder baseline for CPU tests.",
        _smp("Unet", "mobilenet_v2"),
    ),
    "unet_mobilenetv3_large": ModelSpec(
        "unet_mobilenetv3_large",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of U-Net with timm MobileNetV3-Large encoder.",
        "Mobile-friendly U-Net variant.",
        _smp("Unet", "timm-mobilenetv3_large_100"),
    ),
    "deeplabv3plus_mobilenet_v2": ModelSpec(
        "deeplabv3plus_mobilenet_v2",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of DeepLabV3+ with MobileNetV2 encoder.",
        "Strong published architecture with a light backbone.",
        _smp("DeepLabV3Plus", "mobilenet_v2"),
    ),
    "deeplabv3plus_mit_b0": ModelSpec(
        "deeplabv3plus_mit_b0",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of DeepLabV3+ with MiT-B0 encoder.",
        "Compact transformer-style encoder; usually slower than MobileNet on CPU.",
        _smp("DeepLabV3Plus", "mit_b0"),
    ),
    "fpn_mit_b0": ModelSpec(
        "fpn_mit_b0",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of FPN with MiT-B0 encoder.",
        "Good accuracy candidate; moderate CPU cost.",
        _smp("FPN", "mit_b0"),
    ),
    "fpn_mobilenetv3_large": ModelSpec(
        "fpn_mobilenetv3_large",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of FPN with timm MobileNetV3-Large encoder.",
        "Feature pyramid model with mobile encoder.",
        _smp("FPN", "timm-mobilenetv3_large_100"),
    ),
    "linknet_mobilenetv3_large": ModelSpec(
        "linknet_mobilenetv3_large",
        "smp",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP implementation of LinkNet with timm MobileNetV3-Large encoder.",
        "Efficient encoder-decoder model for CPU inference.",
        _smp("Linknet", "timm-mobilenetv3_large_100"),
    ),
    "unet_resnet34": ModelSpec(
        "unet_resnet34",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP U-Net with official ResNet-34 encoder.",
        "Good CPU/CUDA baseline; DML usually works with conservative settings.",
        _smp("Unet", "resnet34"),
    ),
    "unet_resnet50": ModelSpec(
        "unet_resnet50",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP U-Net with official ResNet-50 encoder.",
        "Higher-capacity CNN baseline; better for CUDA than CPU.",
        _smp("Unet", "resnet50"),
    ),
    "unet_efficientnet_b0": ModelSpec(
        "unet_efficientnet_b0",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP U-Net with EfficientNet-B0 encoder.",
        "Efficient CNN baseline for CPU/CUDA.",
        _smp("Unet", "efficientnet-b0"),
    ),
    "fpn_resnet50": ModelSpec(
        "fpn_resnet50",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP FPN with official ResNet-50 encoder.",
        "Strong CNN baseline; better suited to CUDA than CPU.",
        _smp("FPN", "resnet50"),
    ),
    "fpn_efficientnet_b0": ModelSpec(
        "fpn_efficientnet_b0",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP FPN with EfficientNet-B0 encoder.",
        "Efficient FPN CNN baseline.",
        _smp("FPN", "efficientnet-b0"),
    ),
    "deeplabv3plus_resnet50": ModelSpec(
        "deeplabv3plus_resnet50",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP DeepLabV3+ with official ResNet-50 encoder.",
        "Strong CUDA baseline; moderate CPU cost.",
        _smp("DeepLabV3Plus", "resnet50"),
    ),
    "official_deeplabv3plus_resnet50": ModelSpec(
        "official_deeplabv3plus_resnet50",
        "weedsgalore-paper",
        "https://github.com/GFZ/weedsgalore",
        "WeedsGalore Table 3 DeepLabV3+ ResNet-50 reproduction model.",
        "Use for paper reproduction, not the generic thesis leaderboard.",
        _official_deeplabv3plus_resnet50(),
    ),
    "official_maskformer_resnet50": ModelSpec(
        "official_maskformer_resnet50",
        "weedsgalore-paper",
        "https://arxiv.org/pdf/2502.13103",
        "WeedsGalore Table 3 MaskFormer ResNet-50 reproduction wrapper.",
        "CUDA-oriented MaskFormer model; needs native MaskFormer loss for training.",
        _official_maskformer_resnet50(),
    ),
    "deeplabv3plus_efficientnet_b0": ModelSpec(
        "deeplabv3plus_efficientnet_b0",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP DeepLabV3+ with EfficientNet-B0 encoder.",
        "Efficient CNN DeepLabV3+ baseline.",
        _smp("DeepLabV3Plus", "efficientnet-b0"),
    ),
    "linknet_resnet34": ModelSpec(
        "linknet_resnet34",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP LinkNet with official ResNet-34 encoder.",
        "Efficient CNN encoder-decoder baseline.",
        _smp("Linknet", "resnet34"),
    ),
    "manet_resnet34": ModelSpec(
        "manet_resnet34",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP MA-Net with official ResNet-34 encoder.",
        "Attention CNN baseline; usually best on CUDA.",
        _smp("MAnet", "resnet34"),
    ),
    "pspnet_resnet34": ModelSpec(
        "pspnet_resnet34",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP PSPNet with official ResNet-34 encoder.",
        "Published pyramid pooling baseline.",
        _smp("PSPNet", "resnet34"),
    ),
    "pan_resnet34": ModelSpec(
        "pan_resnet34",
        "smp-cnn",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP PAN with official ResNet-34 encoder.",
        "Published pyramid attention baseline.",
        _smp("PAN", "resnet34"),
    ),
    "unet_mit_b0": ModelSpec(
        "unet_mit_b0",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP U-Net with MiT-B0 transformer encoder.",
        "Compact transformer encoder; CUDA preferred, CPU acceptable for small tests.",
        _smp("Unet", "mit_b0"),
    ),
    "unet_mit_b1": ModelSpec(
        "unet_mit_b1",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP U-Net with MiT-B1 transformer encoder.",
        "Transformer encoder; CUDA preferred.",
        _smp("Unet", "mit_b1"),
    ),
    "deeplabv3plus_mit_b1": ModelSpec(
        "deeplabv3plus_mit_b1",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP DeepLabV3+ with MiT-B1 transformer encoder.",
        "Stronger transformer baseline for CUDA.",
        _smp("DeepLabV3Plus", "mit_b1"),
    ),
    "deeplabv3plus_mit_b2": ModelSpec(
        "deeplabv3plus_mit_b2",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP DeepLabV3+ with MiT-B2 transformer encoder.",
        "CUDA-oriented transformer baseline.",
        _smp("DeepLabV3Plus", "mit_b2"),
    ),
    "fpn_mit_b1": ModelSpec(
        "fpn_mit_b1",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP FPN with MiT-B1 transformer encoder.",
        "Feature pyramid transformer baseline for CUDA.",
        _smp("FPN", "mit_b1"),
    ),
    "fpn_mit_b2": ModelSpec(
        "fpn_mit_b2",
        "smp-transformer",
        "https://github.com/qubvel-org/segmentation_models.pytorch",
        "Trusted SMP FPN with MiT-B2 transformer encoder.",
        "Larger feature pyramid transformer baseline.",
        _smp("FPN", "mit_b2"),
    ),
    "segformer_b0": ModelSpec(
        "segformer_b0",
        "huggingface",
        "https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512",
        "NVIDIA SegFormer-B0 exposed through Hugging Face Transformers.",
        "Small parameter count; transformer ops may be slower on CPU.",
        build_segformer_b0,
    ),
    "segformer_b1": ModelSpec(
        "segformer_b1",
        "huggingface-transformer",
        "https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512",
        "NVIDIA SegFormer-B1 exposed through Hugging Face Transformers.",
        "CUDA preferred; DML may depend on transformer op support.",
        _segformer("b1"),
    ),
    "segformer_b2": ModelSpec(
        "segformer_b2",
        "huggingface-transformer",
        "https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512",
        "NVIDIA SegFormer-B2 exposed through Hugging Face Transformers.",
        "CUDA-oriented transformer baseline; heavier on CPU.",
        _segformer("b2"),
    ),
    "pidnet_s": ModelSpec(
        "pidnet_s",
        "official-adapted",
        "https://github.com/Nota-NetsPresso/ModelZoo-PIDNet",
        "Official PIDNet-S architecture adapted into this repo for dependency-light use.",
        "Designed for real-time segmentation; good CPU candidate.",
        build_pidnet_s,
    ),
    "mambaout_femto_fpn": ModelSpec(
        "mambaout_femto_fpn",
        "experimental-mambaout",
        "https://github.com/huggingface/pytorch-image-models",
        "timm MambaOut-Femto feature backbone with a local FPN segmentation decoder.",
        "Experimental CPU/CUDA MambaOut candidate; not in the official CPU group.",
        _timm_fpn("mambaout_femto"),
    ),
    "mambaout_tiny_fpn": ModelSpec(
        "mambaout_tiny_fpn",
        "experimental-mambaout",
        "https://github.com/huggingface/pytorch-image-models",
        "timm MambaOut-Tiny feature backbone with a local FPN segmentation decoder.",
        "Experimental CPU/CUDA MambaOut candidate; DML support is best-effort.",
        _timm_fpn("mambaout_tiny"),
    ),
    "agri_mamba_lite_xs": ModelSpec(
        "agri_mamba_lite_xs",
        "thesis-cnn-mamba-hybrid",
        "local",
        "Local thesis model: compact CNN encoder plus CPU-portable low-resolution Mamba-style mixer.",
        "Designed for edge CPU inference; no custom CUDA selective-scan dependency.",
        _agri_mamba_lite("xs"),
    ),
    "agri_mamba_lite_s": ModelSpec(
        "agri_mamba_lite_s",
        "thesis-cnn-mamba-hybrid",
        "local",
        "Local thesis model: lightweight CNN encoder plus CPU-portable low-resolution Mamba-style mixer.",
        "Primary speed/accuracy candidate for CPU edge deployment.",
        _agri_mamba_lite("s"),
    ),
    "agri_mamba_lite_m": ModelSpec(
        "agri_mamba_lite_m",
        "thesis-cnn-mamba-hybrid",
        "local",
        "Local thesis model: wider CNN encoder plus two low-resolution Mamba-style mixer blocks.",
        "Higher-accuracy hybrid candidate while remaining CPU portable.",
        _agri_mamba_lite("m"),
    ),
    "milioto_bonnet_agri": ModelSpec(
        "milioto_bonnet_agri",
        "paper-reconstructed-cropweed-cnn",
        "https://arxiv.org/abs/1709.06764",
        "Paper-reconstructed Milioto/Bonnet-style real-time crop/weed CNN with background-knowledge input cues and residual separable bottlenecks.",
        "Very lightweight RGB/multispectral crop-weed baseline; CPU/Pi friendly and no custom CUDA dependencies.",
        _milioto_bonnet_agri(),
    ),
    "frontiers_attention_lite": ModelSpec(
        "frontiers_attention_lite",
        "paper-reconstructed-cnn",
        "https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2023.1320448/full",
        "Paper-reconstructed Attention-aided lightweight crop/weed segmentation network.",
        "Small CNN attention model; CPU/Pi friendly and does not require Mamba/SSM extensions.",
        _frontiers_attention_lite(),
    ),
    "reslmffnet_agri": ModelSpec(
        "reslmffnet_agri",
        "paper-adapted-cnn",
        "https://link.springer.com/article/10.1007/s11554-024-01474-0",
        "ResLMFFNet-style real-time precision-agriculture segmentation network adapted to 5-channel 3-class crop/weed segmentation.",
        "CPU/Pi-friendly multiscale fusion CNN; returns raw 3-class logits and requires no custom CUDA extension.",
        _reslmffnet_agri(),
    ),

    "egcm_unet_agri": ModelSpec(
        "egcm_unet_agri",
        "paper-reconstructed-edge-guided-cnn-mamba-unet",
        "https://www.tandfonline.com/doi/full/10.1080/10106049.2024.2440407",
        "EGCM-UNet-Agri: paper-reconstructed edge-guided hybrid CNN-Mamba U-Net with ORCEB edge branch, MaUNet/VSS-style bottleneck, and EGSAM edge-guided semantic aggregation adapted to 5-channel 3-class WeedsGalore.",
        "Uses a CPU-portable VSS/Mamba-style directional mixer rather than requiring fused selective-scan or mamba-ssm; intended as a Mamba/edge-guided related-work baseline.",
        _egcm_unet_agri(),
    ),
    "agri_mamba_lite_xs_detail256": ModelSpec(
        "agri_mamba_lite_xs_detail256",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS with H/2 f0 detail fusion for 256x256 edge deployment.",
        "Keeps MambaLite at H/16 and adds a small high-resolution detail head.",
        _agri_mamba_lite_with(variant="xs", detail_decoder=True, detail_channels=16),
    ),
    "agri_mamba_lite_s_detail256": ModelSpec(
        "agri_mamba_lite_s_detail256",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-S with H/2 f0 detail fusion for 256x256 edge deployment.",
        "Keeps MambaLite at H/16 and adds a small high-resolution detail head.",
        _agri_mamba_lite_with(variant="s", detail_decoder=True, detail_channels=24),
    ),
    "agri_mamba_lite_m_detail256": ModelSpec(
        "agri_mamba_lite_m_detail256",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-M with H/2 f0 detail fusion for 256x256 edge deployment.",
        "Keeps MambaLite at H/16 and adds a small high-resolution detail head.",
        _agri_mamba_lite_with(variant="m", detail_decoder=True, detail_channels=32),
    ),
    "agri_mamba_lite_xs_detail256_mix96_k5": ModelSpec(
        "agri_mamba_lite_xs_detail256_mix96_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with projected 96-channel MambaLite mixer and k=5 sequence conv.",
        "Tests whether narrower low-resolution mixing improves Pi-style latency.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            mixer_channels=96,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_s_detail256_mix96_k5": ModelSpec(
        "agri_mamba_lite_s_detail256_mix96_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-S detail256 with projected 96-channel MambaLite mixer and k=5 sequence conv.",
        "Tests whether narrower low-resolution mixing improves Pi-style latency.",
        _agri_mamba_lite_with(
            variant="s",
            detail_decoder=True,
            detail_channels=24,
            mixer_channels=96,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_m_detail256_mix128_k5": ModelSpec(
        "agri_mamba_lite_m_detail256_mix128_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-M detail256 with projected 128-channel MambaLite mixer and k=5 sequence conv.",
        "Tests whether narrower low-resolution mixing improves Pi-style latency.",
        _agri_mamba_lite_with(
            variant="m",
            detail_decoder=True,
            detail_channels=32,
            mixer_channels=128,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_xs_detail256_expand1": ModelSpec(
        "agri_mamba_lite_xs_detail256_expand1",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with expand_ratio=1.0 for Pi4B speed ablation.",
        "Tests lower channel expansion cost while preserving H/2 detail fusion.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            expand_ratio=1.0,
        ),
    ),
    "agri_mamba_lite_xs_detail256_expand1_mix96_k5": ModelSpec(
        "agri_mamba_lite_xs_detail256_expand1_mix96_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with expand_ratio=1.0, projected 96-channel mixer, and k=5.",
        "Primary optimized detail256 speed/accuracy ablation for Pi4B testing.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            expand_ratio=1.0,
            mixer_channels=96,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_s_detail256_expand1_mix96_k5": ModelSpec(
        "agri_mamba_lite_s_detail256_expand1_mix96_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-S detail256 with expand_ratio=1.0, projected 96-channel mixer, and k=5.",
        "Optional larger optimized detail256 ablation for Pi4B testing.",
        _agri_mamba_lite_with(
            variant="s",
            detail_decoder=True,
            detail_channels=24,
            expand_ratio=1.0,
            mixer_channels=96,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_m_detail256_expand1_mix128_k5": ModelSpec(
        "agri_mamba_lite_m_detail256_expand1_mix128_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-M detail256 with expand_ratio=1.0, projected 128-channel mixer, and k=5.",
        "Optional larger optimized detail256 ablation for Pi4B testing.",
        _agri_mamba_lite_with(
            variant="m",
            detail_decoder=True,
            detail_channels=32,
            expand_ratio=1.0,
            mixer_channels=128,
            mamba_kernel=5,
        ),
    ),
    "agri_mamba_lite_xs_detail256_dilateds3": ModelSpec(
        "agri_mamba_lite_xs_detail256_dilateds3",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with stride-1 dilated stage3 to preserve a 32x32 bottleneck at 256 input.",
        "Accuracy-risk/speed-risk ablation; benchmark separately on Pi4B.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            dilated_stage3=True,
        ),
    ),
    "agri_mamba_lite_xs_detail256_dilateds3_expand1_mix96_k5": ModelSpec(
        "agri_mamba_lite_xs_detail256_dilateds3_expand1_mix96_k5",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with dilated stage3, expand_ratio=1.0, projected 96-channel mixer, and k=5.",
        "Primary full optimized+dilated ablation for accuracy/FPS tradeoff testing.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            expand_ratio=1.0,
            mixer_channels=96,
            mamba_kernel=5,
            dilated_stage3=True,
        ),
    ),
    "agri_mamba_lite_xs_detail256_pixelshuffle": ModelSpec(
        "agri_mamba_lite_xs_detail256_pixelshuffle",
        "thesis-detail256-ablation",
        "local",
        "AgriMambaLite-XS detail256 with tiny PixelShuffle final upsampling head.",
        "Tests whether learned final upsampling recovers thin crop/weed structure.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            pixelshuffle_head=True,
        ),
    ),
    
    "lightm_unet_agri": ModelSpec(
        "lightm_unet_agri",
        "paper-adapted-mamba-unet",
        "https://arxiv.org/abs/2403.05246",
        "LightM-UNet-Agri: LightM-UNet-style 2D Residual Vision Mamba UNet adapted to 5-channel 3-class crop/weed segmentation.",
        "Uses RVM/VSS-style blocks, three encoder blocks, four RVM bottleneck layers, three decoder blocks, additive skips, and raw logits. Optional mamba_ssm; CPU-safe fallback when unavailable.",
        _lightm_unet_agri(),
    ),

    "fast_scnn_agri": ModelSpec(
        "fast_scnn_agri",
        "real-time-cnn",
        "https://arxiv.org/abs/1902.04502",
        "Fast-SCNN-Agri: Fast-SCNN learning-to-downsample + global feature extractor + feature fusion adapted to 5-channel 3-class crop/weed segmentation.",
        "Paper-reconstructed Fast-SCNN baseline with raw logits, configurable 5-channel input, and no external dependencies.",
        _fast_scnn_agri(),
    ),
    "pp_liteseg_agri": ModelSpec(
        "pp_liteseg_agri",
        "real-time-cnn",
        "https://arxiv.org/abs/1902.04502",
        "PP-LiteSeg-Agri: PP-LiteSeg-Agri learning-to-downsample + global feature extractor + feature fusion adapted to 5-channel 3-class crop/weed segmentation.",
        "Paper-reconstructed PP-LiteSeg-Agri baseline with raw logits, configurable 5-channel input, and no external dependencies.",
        _pp_liteseg_agri(),
    ),
    "stdc_seg_agri": ModelSpec(
        "stdc_seg_agri",
        "real-time-cnn",
        "https://arxiv.org/abs/1902.04502",
        "STDC-Seg-Agri: STDC-Seg-Agri learning-to-downsample + global feature extractor + feature fusion adapted to 5-channel 3-class crop/weed segmentation.",
        "Paper-reconstructed STDC-Seg-Agri baseline with raw logits, configurable 5-channel input, and no external dependencies.",
        _stdc_seg_agri(),
    ),
    "ddrnet_slim_agri": ModelSpec(
        "ddrnet_slim_agri",
        "real-time-cnn",
        "https://arxiv.org/abs/1902.04502",
        "DDRNet-Slim-Agri: DDRNet-Slim-Agri learning-to-downsample + global feature extractor + feature fusion adapted to 5-channel 3-class crop/weed segmentation.",
        "Paper-reconstructed DDRNet-Slim-Agri baseline with raw logits, configurable 5-channel input, and no external dependencies.",
        _ddrnet_slim_agri(),
    ),
    "bisenetv2_agri": ModelSpec(
        "bisenetv2_agri",
        "real-time-cnn",
        "https://arxiv.org/abs/1902.04502",
        "BiSeNetV2-Agri: BiSeNetV2-Agri learning-to-downsample + global feature extractor + feature fusion adapted to 5-channel 3-class crop/weed segmentation.",
        "Paper-reconstructed BiSeNetV2-Agri baseline with raw logits, configurable 5-channel input, and no external dependencies.",
        _bisenetv2_agri(),
    ),

    "pidnet_s_agri": ModelSpec(
        "pidnet_s_agri",
        "real-time-boundary-detail",
        "https://arxiv.org/abs/2206.02066",
        "PIDNet-S-Agri: PIDNet-S-style P/detail, I/context, and D/boundary branches adapted to crop/weed segmentation.",
        "Paper-adapted PIDNet-S baseline using boundary attention fusion, raw logits, and pure PyTorch modules.",
        _pidnet_s_agri(),
    ),

    "lmcsnet_agri": ModelSpec(
        "lmcsnet_agri",
        "multispectral-transformer-cnn",
        "https://arxiv.org/abs/2505.07444",
        "LMCSNet-Agri: lightweight multispectral crop-weed Transformer-CNN hybrid with modality-specific encoders and dynamic gated fusion.",
        "Paper-reconstructed WeedsGalore multispectral baseline using RGB/RE/NIR encoders, transformer refinement, gated fusion, and pyramid decoding.",
        _lmcsnet_agri(),
    ),
    "proposed_tradeoff_fusion": ModelSpec(
        "proposed_tradeoff_fusion",
        "multispectral-transformer-cnn",
        "https://arxiv.org/abs/2505.07444",
        "Proposed Tradeoff Fusion: lightweight multispectral crop-weed Transformer-CNN hybrid with modality-specific encoders and dynamic gated fusion.",
        "Paper-reconstructed WeedsGalore multispectral baseline using RGB/RE/NIR encoders, transformer refinement, gated fusion, and pyramid decoding.",
        _proposed_tradeoff_fusion(),
    ),
    "hctnet_agri": ModelSpec(
        "hctnet_agri",
        "paper-reconstructed-cnn-transformer",
        "https://www.sciencedirect.com/science/article/pii/S0261219424004460",
        "HCTNet-Agri: paper-reconstructed hybrid CNN-transformer crop/weed segmentation network with CEDB, PITSEM, G-L SFB, and FEB modules adapted to 5-channel 3-class WeedsGalore.",
        "Lightweight embedded-device baseline; transformer is restricted to H/16 features and requires no custom CUDA extension.",
        _hctnet_agri(),
    ),
    "agri_mamba_lite_xs_detail256_midmamba_f2": ModelSpec(
        "agri_mamba_lite_xs_detail256_midmamba_f2",
        "thesis-detail256-ablation-risky",
        "local",
        "AgriMambaLite-XS detail256 with an additional f2 MambaLite mixer.",
        "Optional risky ablation; may hurt Pi4B FPS and is excluded from default runs.",
        _agri_mamba_lite_with(
            variant="xs",
            detail_decoder=True,
            detail_channels=16,
            midmamba_f2=True,
        ),
    ),
}

TIMM_MAMBA_FUSION_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "kmamba_resnet18_fpn_bottleneck_d1": {
        "backbone_name": "resnet18",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet18_fpn_bottleneck_d2": {
        "backbone_name": "resnet18",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet18_fpn_last2_d1": {
        "backbone_name": "resnet18",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet34_fpn_bottleneck_d1": {
        "backbone_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 128,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet34_fpn_bottleneck_d2": {
        "backbone_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "decoder_channels": 128,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet34_fpn_last2_d1": {
        "backbone_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "decoder_channels": 128,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet34_fpn_last2_d2": {
        "backbone_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 2,
        "decoder_channels": 128,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_resnet34_fpn_bidir_d1": {
        "backbone_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "bidirectional": True,
        "decoder_channels": 128,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_mobilenetv3_fpn_bottleneck_d1": {
        "backbone_name": "mobilenetv3_large_100",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_mobilenetv3_fpn_last2_d1": {
        "backbone_name": "mobilenetv3_large_100",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_efficientnet_b0_fpn_bottleneck_d1": {
        "backbone_name": "efficientnet_b0",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_efficientnet_b0_fpn_bottleneck_d2": {
        "backbone_name": "efficientnet_b0",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "kmamba_efficientnet_b0_fpn_last2_d1": {
        "backbone_name": "efficientnet_b0",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "d_state": 8,
        "expand": 1.0,
    },
    "lmamba_resnet18_fpn_bottleneck_d1": {
        "backbone_name": "resnet18",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_resnet18_fpn_bottleneck_d3": {
        "backbone_name": "resnet18",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 3,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_resnet18_fpn_all_d1": {
        "backbone_name": "resnet18",
        "backend": "lite",
        "mamba_mode": "all",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_resnet34_fpn_bottleneck_d1": {
        "backbone_name": "resnet34",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 128,
        "expand": 1.5,
    },
    "lmamba_resnet34_fpn_last2_d2": {
        "backbone_name": "resnet34",
        "backend": "lite",
        "mamba_mode": "last2",
        "mamba_depth": 2,
        "decoder_channels": 128,
        "expand": 1.5,
    },
    "lmamba_mobilenetv3_fpn_bottleneck_d1": {
        "backbone_name": "mobilenetv3_large_100",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_mobilenetv3_fpn_bottleneck_d3": {
        "backbone_name": "mobilenetv3_large_100",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 3,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_mobilenetv3_fpn_all_d1": {
        "backbone_name": "mobilenetv3_large_100",
        "backend": "lite",
        "mamba_mode": "all",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_efficientnet_b0_fpn_bottleneck_d1": {
        "backbone_name": "efficientnet_b0",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
    "lmamba_efficientnet_b0_fpn_all_d1": {
        "backbone_name": "efficientnet_b0",
        "backend": "lite",
        "mamba_mode": "all",
        "mamba_depth": 1,
        "decoder_channels": 96,
        "expand": 1.5,
    },
}

SMP_MAMBA_FUSION_MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "kunet_resnet18_bottleneck_d1": {
        "arch": "Unet",
        "encoder_name": "resnet18",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_resnet18_bottleneck_d2": {
        "arch": "Unet",
        "encoder_name": "resnet18",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "d_state": 8,
    },
    "kunet_resnet34_bottleneck_d1": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_resnet34_bottleneck_d2": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "d_state": 8,
    },
    "kunet_resnet34_last2_d1": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_resnet34_last2_d2": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 2,
        "d_state": 8,
    },
    "kunet_resnet34_bidir_d1": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "bidirectional": True,
        "d_state": 8,
    },
    "kunet_mobilenetv2_bottleneck_d1": {
        "arch": "Unet",
        "encoder_name": "mobilenet_v2",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_mobilenetv2_alllow_d1": {
        "arch": "Unet",
        "encoder_name": "mobilenet_v2",
        "backend": "kroggen",
        "mamba_mode": "all_low",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_efficientnet_b0_bottleneck_d1": {
        "arch": "Unet",
        "encoder_name": "efficientnet-b0",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kunet_efficientnet_b0_bottleneck_d2": {
        "arch": "Unet",
        "encoder_name": "efficientnet-b0",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 2,
        "d_state": 8,
    },
    "kunet_efficientnet_b0_last2_d1": {
        "arch": "Unet",
        "encoder_name": "efficientnet-b0",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kfpn_resnet34_bottleneck_d1": {
        "arch": "FPN",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kfpn_resnet34_last2_d1": {
        "arch": "FPN",
        "encoder_name": "resnet34",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kfpn_efficientnet_b0_bottleneck_d1": {
        "arch": "FPN",
        "encoder_name": "efficientnet-b0",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kdeeplab_resnet50_bottleneck_d1": {
        "arch": "DeepLabV3Plus",
        "encoder_name": "resnet50",
        "backend": "kroggen",
        "mamba_mode": "bottleneck",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "kdeeplab_resnet50_last2_d1": {
        "arch": "DeepLabV3Plus",
        "encoder_name": "resnet50",
        "backend": "kroggen",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "d_state": 8,
    },
    "lunet_resnet18_alllow_d1": {
        "arch": "Unet",
        "encoder_name": "resnet18",
        "backend": "lite",
        "mamba_mode": "all_low",
        "mamba_depth": 1,
        "expand": 1.5,
    },
    "lunet_resnet34_bottleneck_d3": {
        "arch": "Unet",
        "encoder_name": "resnet34",
        "backend": "lite",
        "mamba_mode": "bottleneck",
        "mamba_depth": 3,
        "expand": 1.5,
    },
    "lunet_mobilenetv2_alllow_d1": {
        "arch": "Unet",
        "encoder_name": "mobilenet_v2",
        "backend": "lite",
        "mamba_mode": "all_low",
        "mamba_depth": 1,
        "expand": 1.5,
    },
    "lfpn_mobilenetv2_last2_d2": {
        "arch": "FPN",
        "encoder_name": "mobilenet_v2",
        "backend": "lite",
        "mamba_mode": "last2",
        "mamba_depth": 2,
        "expand": 1.5,
    },
    "ldeeplab_mobilenetv2_last2_d1": {
        "arch": "DeepLabV3Plus",
        "encoder_name": "mobilenet_v2",
        "backend": "lite",
        "mamba_mode": "last2",
        "mamba_depth": 1,
        "expand": 1.5,
    },
}

CPU_MAMBA_FUSION_MODEL_CONFIGS = {
    **TIMM_MAMBA_FUSION_MODEL_CONFIGS,
    **SMP_MAMBA_FUSION_MODEL_CONFIGS,
}
TIMM_MAMBA_FUSION_MODELS = list(TIMM_MAMBA_FUSION_MODEL_CONFIGS)
SMP_MAMBA_FUSION_MODELS = list(SMP_MAMBA_FUSION_MODEL_CONFIGS)
CPU_MAMBA_FUSION_MODELS = list(CPU_MAMBA_FUSION_MODEL_CONFIGS)
CPU_MAMBA_FUSION_PRIORITY_MODELS = [
    "kunet_resnet18_bottleneck_d1",
    "kunet_resnet34_bottleneck_d1",
    "kunet_resnet34_bottleneck_d2",
    "kunet_resnet34_last2_d1",
    "kunet_mobilenetv2_bottleneck_d1",
    "kunet_efficientnet_b0_bottleneck_d1",
    "kfpn_resnet34_bottleneck_d1",
    "kdeeplab_resnet50_bottleneck_d1",
    "kmamba_resnet18_fpn_bottleneck_d1",
    "kmamba_resnet34_fpn_last2_d1",
    "kmamba_mobilenetv3_fpn_bottleneck_d1",
    "kmamba_efficientnet_b0_fpn_bottleneck_d1",
    "lmamba_resnet18_fpn_all_d1",
    "lunet_mobilenetv2_alllow_d1",
    "ldeeplab_mobilenetv2_last2_d1",
]

MODEL_SPECS.update(
    {
        name: ModelSpec(
            name,
            f"cpu-mamba-timm-fpn-{cfg['backend']}",
            "https://github.com/kroggen/mamba-cpu"
            if cfg["backend"] == "kroggen"
            else "local-lite-token-mixer",
            (
                "timm CNN feature pyramid with CPU selective-scan Mamba adapters."
                if cfg["backend"] == "kroggen"
                else "timm CNN feature pyramid with local CPU-friendly gated Conv1d Mamba-style adapters."
            ),
            (
                f"Fusion mode={cfg['mamba_mode']}, mamba_depth={cfg.get('mamba_depth', 1)}, "
                f"backbone={cfg['backbone_name']}; designed for thesis CPU edge ablations."
            ),
            _cpu_mamba_fpn(**cfg),
        )
        for name, cfg in TIMM_MAMBA_FUSION_MODEL_CONFIGS.items()
    }
)

MODEL_SPECS.update(
    {
        name: ModelSpec(
            name,
            f"cpu-mamba-smp-{cfg['arch'].lower()}-{cfg['backend']}",
            "https://github.com/kroggen/mamba-cpu + https://github.com/qubvel-org/segmentation_models.pytorch"
            if cfg["backend"] == "kroggen"
            else "local-lite-token-mixer + https://github.com/qubvel-org/segmentation_models.pytorch",
            (
                f"SMP {cfg['arch']} decoder with CPU selective-scan Mamba adapters inserted into encoder features."
                if cfg["backend"] == "kroggen"
                else f"SMP {cfg['arch']} decoder with local CPU-friendly gated Conv1d Mamba-style adapters."
            ),
            (
                f"Fusion mode={cfg['mamba_mode']}, mamba_depth={cfg.get('mamba_depth', 1)}, "
                f"encoder={cfg['encoder_name']}; designed for thesis CPU edge ablations."
            ),
            _smp_mamba(**cfg),
        )
        for name, cfg in SMP_MAMBA_FUSION_MODEL_CONFIGS.items()
    }
)

CORE_OFFICIAL_CPU_MODELS = [
    "fcn_resnet50",
    "fcn_resnet101",
    "deeplabv3_resnet50",
    "deeplabv3_resnet101",
    "deeplabv3_mobilenetv3_large",
    "lraspp_mobilenetv3_large",
    "unet_mobilenet_v2",
    "unet_mobilenetv3_large",
    "deeplabv3plus_mobilenet_v2",
    "deeplabv3plus_mit_b0",
    "fpn_mit_b0",
    "fpn_mobilenetv3_large",
    "linknet_mobilenetv3_large",
    "segformer_b0",
    "pidnet_s",
]

ADDITIONAL_CNN_MODELS = [
    "unet_resnet34",
    "unet_resnet50",
    "unet_efficientnet_b0",
    "fpn_resnet50",
    "fpn_efficientnet_b0",
    "deeplabv3plus_resnet50",
    "deeplabv3plus_efficientnet_b0",
    "linknet_resnet34",
    "manet_resnet34",
    "pspnet_resnet34",
    "pan_resnet34",
]

ADDITIONAL_TRANSFORMER_MODELS = [
    "unet_mit_b0",
    "unet_mit_b1",
    "deeplabv3plus_mit_b1",
    "deeplabv3plus_mit_b2",
    "fpn_mit_b1",
    "fpn_mit_b2",
    "segformer_b1",
    "segformer_b2",
]

PAPER_TABLE3_MODELS = [
    "official_deeplabv3plus_resnet50",
    "official_maskformer_resnet50",
]

EXPERIMENTAL_MAMBA_MODELS = [
    "mambaout_femto_fpn",
    "mambaout_tiny_fpn",
]

THESIS_36_BASELINE_MODELS = (
    CORE_OFFICIAL_CPU_MODELS
    + ADDITIONAL_CNN_MODELS
    + ADDITIONAL_TRANSFORMER_MODELS
    + EXPERIMENTAL_MAMBA_MODELS
)

THESIS_HYBRID_MODELS = [
    "agri_mamba_lite_xs",
    "agri_mamba_lite_s",
    "agri_mamba_lite_m",
]

THESIS_DETAIL256_MODELS = [
    "agri_mamba_lite_xs_detail256",
    "agri_mamba_lite_s_detail256",
    "agri_mamba_lite_m_detail256",
    "agri_mamba_lite_xs_detail256_mix96_k5",
    "agri_mamba_lite_s_detail256_mix96_k5",
    "agri_mamba_lite_m_detail256_mix128_k5",
    "agri_mamba_lite_xs_detail256_expand1",
    "agri_mamba_lite_xs_detail256_expand1_mix96_k5",
    "agri_mamba_lite_s_detail256_expand1_mix96_k5",
    "agri_mamba_lite_m_detail256_expand1_mix128_k5",
    "agri_mamba_lite_xs_detail256_dilateds3",
    "agri_mamba_lite_xs_detail256_dilateds3_expand1_mix96_k5",
    "agri_mamba_lite_xs_detail256_pixelshuffle",
    "agri_mamba_lite_xs_detail256_midmamba_f2",
]

OFFICIAL_CPU_MODELS = CORE_OFFICIAL_CPU_MODELS + ADDITIONAL_CNN_MODELS + ["unet_mit_b0"]
CUDA_EXTENDED_MODELS = (
    CORE_OFFICIAL_CPU_MODELS
    + ADDITIONAL_CNN_MODELS
    + ADDITIONAL_TRANSFORMER_MODELS
    + PAPER_TABLE3_MODELS
    + EXPERIMENTAL_MAMBA_MODELS
    + THESIS_HYBRID_MODELS
)
DML_RECOMMENDED_MODELS = [
    "lraspp_mobilenetv3_large",
    "deeplabv3_mobilenetv3_large",
    "unet_mobilenet_v2",
    "unet_mobilenetv3_large",
    "fpn_mobilenetv3_large",
    "linknet_mobilenetv3_large",
    "unet_resnet34",
    "unet_efficientnet_b0",
    "fpn_efficientnet_b0",
    "linknet_resnet34",
]

MODEL_ALIASES = {
    "deeplabv3_mobilenet": "deeplabv3_mobilenetv3_large",
    "mobilenetv3_lraspp": "lraspp_mobilenetv3_large",
    "unet": "unet_mobilenet_v2",
    "unet_small": "unet_mobilenet_v2",
    "segformer": "segformer_b0",
    "mambaout_femto": "mambaout_femto_fpn",
    "mambaout_tiny": "mambaout_tiny_fpn",
    "agri_mamba_lite": "agri_mamba_lite_s",
    "agri_mamba": "agri_mamba_lite_s",
    "fast_scnn": "fast_scnn_agri",
    "pidnet_s": "pidnet_s_agri",
    "pidnet": "pidnet_s_agri",
    "lmcsnet": "lmcsnet_agri",
    "lightweight_ms_cropweed": "lmcsnet_agri",
    "egcm_unet": "egcm_unet_agri",
    "egcm_unet_agri_ms": "egcm_unet_agri",
    "lightm_unet": "lightm_unet_agri",
    "lightmunet": "lightm_unet_agri",
    "paper_deeplabv3plus_resnet50": "official_deeplabv3plus_resnet50",
    "paper_maskformer_resnet50": "official_maskformer_resnet50",
    "kmamba_resnet18_fpn_bottleneck": "kmamba_resnet18_fpn_bottleneck_d1",
    "kmamba_resnet18_fpn_last2": "kmamba_resnet18_fpn_last2_d1",
    "kmamba_resnet34_fpn_bottleneck": "kmamba_resnet34_fpn_bottleneck_d1",
    "kmamba_resnet34_fpn_last2": "kmamba_resnet34_fpn_last2_d1",
    "kmamba_resnet34_fpn_bidir": "kmamba_resnet34_fpn_bidir_d1",
    "kmamba_mobilenetv3_fpn_bottleneck": "kmamba_mobilenetv3_fpn_bottleneck_d1",
    "kmamba_mobilenetv3_fpn_last2": "kmamba_mobilenetv3_fpn_last2_d1",
    "kmamba_efficientnet_b0_fpn_bottleneck": "kmamba_efficientnet_b0_fpn_bottleneck_d1",
    "kmamba_efficientnet_b0_fpn_last2": "kmamba_efficientnet_b0_fpn_last2_d1",
    "lmamba_resnet18_fpn_bottleneck": "lmamba_resnet18_fpn_bottleneck_d1",
    "lmamba_resnet18_fpn_all": "lmamba_resnet18_fpn_all_d1",
    "lmamba_resnet34_fpn_bottleneck": "lmamba_resnet34_fpn_bottleneck_d1",
    "lmamba_resnet34_fpn_last2": "lmamba_resnet34_fpn_last2_d2",
    "lmamba_mobilenetv3_fpn_bottleneck": "lmamba_mobilenetv3_fpn_bottleneck_d1",
    "lmamba_mobilenetv3_fpn_all": "lmamba_mobilenetv3_fpn_all_d1",
    "lmamba_efficientnet_b0_fpn_bottleneck": "lmamba_efficientnet_b0_fpn_bottleneck_d1",
    "lmamba_efficientnet_b0_fpn_all": "lmamba_efficientnet_b0_fpn_all_d1",
}


def build_model(
    model_name: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    canonical = MODEL_ALIASES.get(model_name, model_name)
    if canonical not in MODEL_SPECS:
        raise ValueError(f"Unknown official model '{model_name}'. Available models: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[canonical].builder(num_classes, input_channels, pretrained, model_kwargs=model_kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
