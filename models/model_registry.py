"""Model registry for official/trusted segmentation benchmark models."""

from __future__ import annotations

from models.factories import (
    ADDITIONAL_CNN_MODELS,
    ADDITIONAL_TRANSFORMER_MODELS,
    CPU_MAMBA_FUSION_MODELS,
    CPU_MAMBA_FUSION_PRIORITY_MODELS,
    CORE_OFFICIAL_CPU_MODELS,
    CUDA_EXTENDED_MODELS,
    DML_RECOMMENDED_MODELS,
    EXPERIMENTAL_MAMBA_MODELS,
    MODEL_ALIASES,
    MODEL_SPECS,
    OFFICIAL_CPU_MODELS,
    PAPER_TABLE3_MODELS,
    THESIS_36_BASELINE_MODELS,
    THESIS_DETAIL256_MODELS,
    THESIS_HYBRID_MODELS,
    build_model,
)


REWORKED_BASELINE_MODELS_13 = [
    "frontiers_attention_lite",
    "reslmffnet_agri",
    "hctnet_agri",
    "milioto_bonnet_agri",
    "lightm_unet_agri",
    "egcm_unet_agri",
    "fast_scnn_agri",
    "pidnet_s_agri",
    "lmcsnet_agri",
    "pp_liteseg_agri",
    "stdc_seg_agri",
    "ddrnet_slim_agri",
    "bisenetv2_agri",
]
REWORKED_PROPOSED_MODELS = [
    "proposed_tradeoff_fusion",
]
REWORKED_THESIS_MODELS = REWORKED_BASELINE_MODELS_13 + REWORKED_PROPOSED_MODELS

AVAILABLE_MODELS = REWORKED_THESIS_MODELS

# Focused groups for large datasets. These are based on the completed
# WeedsGalore 3-class CPU leaderboard and keep a mix of high-accuracy,
# efficient, and thesis-important baseline families.
HUGE_DATASET_PRIORITY_MODELS = [
    "unet_resnet34",
    "segformer_b1",
    "mambaout_tiny_fpn",
    "unet_mit_b1",
    "unet_mobilenet_v2",
    "fpn_mit_b1",
    "segformer_b0",
    "pspnet_resnet34",
    "fpn_mit_b0",
    "fpn_resnet50",
    "fcn_resnet50",
    "unet_mit_b0",
    "mambaout_femto_fpn",
    "manet_resnet34",
    "deeplabv3_resnet50",
]
HUGE_DATASET_DEFERRED_MODELS = [
    model for model in CUDA_EXTENDED_MODELS if model not in HUGE_DATASET_PRIORITY_MODELS
]
MODEL_GROUPS = {
    "core_official_cpu": CORE_OFFICIAL_CPU_MODELS,
    "official_cpu": OFFICIAL_CPU_MODELS,
    "thesis_36_baselines": THESIS_36_BASELINE_MODELS,
    "weedsgalore_36_baselines": THESIS_36_BASELINE_MODELS,
    "phenobench_36_baselines": THESIS_36_BASELINE_MODELS,
    "strict_36_baselines": THESIS_36_BASELINE_MODELS,
    "additional_cnn": ADDITIONAL_CNN_MODELS,
    "additional_transformer": ADDITIONAL_TRANSFORMER_MODELS,
    "paper_table3": PAPER_TABLE3_MODELS,
    "weedsgalore_table3": PAPER_TABLE3_MODELS,
    "experimental_mamba": EXPERIMENTAL_MAMBA_MODELS,
    "thesis_hybrid": THESIS_HYBRID_MODELS,
    "agri_hybrid": THESIS_HYBRID_MODELS,
    "thesis_detail256": THESIS_DETAIL256_MODELS,
    "agri_detail256": THESIS_DETAIL256_MODELS,
    "cpu_mamba_fusion": CPU_MAMBA_FUSION_MODELS,
    "cpu_mamba_fusion_priority": CPU_MAMBA_FUSION_PRIORITY_MODELS,
    "thesis_mamba_fusion": CPU_MAMBA_FUSION_PRIORITY_MODELS,
    "cuda_extended": CUDA_EXTENDED_MODELS,
    "dml_recommended": DML_RECOMMENDED_MODELS,
    "huge_dataset_priority": HUGE_DATASET_PRIORITY_MODELS,
    "huge_dataset_deferred": HUGE_DATASET_DEFERRED_MODELS,
    "agri_priority": HUGE_DATASET_PRIORITY_MODELS,
    "agri_deferred": HUGE_DATASET_DEFERRED_MODELS,
    "reworked_baselines_13": REWORKED_BASELINE_MODELS_13,
    "weedsgalore_reworked_baselines": REWORKED_BASELINE_MODELS_13,
    "reworked_proposed": REWORKED_PROPOSED_MODELS,
    "weedsgalore_reworked_proposed": REWORKED_PROPOSED_MODELS,
    "reworked_thesis": REWORKED_THESIS_MODELS,
    "weedsgalore_reworked": REWORKED_THESIS_MODELS,
}


def resolve_model_name(model_name: str) -> str:
    return MODEL_ALIASES.get(model_name, model_name)


def get_model(
    model_name: str,
    num_classes: int,
    input_channels: int = 5,
    pretrained: bool = True,
    model_kwargs: dict | None = None,
):
    return build_model(
        model_name,
        num_classes=num_classes,
        input_channels=input_channels,
        pretrained=pretrained,
        model_kwargs=model_kwargs,
    )


def get_model_group(group_name: str = "official_cpu") -> list[str]:
    if group_name not in MODEL_GROUPS:
        raise ValueError(f"Unknown model group '{group_name}'. Available groups: {sorted(MODEL_GROUPS)}")
    return MODEL_GROUPS[group_name]


def describe_model(model_name: str):
    canonical = resolve_model_name(model_name)
    return MODEL_SPECS[canonical]
