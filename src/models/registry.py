"""
src/models/registry.py — Central model registry.

To add a new model, teammates only need to:
  1. Create src/models/<their_model>.py
  2. Import it and add one line to MODEL_REGISTRY below
  3. Set model.name in their config YAML

No changes needed to train.py, module.py, or any shared code.
"""

from src.models.unet import UNet
from src.models.prithvi_seg import PrithviSegmentor
from src.models.prithvi_unet import PrithviUNetSegmentor
from src.models.prithvi_fcn import PrithviFCNSegmentor
from src.models.dinov2_fcn import DinoV2FCNSegmentor
from src.models.prithvi_cls import PrithviClassifier
from src.models.dinov2_cls import DinoV2Classifier
from src.models.cnn import CNNClassifier
from src.models.sata_topolora import PrithviFCNSataTopoLoRASegmentor
from src.models.distill_models import ResNet18FCNSegmentor, PrithviDistilledSegmentor
from src.models.depth_merge import PrithviFirstKSegmentor
from src.models.cts_prithvi import PrithviFCNCTSSegmentor
from src.models.token_reduction.segmentor import PrithviTokenReductionSegmentor

MODEL_REGISTRY: dict = {
    "unet_scratch":        UNet,
    "prithvi_seg_lora_r8": PrithviSegmentor,
    "prithvi_seg_lora_r16":PrithviSegmentor,
    "prithvi_unet_lora_r8":PrithviUNetSegmentor,
    "prithvi_unet_lora_r16":PrithviUNetSegmentor,
    "prithvi_fcn_lora_r8": PrithviFCNSegmentor,
    "prithvi_fcn_lora_r16":PrithviFCNSegmentor,
    "prithvi_fcn_full_ft": PrithviFCNSegmentor,
    "prithvi_fcn_linear_probe": PrithviFCNSegmentor,
    "prithvi_fcn_randomized":   PrithviFCNSegmentor,
    "prithvi_fcn_randomized_lora_r8":      PrithviFCNSegmentor,
    "prithvi_fcn_randomized_lora_r16":     PrithviFCNSegmentor,
    "prithvi_fcn_randomized_full_ft":      PrithviFCNSegmentor,
    "prithvi_fcn_randomized_linear_probe": PrithviFCNSegmentor,
    "prithvi_fcn_randomized_vpt":          PrithviFCNSegmentor,
    "prithvi_fcn_vpt":          PrithviFCNSegmentor,
    "dinov2_fcn_lora_r8":       DinoV2FCNSegmentor,
    "dinov2_fcn_lora_r16":      DinoV2FCNSegmentor,
    "dinov2_fcn_full_ft":       DinoV2FCNSegmentor,
    "dinov2_fcn_linear_probe":  DinoV2FCNSegmentor,
    "dinov2_fcn_vpt":           DinoV2FCNSegmentor,
    # EuroSAT land-cover classification (10 classes)
    "eurosat_prithvi_lora_r8":      PrithviClassifier,
    "eurosat_prithvi_lora_r16":     PrithviClassifier,
    "eurosat_prithvi_full_ft":      PrithviClassifier,
    "eurosat_prithvi_linear_probe": PrithviClassifier,
    "eurosat_prithvi_vpt":          PrithviClassifier,
    "eurosat_dinov2_lora_r8":       DinoV2Classifier,
    "eurosat_dinov2_lora_r16":      DinoV2Classifier,
    "eurosat_dinov2_full_ft":       DinoV2Classifier,
    "eurosat_dinov2_linear_probe":  DinoV2Classifier,
    "eurosat_dinov2_vpt":           DinoV2Classifier,
    # From-scratch CNN baseline (no foundation model)
    "eurosat_cnn_scratch":          CNNClassifier,
    # Unified Multi-Merge SATA + TopoLoRA
    "prithvi_fcn_sata_topolora":          PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_topolora_random":   PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_topolora_cached":   PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_topolora_refresh4": PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_attn_ffn":          PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_attn_ffn_mlerp":    PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_attn_ffn_exp1b":    PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_exp1b_ee":          PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_exp1b_ee_b12_16":   PrithviFCNSataTopoLoRASegmentor,
    "prithvi_fcn_sata_exp1b_ee_b8_12_16": PrithviFCNSataTopoLoRASegmentor,
    # Lightweight CNN & depth-distilled Prithvi students
    "resnet18_fcn_scratch":                  ResNet18FCNSegmentor,
    "resnet18_fcn_distill":                  ResNet18FCNSegmentor,
    "prithvi_fcn_distill_12l":               PrithviDistilledSegmentor,
    "prithvi_fcn_distill_12l_base_lora":     PrithviDistilledSegmentor,
    "prithvi_fcn_distill_12l_base_lora_r32": PrithviDistilledSegmentor,
    "prithvi_fcn_distill_12l_lora_r32":      PrithviDistilledSegmentor,
    # Depth/merge study: first-k truncated Prithvi (+ optional Exp 1B merging), 300M or 100M-TL
    "prithvi_firstk":                        PrithviFirstKSegmentor,
    # Content-aware Token Sharing (CTS, CVPR 2023) competitor
    "prithvi_fcn_cts":                       PrithviFCNCTSSegmentor,
    # 24-block Prithvi + LoRA + any TokenReducer (docs/TOKEN_REDUCER_API.md)
    "prithvi_token_reduction":               PrithviTokenReductionSegmentor,
}


def build_model(cfg: dict):
    """
    Instantiate a model from the 'model' section of a config dict.

    Config shape expected:
        model:
          name:   unet          # key in MODEL_REGISTRY
          params:               # kwargs passed directly to the model __init__
            in_channels: 6
            num_classes: 2
            ...

    Raises:
        KeyError if model.name is not in the registry.
    """
    name = cfg["name"]
    if name not in MODEL_REGISTRY:
        registered = list(MODEL_REGISTRY.keys())
        raise KeyError(
            f"Model '{name}' not found in registry. "
            f"Registered models: {registered}"
        )
    model_cls = MODEL_REGISTRY[name]
    return model_cls(**cfg["params"])