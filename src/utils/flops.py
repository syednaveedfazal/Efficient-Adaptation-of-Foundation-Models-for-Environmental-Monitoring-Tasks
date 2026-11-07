import torch
import torch.nn as nn

try:
    from fvcore.nn import FlopCountAnalysis
    HAS_FVCORE = True
except ImportError:
    HAS_FVCORE = False


def count_encoder_flops(tokens_per_block, mlp_tokens_per_block, D: int = 1024, mlp_ratio: float = 4.0) -> float:
    """
    Computes total Vision Transformer encoder inference FLOPs analytically:
    Per block:
      Attention: 2*N*D*(3D) [qkv] + 4*N^2*D [attn matrix & context] + 2*N*D*D [proj]
      MLP: 2 * 2 * N_mlp * D * (mlp_ratio * D) [fc1 & fc2]
    """
    total_flops = 0
    L = len(tokens_per_block)
    for l in range(L):
        N = tokens_per_block[l]
        N_mlp = mlp_tokens_per_block[l]
        # Attention
        attn_flops = (2 * N * D * (3 * D)) + (4 * (N ** 2) * D) + (2 * N * D * D)
        # MLP
        mlp_flops = 4 * N_mlp * D * int(mlp_ratio * D)
        total_flops += attn_flops + mlp_flops
    return float(total_flops / 1e9)


class _EncoderFeaturesWrapper(nn.Module):
    """Wraps a PrithviViT encoder so that FlopCountAnalysis traces
    forward_features() (the full-token segmentation path) instead of
    forward() (the MAE masking path which drops 75% of tokens)."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return self.encoder.forward_features(x)


def get_model_training_gflops(model, adaptation_strategy: str, input_size=(1, 6, 512, 512)):
    """
    Computes both Forward and Backward pass GFLOPs analytically for the model.
    Returns:
        (fwd_gflops, bwd_gflops) as floats.
    """
    model.eval()
    device = next(model.parameters()).device

    if hasattr(model, "get_token_counts"):
        counts = model.get_token_counts()
        attn_c, mlp_c = counts[0], counts[1]
        fwd_encoder = count_encoder_flops(attn_c, mlp_c) if attn_c else 722.36
        fwd_decoder = 5.6  # typical FCN head FLOPs
        fwd_total = fwd_encoder + fwd_decoder
    elif HAS_FVCORE:
        x = torch.randn(*input_size, device=device)
        total_analysis = FlopCountAnalysis(model, x)
        total_analysis.unsupported_ops_warnings(False)
        fwd_total = total_analysis.total() / 1e9

        if hasattr(model, "encoder") and model.encoder is not None:
            encoder_wrapper = _EncoderFeaturesWrapper(model.encoder)
            encoder_analysis = FlopCountAnalysis(encoder_wrapper, x)
            encoder_analysis.unsupported_ops_warnings(False)
            fwd_encoder = encoder_analysis.total() / 1e9
            fwd_decoder = max(0.0, fwd_total - fwd_encoder)
        else:
            fwd_encoder = fwd_total
            fwd_decoder = 0.0
    else:
        fwd_encoder = 722.36
        fwd_decoder = 5.6
        fwd_total = fwd_encoder + fwd_decoder

    # Calculate backward pass GFLOPs analytically
    if adaptation_strategy == "linear_probe":
        # Linear Probing: Encoder is fully frozen. Only decoder requires backward pass.
        # Decoder: 2x forward FLOPs (1x activation gradients, 1x weight gradients).
        bwd_gflops = 2.0 * fwd_decoder
    elif adaptation_strategy in ("lora", "vpt"):
        # LoRA / VPT: Encoder weights frozen, but activations backpropagated
        # to reach adapters (LoRA) or prompt tokens (VPT).
        # Encoder: 1x forward FLOPs (activation gradients only).
        # Decoder: 2x forward FLOPs (activation + weight gradients).
        bwd_gflops = (1.0 * fwd_encoder) + (2.0 * fwd_decoder)
    else:
        # Full Fine-Tuning / Trained from scratch: All parameters trainable.
        # Entire model: 2x forward FLOPs.
        bwd_gflops = 2.0 * fwd_total

    return round(float(fwd_total), 4), round(float(bwd_gflops), 4)
