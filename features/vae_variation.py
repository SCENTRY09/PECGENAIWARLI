"""
VAE Variation Generator for Warli Generative AI

This module implements latent space sampling for the trained VAE
to generate diverse Warli-inspired artistic variations from a single input image.

The VAE encoder outputs a spatial latent representation [B, 32, 32, 32] where:
- First 16 channels: z_mean
- Last 16 channels: z_log_var

The decoder accepts sampled latents [B, 32, 32, 16] and produces RGB images [B, 256, 256, 3].
"""
import numpy as np
from typing import List, Tuple, Optional
from PIL import Image


def split_encoder_output(mean_logvar: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split the encoder output into z_mean and z_log_var.
    
    Args:
        mean_logvar: Encoder output of shape [B, H, W, 2*C] where C=16
        
    Returns:
        Tuple of (z_mean, z_log_var), each [B, H, W, C]
    """
    C = mean_logvar.shape[-1] // 2
    z_mean = mean_logvar[..., :C]
    z_log_var = mean_logvar[..., C:]
    return z_mean, z_log_var


def sample_latents(
    z_mean: np.ndarray,
    z_log_var: np.ndarray,
    num_variations: int,
    alpha: float = 1.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Sample multiple latent vectors from the learned distribution.
    
    Args:
        z_mean: Mean of the latent distribution, shape [1, 32, 32, 16]
        z_log_var: Log variance of the latent distribution, shape [1, 32, 32, 16]
        num_variations: Number of variations to generate
        alpha: Variation strength multiplier (0.0 = identical, 1.0 = normal, >1.0 = strong)
        seed: Random seed for reproducibility
        
    Returns:
        Batch of sampled latents, shape [num_variations, 32, 32, 16]
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Clip z_log_var for numerical stability before exponentiation
    z_log_var_clipped = np.clip(z_log_var, -10.0, 10.0)
    
    # Compute standard deviation: std = exp(0.5 * log_var)
    std = np.exp(0.5 * z_log_var_clipped)
    
    # Remove batch dimension for broadcasting
    z_mean_single = z_mean[0]      # [32, 32, 16]
    std_single = std[0]            # [32, 32, 16]
    
    # Sample epsilon ~ N(0, 1) for each variation
    samples = []
    for _ in range(num_variations):
        epsilon = np.random.normal(0, 1, z_mean_single.shape).astype(np.float32)
        # Reparameterization: z = mean + alpha * std * epsilon
        z = z_mean_single + alpha * std_single * epsilon
        samples.append(z)
    
    # Stack into batch: [num_variations, 32, 32, 16]
    return np.stack(samples, axis=0)


def generate_variations(
    encoder,
    decoder,
    image: np.ndarray,
    num_variations: int,
    alpha: float = 1.0,
    seed: Optional[int] = None
) -> List[Image.Image]:
    """
    Generate diverse Warli artwork variations from a single input image.
    
    This function:
    1. Encodes the input image to obtain the latent distribution parameters
    2. Samples multiple latent vectors with controlled variation strength
    3. Decodes each sampled latent to produce a novel artwork
    
    Args:
        encoder: Loaded VAE encoder model
        decoder: Loaded VAE decoder model
        image: Preprocessed input image, shape [1, 256, 256, 3], float32, range [0, 1]
        num_variations: Number of variations to generate (1-8 recommended)
        alpha: Variation strength:
               - 0.0: No variation (all outputs identical)
               - 0.3: Low variation (subtle changes)
               - 0.7: Moderate variation (balanced diversity)
               - 1.0: Normal variation (standard sampling)
               - 1.5+: Strong variation (high diversity, may reduce quality)
        seed: Optional random seed for reproducibility
        
    Returns:
        List of PIL Images (RGB, 256×256, uint8) ready for display/download
    """
    # 1. Encode the input image
    mean_logvar = encoder.predict(image, verbose=0)  # [1, 32, 32, 32]
    z_mean, z_log_var = split_encoder_output(mean_logvar)
    
    # 2. Sample latent vectors
    z_samples = sample_latents(z_mean, z_log_var, num_variations, alpha, seed)  # [N, 32, 32, 16]
    
    # 3. Decode all samples in a single batch
    outputs = decoder.predict(z_samples, verbose=0)  # [N, 256, 256, 3]
    
    # 4. Post-process outputs
    # The decoder has linear activation, training used [0, 1] range
    # Clip to valid range
    outputs_clipped = np.clip(outputs, 0.0, 1.0)
    
    # 5. Convert to uint8 PIL Images
    pil_images = []
    for i in range(num_variations):
        arr_uint8 = (outputs_clipped[i] * 255).astype(np.uint8)
        pil_images.append(Image.fromarray(arr_uint8, mode='RGB'))
    
    return pil_images


def generate_prior_samples(
    decoder,
    num_samples: int = 4,
    seed: Optional[int] = None
) -> List[Image.Image]:
    """
    Generate samples from the prior distribution N(0, I).
    
    ⚠️ EXPERIMENTAL: This function samples directly from a standard normal
    prior without reference to any input image. The VAE's learned posterior
    may not match N(0, I) exactly, so results may be lower quality or exhibit
    artifacts compared to variations generated from an encoded image.
    
    Use `generate_variations()` for production-quality outputs.
    
    Args:
        decoder: Loaded VAE decoder model
        num_samples: Number of samples to generate
        seed: Optional random seed
        
    Returns:
        List of PIL Images (RGB, 256×256, uint8)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Sample z ~ N(0, 1) with the expected spatial shape
    z_samples = np.random.normal(0, 1, (num_samples, 32, 32, 16)).astype(np.float32)
    
    # Decode
    outputs = decoder.predict(z_samples, verbose=0)
    outputs_clipped = np.clip(outputs, 0.0, 1.0)
    
    # Convert to PIL Images
    pil_images = []
    for i in range(num_samples):
        arr_uint8 = (outputs_clipped[i] * 255).astype(np.uint8)
        pil_images.append(Image.fromarray(arr_uint8, mode='RGB'))
    
    return pil_images
