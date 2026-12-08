# AI Variation Generator — VAE-Based Feature

## Overview

The AI Variation Generator creates diverse Warli-inspired artistic variations from a single uploaded image using the trained Variational Autoencoder (VAE). This feature leverages latent space sampling to produce semantically related but visually distinct outputs.

## How It Works

The variation generator uses a three-step process:

1. **Encode**: The input image is encoded into a probabilistic latent space with shape `[1, 32, 32, 16]`. Each spatial location has a mean (`z_mean`) and log-variance (`z_log_var`) representing the learned distribution.

2. **Sample**: Multiple latent vectors are sampled using the reparameterization trick:
   ```
   z = z_mean + alpha × exp(0.5 × z_log_var) × ε
   ```
   where `ε ~ N(0, 1)` is random Gaussian noise and `alpha` controls variation strength.

3. **Decode**: Each sampled latent vector is independently decoded into a 256×256×3 RGB image, producing diverse but stylistically related outputs.

## Variation Strength (`alpha`)

The `alpha` parameter controls the degree of variation:

- **Low (0.3)**: Subtle changes, high similarity to input
- **Moderate (0.7)**: Balanced diversity and fidelity
- **Normal (1.0)**: Standard sampling from the learned distribution
- **Strong (1.5)**: High diversity, potential quality loss

**Note**: This is **not** pure prior sampling (which would use `z ~ N(0, 1)` without encoding). Variations are anchored to the input image's latent distribution, ensuring outputs remain stylistically related.

## Usage

1. Navigate to the **"🎲 AI Variation Generator"** tab in the Streamlit app
2. Upload a Warli artwork image
3. Select the number of variations (2, 4, 6, or 8)
4. Choose the variation strength
5. Click **"Generate Variations"**
6. Download individual images or all as a ZIP file

## Technical Details

### Model Architecture
- **Encoder**: Input 256×256×3 → Output 32×32×32 (concatenated mean + log-variance)
- **Decoder**: Input 32×32×16 → Output 256×256×3 (linear activation, [0, 1] range)
- **Latent Space**: Spatial representation (not a flat vector), enabling spatially-aware generation

### Implementation
- Module: `features/vae_variation.py`
- Functions:
  - `split_encoder_output(mean_logvar)`: Splits encoder output into z_mean and z_log_var
  - `sample_latents(z_mean, z_log_var, num_variations, alpha, seed)`: Samples latent vectors
  - `generate_variations(encoder, decoder, image, num_variations, alpha, seed)`: End-to-end generation
  - `generate_prior_samples(decoder, num_samples, seed)`: Experimental pure prior sampling

### Numerical Stability
- Log-variance is clipped to [-10, 10] before exponentiation to prevent overflow
- Output is clipped to [0, 1] after decoding to match training range

## Known Limitations

1. **Not true artistic generation**: The VAE was trained on a small dataset (~97 images) for reconstruction, not generation. Variations are interpolations/perturbations of the learned distribution, not novel artistic creations.

2. **Quality-diversity tradeoff**: Higher variation strength (`alpha > 1.5`) increases diversity but may produce artifacts or reduce visual quality.

3. **Spatial latent space**: The 32×32×16 spatial representation differs from traditional VAEs with flat latent vectors. This preserves spatial structure but may limit the range of valid variations.

4. **No cultural authenticity**: This tool produces algorithmic variations based on learned pixel-level patterns. It does not understand or preserve the cultural, symbolic, or narrative meanings of Warli art.

5. **Small training set**: The model learned from ~97 Warli training images. Variations are constrained by this limited exposure and may not capture the full diversity of authentic Warli traditions.

6. **Prior sampling not recommended**: The experimental `generate_prior_samples()` function samples from N(0, 1) without an input reference. The VAE's learned posterior may not match this prior exactly, often producing lower-quality or unrealistic outputs.

## Testing

Run the test suite to verify functionality:

```bash
python test_vae_variation.py
```

Tests cover:
- Encoder/decoder I/O shapes
- Latent sampling correctness
- Variation diversity (non-identical outputs)
- Alpha=0 sanity check (identical outputs)
- Alpha scaling (higher alpha → higher variance)
- Output format (uint8, [0, 255])
- Backward compatibility with existing VAE reconstruction

## Performance

- **Inference time**: ~100-300 ms per variation on CPU (Intel/AMD x64)
- **Batch processing**: All variations decoded in a single forward pass for efficiency
- **Memory**: ~500 MB peak GPU/CPU memory for 8 variations

## Dependencies

No new dependencies required. Uses the existing project stack:
- TensorFlow 2.17+
- NumPy 1.26+
- Pillow (PIL)
- Streamlit 1.40+

## Disclaimer

**This tool is for experimentation and exploration only.** It does not:
- Claim artistic authenticity or cultural validity
- Preserve the symbolic meaning of Warli art motifs
- Replace human artists or cultural practitioners
- Generate novel artistic styles or compositions

Warli art is a living cultural tradition with deep symbolic and narrative significance. This tool operates purely at the pixel level and has no understanding of these meanings.
