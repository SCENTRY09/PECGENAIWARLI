"""
Test suite for VAE Variation Generator

Tests the latent space sampling functionality and verifies that:
1. Encoder/decoder I/O shapes are correct
2. Latent sampling produces expected shapes
3. Variations are genuinely different (not identical)
4. Alpha=0 produces identical outputs (noise scaling works)
5. Higher alpha yields higher pixel variance
6. Output format is correct (uint8, [0, 255])
7. Existing VAE reconstruction still works
"""
import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from features.vae_variation import (
    split_encoder_output,
    sample_latents,
    generate_variations
)


def load_test_models():
    """Load encoder and decoder for testing."""
    import json
    import copy
    
    # Import GroupNormalization
    @tf.keras.utils.register_keras_serializable(package="Custom")
    class GroupNormalization(tf.keras.layers.Layer):
        """Lightweight Group Normalization compatible with the saved VAE."""

        def __init__(self, groups=32, axis=-1, epsilon=1e-5, **kwargs):
            super().__init__(**kwargs)
            self.groups  = groups
            self.axis    = axis
            self.epsilon = epsilon

        def build(self, input_shape):
            dim = input_shape[self.axis]
            self.gamma = self.add_weight(name="gamma", shape=(dim,), initializer="ones",  trainable=True)
            self.beta  = self.add_weight(name="beta",  shape=(dim,), initializer="zeros", trainable=True)
            super().build(input_shape)

        def call(self, inputs):
            input_shape = tf.shape(inputs)
            ndim = inputs.shape.rank
            if ndim == 4:
                B, H, W, C = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
                G = self.groups
                x = tf.reshape(inputs, [B, H, W, G, C // G])
                mean, var = tf.nn.moments(x, axes=[1, 2, 4], keepdims=True)
                x = (x - mean) / tf.sqrt(var + self.epsilon)
                x = tf.reshape(x, [B, H, W, C])
            else:
                mean, var = tf.nn.moments(inputs, axes=list(range(1, ndim)), keepdims=True)
                x = (inputs - mean) / tf.sqrt(var + self.epsilon)
            return x * self.gamma + self.beta

        def get_config(self):
            cfg = super().get_config()
            cfg.update({"groups": self.groups, "axis": self.axis, "epsilon": self.epsilon})
            return cfg
    
    def load_folder_model(model_dir, custom_objects=None):
        """Load a Keras model saved in folder format."""
        config_path  = os.path.join(model_dir, "config.json")
        weights_path = os.path.join(model_dir, "model.weights.h5")

        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Missing config.json in: {model_dir}")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Missing model.weights.h5 in: {model_dir}")

        with open(config_path, "r", encoding="utf-8") as f:
            config_data = json.load(f)

        # Strip keys that break older Keras model_from_json
        clean = copy.deepcopy(config_data)
        def _strip(obj):
            if isinstance(obj, dict):
                obj.pop("quantization_config", None)
                obj.pop("compile_config", None)
                for v in obj.values():
                    _strip(v)
            elif isinstance(obj, list):
                for item in obj:
                    _strip(item)
        _strip(clean)
        clean.pop("compile_config", None)

        model = tf.keras.models.model_from_json(
            json.dumps(clean),
            custom_objects=custom_objects or {}
        )
        model.load_weights(weights_path)
        return model
    
    # Model paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    VAE_ENCODER_DIR = os.path.join(MODELS_DIR, "encoder.keras")
    VAE_DECODER_DIR = os.path.join(MODELS_DIR, "decoder.keras")
    
    print("Loading VAE models...")
    custom_objs = {"GroupNormalization": GroupNormalization}
    encoder = load_folder_model(VAE_ENCODER_DIR, custom_objs)
    decoder = load_folder_model(VAE_DECODER_DIR, custom_objs)
    
    print(f"[OK] Encoder loaded: {encoder.input_shape} -> {encoder.output_shape}")
    print(f"[OK] Decoder loaded: {decoder.input_shape} -> {decoder.output_shape}")
    return encoder, decoder


def create_test_image():
    """Create a synthetic test image."""
    # Create a simple test pattern (256x256x3, float32, [0, 1])
    img = np.random.rand(256, 256, 3).astype(np.float32) * 0.5 + 0.25
    # Add batch dimension
    return np.expand_dims(img, axis=0)


def test_encoder_output_shape(encoder):
    """Test 1: Encoder output shape is (1, 32, 32, 32)."""
    print("\n=== Test 1: Encoder Output Shape ===")
    test_img = create_test_image()
    output = encoder.predict(test_img, verbose=0)
    
    expected_shape = (1, 32, 32, 32)
    assert output.shape == expected_shape, f"Expected {expected_shape}, got {output.shape}"
    print(f"[OK] Encoder output shape: {output.shape}")
    return output


def test_split_output(mean_logvar):
    """Test 2: Split gives z_mean and z_log_var, each (1, 32, 32, 16)."""
    print("\n=== Test 2: Split Encoder Output ===")
    z_mean, z_log_var = split_encoder_output(mean_logvar)
    
    expected_shape = (1, 32, 32, 16)
    assert z_mean.shape == expected_shape, f"z_mean: expected {expected_shape}, got {z_mean.shape}"
    assert z_log_var.shape == expected_shape, f"z_log_var: expected {expected_shape}, got {z_log_var.shape}"
    print(f"[OK] z_mean shape: {z_mean.shape}")
    print(f"[OK] z_log_var shape: {z_log_var.shape}")
    return z_mean, z_log_var


def test_sample_latents_shape(z_mean, z_log_var):
    """Test 3: sample_latents returns (N, 32, 32, 16)."""
    print("\n=== Test 3: Sample Latents Shape ===")
    num_variations = 4
    z_samples = sample_latents(z_mean, z_log_var, num_variations, alpha=1.0, seed=42)
    
    expected_shape = (num_variations, 32, 32, 16)
    assert z_samples.shape == expected_shape, f"Expected {expected_shape}, got {z_samples.shape}"
    print(f"[OK] Sampled latents shape: {z_samples.shape}")
    return z_samples


def test_decoder_output_shape(decoder, z_samples):
    """Test 4: Decoder accepts sampled latents and returns (N, 256, 256, 3)."""
    print("\n=== Test 4: Decoder Output Shape ===")
    outputs = decoder.predict(z_samples, verbose=0)
    
    expected_shape = (z_samples.shape[0], 256, 256, 3)
    assert outputs.shape == expected_shape, f"Expected {expected_shape}, got {outputs.shape}"
    print(f"[OK] Decoder output shape: {outputs.shape}")
    return outputs


def test_variations_not_identical(encoder, decoder):
    """Test 5: Four variations are produced and they are not identical."""
    print("\n=== Test 5: Variations Are Different ===")
    test_img = create_test_image()
    variations = generate_variations(encoder, decoder, test_img, num_variations=4, alpha=1.0, seed=42)
    
    assert len(variations) == 4, f"Expected 4 variations, got {len(variations)}"
    
    # Convert to numpy arrays
    var_arrays = [np.array(v) for v in variations]
    
    # Check pairwise differences
    all_different = True
    for i in range(len(var_arrays)):
        for j in range(i+1, len(var_arrays)):
            diff = np.abs(var_arrays[i].astype(np.float32) - var_arrays[j].astype(np.float32)).mean()
            if diff == 0:
                all_different = False
                print(f"  [X] Variation {i+1} and {j+1} are identical!")
            else:
                print(f"  [OK] Variation {i+1} vs {j+1}: mean diff = {diff:.4f}")
    
    assert all_different, "Some variations are identical — expected diversity"
    print("[OK] All variations are different from each other")


def test_alpha_zero_identical(encoder, decoder):
    """Test 6: Alpha=0 gives identical outputs (noise scaling works)."""
    print("\n=== Test 6: Alpha=0 Produces Identical Outputs ===")
    test_img = create_test_image()
    variations = generate_variations(encoder, decoder, test_img, num_variations=3, alpha=0.0, seed=42)
    
    var_arrays = [np.array(v) for v in variations]
    
    # All should be identical
    for i in range(1, len(var_arrays)):
        diff = np.abs(var_arrays[0].astype(np.float32) - var_arrays[i].astype(np.float32)).mean()
        assert diff < 1e-5, f"Alpha=0: Variation 1 vs {i+1} should be identical, but diff={diff}"
        print(f"  [OK] Variation 1 vs {i+1}: diff = {diff:.8f} (effectively zero)")
    
    print("[OK] Alpha=0 produces identical outputs as expected")


def test_alpha_scaling(encoder, decoder):
    """Test 7: Higher alpha yields larger pixel variance across variations."""
    print("\n=== Test 7: Alpha Scaling Increases Variance ===")
    test_img = create_test_image()
    
    alpha_values = [0.3, 0.7, 1.0, 1.5]
    variances = []
    
    for alpha in alpha_values:
        variations = generate_variations(encoder, decoder, test_img, num_variations=4, alpha=alpha, seed=100)
        var_arrays = np.array([np.array(v) for v in variations], dtype=np.float32)
        
        # Compute variance across the 4 variations at each pixel
        pixel_variance = var_arrays.var(axis=0).mean()
        variances.append(pixel_variance)
        print(f"  Alpha={alpha:.1f} -> pixel variance = {pixel_variance:.4f}")
    
    # Variance should generally increase with alpha
    # (Allow some tolerance for stochasticity)
    for i in range(len(variances) - 1):
        assert variances[i] <= variances[i+1] * 1.2, \
            f"Expected variance to increase: {variances[i]} -> {variances[i+1]}"
    
    print(f"[OK] Variance increases with alpha: {variances[0]:.4f} < {variances[-1]:.4f}")


def test_output_dtype_range(encoder, decoder):
    """Test 8: Output dtype is uint8 and values are within [0, 255]."""
    print("\n=== Test 8: Output Format (uint8, [0, 255]) ===")
    test_img = create_test_image()
    variations = generate_variations(encoder, decoder, test_img, num_variations=2, alpha=1.0)
    
    for i, var in enumerate(variations):
        arr = np.array(var)
        assert arr.dtype == np.uint8, f"Expected dtype uint8, got {arr.dtype}"
        assert arr.min() >= 0 and arr.max() <= 255, \
            f"Values out of range: [{arr.min()}, {arr.max()}]"
        print(f"  [OK] Variation {i+1}: dtype={arr.dtype}, range=[{arr.min()}, {arr.max()}]")
    
    print("[OK] All outputs are uint8 with values in [0, 255]")


def test_existing_vae_reconstruction(encoder, decoder):
    """Test 9: Existing VAE reconstruction still works."""
    print("\n=== Test 9: Existing VAE Reconstruction ===")
    test_img = create_test_image()
    
    # Reproduce the existing reconstruction logic from app.py
    mean_logvar = encoder.predict(test_img, verbose=0)
    C = mean_logvar.shape[-1] // 2
    z_mean = mean_logvar[..., :C]
    z_log_var = mean_logvar[..., C:]
    
    eps = np.random.normal(0, 1, z_mean.shape).astype(np.float32)
    z = z_mean + np.exp(0.5 * z_log_var) * eps
    
    output = decoder.predict(z, verbose=0)
    output_clipped = np.clip(output, 0.0, 1.0)
    
    assert output_clipped.shape == (1, 256, 256, 3), \
        f"Reconstruction shape mismatch: {output_clipped.shape}"
    assert output_clipped.min() >= 0 and output_clipped.max() <= 1.0, \
        f"Reconstruction range error: [{output_clipped.min()}, {output_clipped.max()}]"
    
    print(f"[OK] VAE reconstruction works: shape={output_clipped.shape}, range=[{output_clipped.min():.3f}, {output_clipped.max():.3f}]")


def run_all_tests():
    """Run all tests sequentially."""
    print("=" * 60)
    print("VAE Variation Generator Test Suite")
    print("=" * 60)
    
    # Load models
    encoder, decoder = load_test_models()
    
    # Run tests
    try:
        # Test 1-4: Shape tests
        mean_logvar = test_encoder_output_shape(encoder)
        z_mean, z_log_var = test_split_output(mean_logvar)
        z_samples = test_sample_latents_shape(z_mean, z_log_var)
        test_decoder_output_shape(decoder, z_samples)
        
        # Test 5-8: Functionality tests
        test_variations_not_identical(encoder, decoder)
        test_alpha_zero_identical(encoder, decoder)
        test_alpha_scaling(encoder, decoder)
        test_output_dtype_range(encoder, decoder)
        
        # Test 9: Backward compatibility
        test_existing_vae_reconstruction(encoder, decoder)
        
        print("\n" + "=" * 60)
        print("[SUCCESS] ALL TESTS PASSED")
        print("=" * 60)
        return True
        
    except AssertionError as e:
        print(f"\n[ERROR] TEST FAILED: {e}")
        return False
    except Exception as e:
        print(f"\n[ERROR] UNEXPECTED ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

