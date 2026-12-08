"""
Warli Generative AI — Gradio Interface
Runs on Hugging Face Spaces (Gradio SDK, free CPU Basic tier)
"""

import os
import sys
import json
import copy
import time

import numpy as np
import gradio as gr
import tensorflow as tf
from PIL import Image

# ZeroGPU — import spaces and keep the decorator so HF Spaces is happy.
# The decorator is required even on ZeroGPU hardware. TF will run on CPU
# (no CUDA device is present on ZeroGPU containers at startup).
import spaces

# ── scikit-image SSIM (optional, falls back to numpy) ──────────────────────
try:
    from skimage.metrics import structural_similarity as sk_ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False


# ============================================================
# AUTO-DOWNLOAD MODELS FROM HF HUB
# ============================================================

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
HF_REPO_ID = "ghadgem008/warli-genai-models"

MODEL_FILES = {
    "warli_autoencoder.keras":          "warli_autoencoder.keras",
    "encoder/config.json":              "encoder.keras/config.json",
    "encoder/model.weights.h5":         "encoder.keras/model.weights.h5",
    "encoder/metadata.json":            "encoder.keras/metadata.json",
    "decoder/config.json":              "decoder.keras/config.json",
    "decoder/model.weights.h5":         "decoder.keras/model.weights.h5",
    "decoder/metadata.json":            "decoder.keras/metadata.json",
    "transformer/config.json":          "warli_cct_best.keras/config.json",
    "transformer/model.weights.h5":     "warli_cct_best.keras/model.weights.h5",
    "transformer/metadata.json":        "warli_cct_best.keras/metadata.json",
}


def _all_present():
    return all(os.path.exists(os.path.join(MODELS_DIR, v)) for v in MODEL_FILES.values())


def download_models():
    if _all_present():
        print("All model files already present.")
        return
    print("Downloading models from Hugging Face Hub …")
    try:
        from huggingface_hub import hf_hub_download
        import shutil
    except ImportError:
        print("huggingface_hub not installed"); sys.exit(1)

    os.makedirs(MODELS_DIR, exist_ok=True)
    for remote, local_rel in MODEL_FILES.items():
        local_path = os.path.join(MODELS_DIR, local_rel)
        if os.path.exists(local_path):
            continue
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        print(f"  ↓ {remote}")
        cached = hf_hub_download(repo_id=HF_REPO_ID, filename=remote, repo_type="model")
        shutil.copyfile(cached, local_path)
    print("All models downloaded.")


download_models()


# ============================================================
# CUSTOM KERAS LAYERS
# ============================================================

@tf.keras.utils.register_keras_serializable(package="Custom")
class GroupNormalization(tf.keras.layers.Layer):
    def __init__(self, groups=32, axis=-1, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups; self.axis = axis; self.epsilon = epsilon

    def build(self, input_shape):
        dim = input_shape[self.axis]
        self.gamma = self.add_weight("gamma", (dim,), initializer="ones",  trainable=True)
        self.beta  = self.add_weight("beta",  (dim,), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(self, inputs):
        s = tf.shape(inputs); B, H, W, C = s[0], s[1], s[2], s[3]; G = self.groups
        x = tf.reshape(inputs, [B, H, W, G, C // G])
        mean, var = tf.nn.moments(x, axes=[1, 2, 4], keepdims=True)
        x = (x - mean) / tf.sqrt(var + self.epsilon)
        x = tf.reshape(x, [B, H, W, C])
        return x * self.gamma + self.beta

    def get_config(self):
        c = super().get_config(); c.update({"groups": self.groups, "axis": self.axis, "epsilon": self.epsilon}); return c


@tf.keras.utils.register_keras_serializable(package="warli")
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs); self.patch_size = patch_size

    def call(self, images):
        b = tf.shape(images)[0]
        p = tf.image.extract_patches(images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1], padding="VALID")
        return tf.reshape(p, [b, -1, tf.shape(p)[-1]])

    def get_config(self):
        c = super().get_config(); c["patch_size"] = self.patch_size; return c


@tf.keras.utils.register_keras_serializable(package="warli")
class PatchEmbedding(tf.keras.layers.Layer):
    def __init__(self, num_patches, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches; self.embed_dim = embed_dim
        self.projection = tf.keras.layers.Dense(embed_dim)
        self.position_embedding = tf.keras.layers.Embedding(num_patches, embed_dim)

    def build(self, input_shape):
        self.projection.build(input_shape); super().build(input_shape)

    def call(self, patches):
        pos = tf.range(0, self.num_patches, 1)
        return self.projection(patches) + self.position_embedding(pos)

    def get_config(self):
        c = super().get_config(); c.update({"num_patches": self.num_patches, "embed_dim": self.embed_dim}); return c


@tf.keras.utils.register_keras_serializable(package="warli")
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim; self.num_heads = num_heads
        self.mlp_dim = mlp_dim; self.dropout_rate = dropout
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout)
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(mlp_dim, activation=tf.nn.gelu),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
            tf.keras.layers.Dropout(dropout),
        ])

    def call(self, x, training=False):
        a = self.attention(self.norm1(x), self.norm1(x), training=training)
        x = x + self.dropout1(a, training=training)
        return x + self.mlp(self.norm2(x), training=training)

    def build(self, input_shape):
        super().build(input_shape)

    def get_config(self):
        c = super().get_config()
        c.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                  "mlp_dim": self.mlp_dim, "dropout": self.dropout_rate})
        return c


@tf.keras.utils.register_keras_serializable(package="warli")
def patches_to_image(patches):
    batch_size = tf.shape(patches)[0]
    images = tf.reshape(patches, [batch_size, 32, 32, 8, 8, 3])
    images = tf.transpose(images, [0, 1, 3, 2, 4, 5])
    return tf.reshape(images, [batch_size, 256, 256, 3])


# ============================================================
# MODEL LOADING
# ============================================================

def _load_folder(d, custom=None):
    with open(os.path.join(d, "config.json")) as f:
        cfg = json.load(f)
    c = copy.deepcopy(cfg)
    def strip(o):
        if isinstance(o, dict):
            o.pop("quantization_config", None); o.pop("compile_config", None)
            [strip(v) for v in o.values()]
        elif isinstance(o, list):
            [strip(i) for i in o]
    strip(c); c.pop("compile_config", None)
    m = tf.keras.models.model_from_json(json.dumps(c), custom_objects=custom or {})
    m.load_weights(os.path.join(d, "model.weights.h5"))
    return m


print("Loading models …")

AE_PATH       = os.path.join(MODELS_DIR, "warli_autoencoder.keras")
ENC_DIR       = os.path.join(MODELS_DIR, "encoder.keras")
DEC_DIR       = os.path.join(MODELS_DIR, "decoder.keras")
TR_DIR        = os.path.join(MODELS_DIR, "warli_cct_best.keras")

autoencoder   = tf.keras.models.load_model(AE_PATH, compile=False)
print("  AE loaded")

GN = {"GroupNormalization": GroupNormalization}
encoder       = _load_folder(ENC_DIR, GN)
decoder       = _load_folder(DEC_DIR, GN)
print("  VAE loaded")

transformer   = _load_folder(TR_DIR, {
    "PatchExtractor":   PatchExtractor,
    "PatchEmbedding":   PatchEmbedding,
    "TransformerBlock": TransformerBlock,
    "patches_to_image": patches_to_image,
})
print("  Transformer loaded")
print("All models ready ✓")


# ============================================================
# HELPERS
# ============================================================

def preprocess(pil_img):
    img = pil_img.convert("RGB").resize((256, 256))
    return np.expand_dims(np.array(img, dtype=np.float32) / 255.0, 0)

def to_pil(arr):
    arr = np.asarray(arr)
    if arr.ndim == 4: arr = arr[0]
    return Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

def metrics(orig, recon):
    mse  = float(np.mean((orig - recon) ** 2))
    mae  = float(np.mean(np.abs(orig - recon)))
    psnr = 100.0 if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))
    if SKIMAGE_AVAILABLE:
        ssim = float(sk_ssim(orig, recon, channel_axis=-1, data_range=1.0))
    else:
        mx, my = orig.mean(), recon.mean()
        vx, vy = orig.var(),  recon.var()
        cov = ((orig - mx) * (recon - my)).mean()
        c1, c2 = 0.01**2, 0.03**2
        ssim = float(((2*mx*my+c1)*(2*cov+c2))/((mx**2+my**2+c1)*(vx+vy+c2)))
    return mse, mae, psnr, ssim

def quality(psnr):
    if psnr >= 30: return "🟢 Excellent"
    if psnr >= 20: return "🟡 Moderate"
    return "🔴 Low"

def fmt(mse, mae, psnr, ssim, ms):
    return (
        f"**MSE:** {mse:.6f}  |  **MAE:** {mae:.6f}  |  "
        f"**PSNR:** {psnr:.2f} dB  |  **SSIM:** {ssim:.4f}  |  "
        f"**Latency:** {ms:.0f} ms  |  **Quality:** {quality(psnr)}"
    )


# ============================================================
# INFERENCE FUNCTIONS
# ============================================================

@spaces.GPU
def run_autoencoder(pil_img):
    if pil_img is None:
        return None, "Upload an image first."
    x = preprocess(pil_img)
    t0 = time.perf_counter()
    out = autoencoder.predict(x, verbose=0)
    ms = (time.perf_counter() - t0) * 1000
    recon = np.clip(out[0], 0, 1)
    mse, mae, psnr, ssim = metrics(x[0], recon)
    return to_pil(recon), fmt(mse, mae, psnr, ssim, ms)


@spaces.GPU
def run_vae_reconstruct(pil_img):
    if pil_img is None:
        return None, "Upload an image first."
    x = preprocess(pil_img)
    t0 = time.perf_counter()
    mean_logvar = encoder.predict(x, verbose=0)
    C = mean_logvar.shape[-1] // 2
    z_mean, z_log_var = mean_logvar[..., :C], mean_logvar[..., C:]
    z = z_mean + np.exp(0.5 * z_log_var) * np.random.normal(0, 1, z_mean.shape).astype("float32")
    out = decoder.predict(z, verbose=0)
    ms = (time.perf_counter() - t0) * 1000
    recon = np.clip(out[0], 0, 1)
    mse, mae, psnr, ssim = metrics(x[0], recon)
    kl = float(np.mean(-0.5 * (1 + z_log_var - z_mean**2 - np.exp(z_log_var))))
    info = fmt(mse, mae, psnr, ssim, ms) + f"  |  **KL Div:** {kl:.4f}"
    return to_pil(recon), info


@spaces.GPU
def run_vae_generate(pil_img):
    if pil_img is None:
        return None, "Upload a reference image first."
    x = preprocess(pil_img)
    t0 = time.perf_counter()
    mean_logvar = encoder.predict(x, verbose=0)
    C = mean_logvar.shape[-1] // 2
    z_mean, z_log_var = mean_logvar[..., :C], mean_logvar[..., C:]
    z = z_mean + np.exp(0.5 * z_log_var) * np.random.normal(0, 1, z_mean.shape).astype("float32")
    out = decoder.predict(z, verbose=0)
    ms = (time.perf_counter() - t0) * 1000
    return to_pil(np.clip(out[0], 0, 1)), f"✅ Generated in {ms:.0f} ms"


@spaces.GPU
def run_transformer(pil_img):
    if pil_img is None:
        return None, "Upload an image first.", "Upload an image first."
    x = preprocess(pil_img)
    t0 = time.perf_counter()
    out = transformer.predict(x, verbose=0)
    ms = (time.perf_counter() - t0) * 1000

    # feature extraction
    try:
        feat_layer = None
        for name in ["feature_norm", "transformer_output_norm", "final_ln"]:
            try: feat_layer = transformer.get_layer(name); break
            except: pass
        if feat_layer:
            feat_model = tf.keras.Model(inputs=transformer.input, outputs=feat_layer.output)
            token_feats = feat_model.predict(x, verbose=0)
            feat_vec = np.mean(token_feats, axis=1)[0]
        else:
            feat_vec = np.mean(out[0].reshape(-1, out.shape[-1] if out.ndim > 2 else 1), axis=0)
    except Exception:
        feat_vec = np.zeros(256)

    recon = np.clip(out[0], 0, 1)
    mse, mae, psnr, ssim = metrics(x[0], recon)
    metric_str = fmt(mse, mae, psnr, ssim, ms)
    feat_str = (
        f"**Feature vector shape:** {feat_vec.shape}  |  "
        f"**L2 Norm:** {float(np.linalg.norm(feat_vec)):.3f}  |  "
        f"**Mean:** {feat_vec.mean():.4f}  |  "
        f"**Std:** {feat_vec.std():.4f}  |  "
        f"**Sparsity:** {float(np.mean(np.abs(feat_vec) < 1e-3)*100):.1f}%"
    )
    return to_pil(recon), metric_str, feat_str


# ============================================================
# GRADIO UI
# ============================================================

THEME = gr.themes.Base(
    primary_hue="orange",
    secondary_hue="amber",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter"),
)

with gr.Blocks(
    title="Warli Generative AI",
    theme=THEME,
    css="""
    .gradio-container { max-width: 1200px; margin: auto; }
    .hero { background: linear-gradient(120deg,#7A3B1E,#B5651D,#D98A3D);
            padding: 24px 32px; border-radius: 14px; margin-bottom: 20px; }
    .hero h1 { color:#fff; font-size:2rem; margin:0 0 6px; font-weight:800; }
    .hero p  { color:#FFF3E2; font-size:1rem; margin:0; }
    footer { display:none !important; }
    """
) as demo:

    # ── HERO ────────────────────────────────────────────────────────────────
    gr.HTML("""
    <div class="hero">
        <h1>🎨 Warli Generative AI</h1>
        <p>AI-powered Warli tribal art analysis and generation —
           Autoencoder · Variational Autoencoder · Transformer</p>
    </div>
    """)

    gr.Markdown(
        "> Upload any **Warli painting** (JPG / PNG) and explore how each model "
        "compresses, reconstructs, or generates art from it."
    )

    # ── TABS ────────────────────────────────────────────────────────────────
    with gr.Tabs():

        # ── TAB 1 — AUTOENCODER ─────────────────────────────────────────────
        with gr.TabItem("🔄  Autoencoder"):
            gr.Markdown(
                "### Autoencoder Reconstruction\n"
                "A U-Net style convolutional autoencoder with skip connections. "
                "Compresses the image to a 16×16 spatial bottleneck and reconstructs it. "
                "Highest parameter count (~37M) → best reconstruction fidelity."
            )
            with gr.Row():
                ae_input  = gr.Image(label="Upload Warli Image", type="pil", height=300)
                ae_output = gr.Image(label="Reconstruction", type="pil", height=300)
            ae_btn     = gr.Button("▶  Run Autoencoder", variant="primary")
            ae_metrics = gr.Markdown("*Metrics will appear here after running.*")
            ae_btn.click(run_autoencoder, inputs=ae_input, outputs=[ae_output, ae_metrics])

        # ── TAB 2 — VAE ─────────────────────────────────────────────────────
        with gr.TabItem("✨  VAE"):
            gr.Markdown(
                "### Variational Autoencoder\n"
                "A ResNet-style probabilistic VAE with GroupNorm and self-attention at the bottleneck. "
                "Encoder outputs a spatial `[32,32,32]` mean+logvar tensor. "
                "Can **reconstruct** (deterministic) or **generate** (sample new z)."
            )
            with gr.Row():
                vae_input      = gr.Image(label="Upload Warli Image", type="pil", height=300)
                vae_recon_out  = gr.Image(label="Reconstruction", type="pil", height=300)
                vae_gen_out    = gr.Image(label="Generated", type="pil", height=300)

            with gr.Row():
                vae_recon_btn = gr.Button("▶  Reconstruct", variant="primary")
                vae_gen_btn   = gr.Button("🎲  Generate New Art", variant="secondary")

            vae_metrics = gr.Markdown("*Metrics will appear here after running.*")
            vae_gen_info = gr.Markdown("")

            vae_recon_btn.click(run_vae_reconstruct, inputs=vae_input,
                                outputs=[vae_recon_out, vae_metrics])
            vae_gen_btn.click(run_vae_generate, inputs=vae_input,
                              outputs=[vae_gen_out, vae_gen_info])

        # ── TAB 3 — TRANSFORMER ─────────────────────────────────────────────
        with gr.TabItem("🧠  Transformer"):
            gr.Markdown(
                "### Transformer Reconstruction & Feature Extraction\n"
                "A Vision Transformer that splits the image into **1024 patches of 8×8 pixels**, "
                "processes them with 6 self-attention blocks (8 heads, 256-dim), "
                "and reconstructs the image patch-by-patch. "
                "Also extracts a **256-D semantic feature vector** from the `feature_norm` layer."
            )
            with gr.Row():
                tr_input  = gr.Image(label="Upload Warli Image", type="pil", height=300)
                tr_output = gr.Image(label="Reconstruction", type="pil", height=300)
            tr_btn      = gr.Button("▶  Run Transformer", variant="primary")
            tr_metrics  = gr.Markdown("*Metrics will appear here after running.*")
            tr_features = gr.Markdown("*Feature stats will appear here.*")
            tr_btn.click(run_transformer, inputs=tr_input,
                         outputs=[tr_output, tr_metrics, tr_features])

        # ── TAB 4 — ABOUT ───────────────────────────────────────────────────
        with gr.TabItem("ℹ️  About"):
            gr.Markdown("""
## Model Summary

| Model | Params | Input | Output | Special |
|---|---|---|---|---|
| **Autoencoder** | ~37M | 256×256×3 | 256×256×3 | U-Net skip connections |
| **VAE Encoder** | ~3.5M | 256×256×3 | 32×32×32 | ResNet + GroupNorm + Attention |
| **VAE Decoder** | ~3.9M | 32×32×16 | 256×256×3 | ResNet + GroupNorm |
| **Transformer** | ~3.6M | 256×256×3 | 256×256×3 | 1024 patches, 6 blocks, 8 heads |

## Metrics Guide

| Metric | Range | Good value |
|---|---|---|
| MSE | 0 → 1 (lower=better) | < 0.01 |
| MAE | 0 → 1 (lower=better) | < 0.05 |
| PSNR | dB (higher=better) | ≥ 30 dB = Excellent |
| SSIM | -1 → 1 (higher=better) | > 0.85 |
| KL Div | (lower=regular) | 0.1 – 5.0 healthy |

## About Warli Art
Warli is a tribal painting tradition from Maharashtra, India.
It uses simple geometric shapes — circles, triangles, squares —
to depict human figures, nature, and daily life in white on a dark background.

---
*Built with TensorFlow 2.17 · Gradio · Hugging Face Spaces*
            """)

    # ── FOOTER ──────────────────────────────────────────────────────────────
    gr.HTML("""
    <div style="text-align:center;margin-top:20px;color:#6E6A64;font-size:0.8rem;">
        Warli Generative AI &nbsp;·&nbsp; Autoencoder &nbsp;·&nbsp;
        VAE &nbsp;·&nbsp; Transformer &nbsp;·&nbsp; ghadgem008
    </div>
    """)


if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
