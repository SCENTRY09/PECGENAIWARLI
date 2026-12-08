import os
import io
import json
import copy
import time
import zipfile
from datetime import datetime
from dataclasses import asdict

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

from PIL import Image

matplotlib.use("Agg")   # non-interactive backend — safe for Streamlit servers

# ============================================================
# AUTO-DOWNLOAD MODELS FROM HUGGING FACE HUB
# (runs only when model files are missing — skipped locally)
# ============================================================
try:
    from app.download_models import all_models_present, download_all
except ImportError:
    from download_models import all_models_present, download_all

if not all_models_present():
    with st.spinner("Downloading models from Hugging Face Hub (first run only)…"):
        download_all()

try:
    from skimage.metrics import structural_similarity as sk_ssim
    SKIMAGE_AVAILABLE = True
except Exception:
    SKIMAGE_AVAILABLE = False


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Warli Generative AI",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# PROFESSIONAL DASHBOARD THEME
# ============================================================

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root {
    --bg-canvas: #0F1013;
    --bg-surface: #181A20;
    --bg-surface-2: #1F222A;
    --bg-card: #1C1F27;
    --border-soft: #2B2F3A;
    --text-primary: #F3EFE8;
    --text-muted: #9A968F;
    --text-faint: #6E6A64;
    --accent: #E08D3C;
    --accent-strong: #B5651D;
    --accent-soft: rgba(224, 141, 60, 0.14);
    --good: #3FC57A;
    --warn: #E0B23C;
    --bad: #E0593C;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

[data-testid="stAppViewContainer"] { background: var(--bg-canvas); }
[data-testid="stHeader"] { background: rgba(15, 16, 19, 0.0); }
[data-testid="stAppViewContainer"] .main .block-container {
    padding-top: 1.6rem;
    max-width: 1300px;
}
h1, h2, h3, h4, h5, h6 { color: var(--text-primary) !important; }
p, span, label, div { color: var(--text-primary); }
[data-testid="stCaptionContainer"], .stCaption, small { color: var(--text-muted) !important; }

section[data-testid="stSidebar"] {
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border-soft);
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }
section[data-testid="stSidebar"] .stCaption,
section[data-testid="stSidebar"] small { color: var(--text-muted) !important; }
section[data-testid="stSidebar"] hr { border-color: var(--border-soft); }

.sb-brand {
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.2rem 0 1rem 0; margin-bottom: 0.4rem;
    border-bottom: 1px solid var(--border-soft);
}
.sb-brand .sb-logo {
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, var(--accent-strong), var(--accent));
    display: flex; align-items: center; justify-content: center; font-size: 1.2rem;
}
.sb-brand .sb-title { font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.02rem; line-height: 1.1; }
.sb-brand .sb-subtitle { font-size: 0.72rem; color: var(--text-muted) !important; letter-spacing: 0.03em; }

.sb-section-label {
    font-size: 0.7rem; text-transform: uppercase; letter-spacing: 0.08em;
    color: var(--text-faint) !important; font-weight: 700; margin: 1.1rem 0 0.5rem 0;
}
.sb-nav-item {
    display: flex; align-items: center; gap: 0.55rem;
    padding: 0.5rem 0.65rem; border-radius: 9px; margin-bottom: 0.3rem;
    font-size: 0.87rem; font-weight: 500;
    background: var(--bg-surface-2); border: 1px solid transparent;
}
.sb-nav-item .sb-icon { font-size: 0.95rem; }
.sb-status-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 0.42rem 0.65rem; border-radius: 9px; margin-bottom: 0.3rem;
    background: var(--bg-surface-2); font-size: 0.83rem;
}
.sb-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 0.45rem; }
.sb-dot-good { background: var(--good); box-shadow: 0 0 6px var(--good); }
.sb-dot-bad  { background: var(--bad);  box-shadow: 0 0 6px var(--bad); }
.sb-stat-box {
    background: var(--bg-surface-2); border: 1px solid var(--border-soft);
    border-radius: 10px; padding: 0.6rem 0.7rem; text-align: center;
}
.sb-stat-box .sb-stat-value { font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.15rem; color: var(--accent); }
.sb-stat-box .sb-stat-label { font-size: 0.66rem; color: var(--text-muted) !important; text-transform: uppercase; letter-spacing: 0.04em; }

section[data-testid="stSidebar"] div.stButton > button {
    width: 100%; background: transparent; border: 1px solid var(--border-soft);
    color: var(--text-primary) !important; font-weight: 500; font-size: 0.85rem; border-radius: 9px;
}
section[data-testid="stSidebar"] div.stButton > button:hover {
    border-color: var(--accent); color: var(--accent) !important;
    background: var(--accent-soft); transform: none; box-shadow: none;
}

.warli-hero {
    background: linear-gradient(120deg, #7A3B1E 0%, #B5651D 55%, #D98A3D 100%);
    padding: 2rem 2.3rem; border-radius: 16px; color: #FFF8EE;
    margin-bottom: 1.5rem; box-shadow: 0 10px 28px rgba(0,0,0,0.35);
    border: 1px solid rgba(255,255,255,0.08);
}
.warli-hero h1 {
    font-family: 'Poppins', sans-serif; font-weight: 800; font-size: 2.05rem;
    margin: 0 0 0.35rem 0; color: #FFFFFF !important;
}
.warli-hero p { font-size: 0.98rem; opacity: 0.95; margin: 0; color: #FFF3E2 !important; }
.warli-badge-row { margin-top: 1rem; }
.warli-badge {
    display: inline-block; background: rgba(0,0,0,0.18);
    border: 1px solid rgba(255,255,255,0.3); border-radius: 999px;
    padding: 0.32rem 0.9rem; font-size: 0.8rem; margin-right: 0.5rem;
    margin-top: 0.35rem; font-weight: 600; color: #FFF8EE !important;
}

.metric-card {
    background: var(--bg-card); border: 1px solid var(--border-soft);
    border-left: 4px solid var(--accent); border-radius: 12px;
    padding: 0.9rem 1.05rem; box-shadow: 0 3px 12px rgba(0,0,0,0.25);
    margin-bottom: 0.6rem; height: 100%;
}
.metric-card .metric-label {
    font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.05em;
    color: var(--text-muted) !important; font-weight: 700; margin-bottom: 0.2rem;
}
.metric-card .metric-value {
    font-family: 'Poppins', sans-serif; font-size: 1.5rem;
    font-weight: 700; color: var(--text-primary) !important; line-height: 1.15;
}
.metric-card .metric-sub { font-size: 0.74rem; color: var(--text-faint) !important; margin-top: 0.15rem; }

.section-title {
    font-family: 'Poppins', sans-serif; font-weight: 700; font-size: 1.05rem;
    color: var(--accent) !important; border-bottom: 1px solid var(--border-soft);
    padding-bottom: 0.4rem; margin: 1rem 0 0.8rem 0;
}
.status-pill {
    display: inline-block; padding: 0.28rem 0.85rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 700; border: 1px solid transparent;
}
.status-good { background: rgba(63,197,122,0.14); color: var(--good) !important; border-color: rgba(63,197,122,0.35); }
.status-warn { background: rgba(224,178,60,0.14); color: var(--warn) !important; border-color: rgba(224,178,60,0.35); }
.status-bad  { background: rgba(224,89,60,0.14);  color: var(--bad)  !important; border-color: rgba(224,89,60,0.35); }

div.stButton > button {
    background: linear-gradient(120deg, #B5651D, #E08D3C);
    color: #FFF8EE !important; border: none; border-radius: 10px;
    padding: 0.6rem 1.15rem; font-weight: 700; letter-spacing: 0.01em;
    transition: all 0.15s ease-in-out; box-shadow: 0 4px 12px rgba(181,101,29,0.25);
}
div.stButton > button:hover {
    transform: translateY(-1px); box-shadow: 0 8px 18px rgba(181,101,29,0.4);
    color: #FFFFFF !important;
}

div.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: var(--bg-surface); padding: 6px;
    border-radius: 12px; border: 1px solid var(--border-soft);
}
div.stTabs [data-baseweb="tab"] {
    height: 42px; border-radius: 8px;
    color: var(--text-muted) !important; font-weight: 600; font-size: 0.9rem; background: transparent;
}
div.stTabs [aria-selected="true"] { background: var(--accent-soft) !important; color: var(--accent) !important; }
div.stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent) !important; }
div.stTabs [data-baseweb="tab-panel"] { padding-top: 1.2rem; }

[data-testid="stFileUploaderDropzone"] {
    background: var(--bg-surface) !important;
    border: 1.5px dashed var(--border-soft) !important;
    border-radius: 12px !important;
}
.stDataFrame, [data-testid="stDataFrame"] {
    border: 1px solid var(--border-soft); border-radius: 10px; overflow: hidden;
}
hr { border-color: var(--border-soft) !important; }
[data-testid="stAlert"] { border-radius: 10px; }
div[data-baseweb="slider"] div[role="slider"] { background-color: var(--accent) !important; }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# PATHS
# ============================================================

BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# Autoencoder  → single .keras file
AUTOENCODER_PATH = os.path.join(MODELS_DIR, "warli_autoencoder.keras")

# VAE          → folder packages (config.json + model.weights.h5)
VAE_ENCODER_DIR  = os.path.join(MODELS_DIR, "encoder.keras")
VAE_DECODER_DIR  = os.path.join(MODELS_DIR, "decoder.keras")

# Transformer  → folder package
TRANSFORMER_DIR  = os.path.join(MODELS_DIR, "warli_cct_best.keras")


# ============================================================
# CUSTOM LAYER: GroupNormalization  (needed for VAE)
# ============================================================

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
        # reshape → [B, H, W, G, C//G]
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


# ============================================================
# CUSTOM LAYERS: Transformer
# ============================================================

@tf.keras.utils.register_keras_serializable(package="warli")
class PatchExtractor(tf.keras.layers.Layer):
    def __init__(self, patch_size, **kwargs):
        super().__init__(**kwargs)
        self.patch_size = patch_size

    def call(self, images):
        batch_size = tf.shape(images)[0]
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, self.patch_size, self.patch_size, 1],
            strides=[1, self.patch_size, self.patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = tf.shape(patches)[-1]
        return tf.reshape(patches, [batch_size, -1, patch_dims])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"patch_size": self.patch_size})
        return cfg


@tf.keras.utils.register_keras_serializable(package="warli")
class PatchEmbedding(tf.keras.layers.Layer):
    def __init__(self, num_patches, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.embed_dim   = embed_dim
        self.projection  = tf.keras.layers.Dense(embed_dim)
        self.position_embedding = tf.keras.layers.Embedding(
            input_dim=num_patches, output_dim=embed_dim
        )

    def build(self, input_shape):
        # Trigger sub-layer builds explicitly to suppress Keras warnings
        self.projection.build(input_shape)
        super().build(input_shape)

    def call(self, patches):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return self.projection(patches) + self.position_embedding(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"num_patches": self.num_patches, "embed_dim": self.embed_dim})
        return cfg


@tf.keras.utils.register_keras_serializable(package="warli")
class TransformerBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, mlp_dim, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.embed_dim    = embed_dim
        self.num_heads    = num_heads
        self.mlp_dim      = mlp_dim
        self.dropout_rate = dropout
        self.norm1     = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=embed_dim // num_heads, dropout=dropout
        )
        self.dropout1  = tf.keras.layers.Dropout(dropout)
        self.norm2     = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.mlp = tf.keras.Sequential([
            tf.keras.layers.Dense(mlp_dim, activation=tf.nn.gelu),
            tf.keras.layers.Dropout(dropout),
            tf.keras.layers.Dense(embed_dim),
            tf.keras.layers.Dropout(dropout),
        ])

    def call(self, x, training=False):
        attn = self.attention(self.norm1(x), self.norm1(x), training=training)
        x = x + self.dropout1(attn, training=training)
        return x + self.mlp(self.norm2(x), training=training)

    def build(self, input_shape):
        super().build(input_shape)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({
            "embed_dim": self.embed_dim, "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim, "dropout": self.dropout_rate,
        })
        return cfg


# patches_to_image: registered as a serializable function so the
# Transformer's Lambda layer can be restored from config.json
# Input:  [B, num_patches, patch_size*patch_size*C]  (1024 patches, patch_size=8, C=3  → 192)
# Output: [B, 256, 256, 3]
@tf.keras.utils.register_keras_serializable(package="warli")
def patches_to_image(patches):
    batch_size         = tf.shape(patches)[0]
    num_patches_side   = 32          # 32 × 32 = 1024 patches
    patch_size         = 8
    channels           = 3
    images = tf.reshape(patches, [batch_size, num_patches_side, num_patches_side,
                                  patch_size, patch_size, channels])
    images = tf.transpose(images, [0, 1, 3, 2, 4, 5])
    images = tf.reshape(images, [batch_size, 256, 256, channels])
    return images


# ============================================================
# FOLDER-BASED MODEL LOADER  (config.json + model.weights.h5)
# ============================================================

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


# ============================================================
# MODEL LOADERS (cached)
# ============================================================

@st.cache_resource
def load_autoencoder():
    """Single .keras file — no custom layers needed."""
    if not os.path.exists(AUTOENCODER_PATH):
        raise FileNotFoundError(f"Missing: {AUTOENCODER_PATH}")
    return tf.keras.models.load_model(AUTOENCODER_PATH, compile=False)


@st.cache_resource
def load_vae_models():
    """
    VAE encoder  → outputs a single spatial tensor of shape [B, H, W, 2*latent_ch].
                   The first half of the channel dim is z_mean, second half z_log_var.
    VAE decoder  → takes that same spatial tensor as input and outputs [B, H, W, 3].
    """
    custom_objs = {"GroupNormalization": GroupNormalization}
    encoder = load_folder_model(VAE_ENCODER_DIR, custom_objs)
    decoder = load_folder_model(VAE_DECODER_DIR, custom_objs)
    return encoder, decoder


@st.cache_resource
def load_transformer():
    """Transformer saved in folder format with custom patch/embedding layers."""
    custom_objs = {
        "PatchExtractor":   PatchExtractor,
        "PatchEmbedding":   PatchEmbedding,
        "TransformerBlock": TransformerBlock,
        "patches_to_image": patches_to_image,
    }
    return load_folder_model(TRANSFORMER_DIR, custom_objs)


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

def preprocess_image(pil_image):
    img = pil_image.convert("RGB").resize((256, 256))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)   # [1, 256, 256, 3]


def to_display(arr):
    """Convert model output to displayable [H, W, 3] float32 in [0, 1]."""
    arr = np.asarray(arr)
    if arr.ndim == 4:
        arr = arr[0]
    return np.clip(arr, 0.0, 1.0)


# ============================================================
# METRICS
# ============================================================

def compute_mse(a, b):
    return float(np.mean((a - b) ** 2))

def compute_mae(a, b):
    return float(np.mean(np.abs(a - b)))

def compute_psnr(a, b):
    mse = compute_mse(a, b)
    return 100.0 if mse == 0 else float(20 * np.log10(1.0) - 10 * np.log10(mse))

def compute_ssim(a, b):
    if SKIMAGE_AVAILABLE:
        try:
            return float(sk_ssim(a, b, channel_axis=-1, data_range=1.0))
        except Exception:
            pass
    mu_x, mu_y = a.mean(), b.mean()
    var_x, var_y = a.var(), b.var()
    cov = ((a - mu_x) * (b - mu_y)).mean()
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return float(((2*mu_x*mu_y+c1)*(2*cov+c2)) / ((mu_x**2+mu_y**2+c1)*(var_x+var_y+c2)))

def quality_badge(psnr):
    if psnr >= 30:
        return "status-good", "Excellent"
    elif psnr >= 20:
        return "status-warn", "Moderate"
    return "status-bad", "Low"

def log_performance(model_name, metrics):
    if "performance_log" not in st.session_state:
        st.session_state["performance_log"] = []
    st.session_state["performance_log"].append({
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "model": model_name,
        **metrics,
    })

def metric_card(label, value, sub=""):
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div>'
        f'<div class="metric-sub">{sub}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# INFERENCE HELPERS
# ============================================================

def autoencoder_reconstruct(model, x):
    """x: [1, 256, 256, 3]"""
    t0 = time.perf_counter()
    out = model.predict(x, verbose=0)
    ms = (time.perf_counter() - t0) * 1000
    return to_display(out), ms


def vae_reconstruct(encoder, decoder, x):
    """
    Encoder outputs a single [B, H, W, 2*C] spatial tensor.
    First C channels = z_mean, last C channels = z_log_var.
    Reparameterise → z  (shape [B, H, W, C]),  then decode.
    """
    t0 = time.perf_counter()

    mean_logvar = encoder.predict(x, verbose=0)          # [1, 32, 32, 32]
    C = mean_logvar.shape[-1] // 2                       # 16
    z_mean    = mean_logvar[..., :C]                     # [1, 32, 32, 16]
    z_log_var = mean_logvar[..., C:]                     # [1, 32, 32, 16]

    eps = np.random.normal(0, 1, z_mean.shape).astype(np.float32)
    z   = z_mean + np.exp(0.5 * z_log_var) * eps        # reparameterize

    out = decoder.predict(z, verbose=0)                  # [1, 256, 256, 3]
    ms  = (time.perf_counter() - t0) * 1000

    kl_per_dim = -0.5 * (1 + z_log_var - z_mean**2 - np.exp(z_log_var))
    kl = float(np.mean(kl_per_dim))

    return to_display(out), z_mean, z_log_var, z, ms, kl


def vae_generate(encoder, decoder, x):
    """
    Pure generation: encode → sample a fresh z from N(0,I)
    centred on z_mean → decode.
    """
    t0 = time.perf_counter()

    mean_logvar = encoder.predict(x, verbose=0)
    C = mean_logvar.shape[-1] // 2
    z_mean    = mean_logvar[..., :C]
    z_log_var = mean_logvar[..., C:]

    eps = np.random.normal(0, 1, z_mean.shape).astype(np.float32)
    z   = z_mean + np.exp(0.5 * z_log_var) * eps

    out = decoder.predict(z, verbose=0)
    ms  = (time.perf_counter() - t0) * 1000
    return to_display(out), ms


def extract_transformer_features(model, x):
    """
    Use the final LayerNorm ('feature_norm') as a feature extractor.
    Falls back to the last layer if 'feature_norm' is not found.
    """
    # find the feature extraction layer
    layer_name = None
    for candidate in ["feature_norm", "transformer_output_norm", "final_ln"]:
        try:
            model.get_layer(candidate)
            layer_name = candidate
            break
        except ValueError:
            pass

    t0 = time.perf_counter()
    if layer_name:
        feat_model = tf.keras.Model(inputs=model.input, outputs=model.get_layer(layer_name).output)
        token_feats = feat_model.predict(x, verbose=0)   # [1, num_tokens, embed_dim]
    else:
        # fallback: use full model output
        token_feats = model.predict(x, verbose=0)
        if token_feats.ndim == 3:
            pass
        else:
            token_feats = token_feats.reshape(1, -1, token_feats.shape[-1])

    ms = (time.perf_counter() - t0) * 1000
    feat_vec = np.mean(token_feats, axis=1).astype(np.float32)   # mean-pool tokens
    return token_feats, feat_vec, ms


# ============================================================
# SAVE IMAGE UTILITY
# ============================================================

def save_image(arr, folder, filename):
    out_folder = os.path.join(OUTPUTS_DIR, folder)
    os.makedirs(out_folder, exist_ok=True)
    path = os.path.join(out_folder, filename)
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(path)
    return path


# ============================================================
# LOAD ALL MODELS  (before sidebar so status dots are live)
# ============================================================

model_status = {
    "Autoencoder":    False,
    "VAE Encoder":    False,
    "VAE Decoder":    False,
    "Transformer":    False,
}
load_error = None

try:
    autoencoder = load_autoencoder()
    model_status["Autoencoder"] = True

    encoder, decoder = load_vae_models()
    model_status["VAE Encoder"] = True
    model_status["VAE Decoder"] = True

    transformer = load_transformer()
    model_status["Transformer"] = True

    models_loaded = True
except Exception as e:
    models_loaded = False
    load_error = e


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-logo">🎨</div>
            <div>
                <div class="sb-title">Warli Generative AI</div>
                <div class="sb-subtitle">Model Performance Console</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Pipeline</div>', unsafe_allow_html=True)
    for icon, label in [
        ("🔄", "Autoencoder"),
        ("✨", "Variational Autoencoder"),
        ("🧠", "Transformer"),
        ("🎲", "AI Variation Generator"),
        ("📐", "Warli Grammar Analyzer"),
        ("📊", "Performance Dashboard"),
    ]:
        st.markdown(
            f'<div class="sb-nav-item"><span class="sb-icon">{icon}</span> {label}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Model Status</div>', unsafe_allow_html=True)
    for name, ok in model_status.items():
        dot = "sb-dot-good" if ok else "sb-dot-bad"
        lbl = "Loaded" if ok else "Not loaded"
        st.markdown(
            f'<div class="sb-status-row">'
            f'<span><span class="sb-dot {dot}"></span>{name}</span>'
            f'<span style="color:var(--text-muted);">{lbl}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Session Stats</div>', unsafe_allow_html=True)
    _log  = st.session_state.get("performance_log", [])
    _runs = len(_log)
    _lats = [r.get("latency_ms", np.nan) for r in _log]
    _avg  = f"{np.nanmean(_lats):.0f} ms" if _lats else "—"
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown(
            f'<div class="sb-stat-box"><div class="sb-stat-value">{_runs}</div>'
            f'<div class="sb-stat-label">Total Runs</div></div>',
            unsafe_allow_html=True,
        )
    with sc2:
        st.markdown(
            f'<div class="sb-stat-box"><div class="sb-stat-value">{_avg}</div>'
            f'<div class="sb-stat-label">Avg Latency</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="sb-section-label">Evaluation Metrics</div>', unsafe_allow_html=True)
    with st.expander("What's measured?", expanded=False):
        st.caption(
            "**MSE / MAE** — pixel-level error\n\n"
            "**PSNR** — peak signal-to-noise ratio (dB)\n\n"
            "**SSIM** — structural similarity index\n\n"
            "**Latency** — inference time (ms)\n\n"
            "**KL Divergence** — VAE latent regularity"
        )

    st.markdown('<div class="sb-section-label">Controls</div>', unsafe_allow_html=True)
    if st.button("🗑️  Clear Performance Log"):
        st.session_state["performance_log"] = []
        st.rerun()

    st.caption("Models loaded from `models/`.")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="warli-hero">
        <h1>🎨 Warli Generative AI</h1>
        <p>AI-powered Warli art analysis and generation — benchmarked with
        real reconstruction-quality metrics across every model in the pipeline.</p>
        <div class="warli-badge-row">
            <span class="warli-badge">🖼️ Autoencoder</span>
            <span class="warli-badge">✨ Variational Autoencoder</span>
            <span class="warli-badge">🧠 Transformer</span>
            <span class="warli-badge">🎲 AI Variation Generator</span>
            <span class="warli-badge">📐 Grammar Analyzer</span>
            <span class="warli-badge">📊 Performance Analytics</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not models_loaded:
    st.error("❌ One or more models failed to load.")
    st.exception(load_error)
    st.stop()


# ============================================================
# IMAGE UPLOAD
# ============================================================

st.subheader("🖼️ Upload a Warli Artwork")
uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is None:
    st.info("Upload a Warli image above to begin.")
    st.stop()

pil_image   = Image.open(uploaded_file).convert("RGB")
input_image = preprocess_image(pil_image)

st.markdown('<div class="section-title">Original Warli Artwork</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    st.image(pil_image, caption="Uploaded Image", use_container_width=True)
with c2:
    metric_card("Width",  f"{pil_image.width}px")
with c3:
    metric_card("Height", f"{pil_image.height}px")

st.divider()


# ============================================================
# IMPORT VAE VARIATION GENERATOR
# ============================================================
try:
    from features.vae_variation import generate_variations
    VAE_VARIATION_AVAILABLE = True
except ImportError:
    VAE_VARIATION_AVAILABLE = False

# ============================================================
# IMPORT WARLI GRAMMAR ANALYZER
# ============================================================
try:
    from features.warli_grammar import analyze_image, AnalysisConfig
    from features.structural_comparison import plot_composition_heatmap, create_comparison_summary
    GRAMMAR_ANALYZER_AVAILABLE = True
except ImportError:
    GRAMMAR_ANALYZER_AVAILABLE = False


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
    "🔄 Autoencoder",
    "✨ VAE",
    "🧠 Transformer",
    "🎲 AI Variation Generator",
    "📐 Warli Grammar Analyzer",
    "📊 Performance Dashboard",
    "ℹ️ Model Information",
])


# ──────────────────────────────────────────────────────────────
# TAB 1 — AUTOENCODER
# ──────────────────────────────────────────────────────────────

with tab1:
    st.header("Autoencoder Reconstruction")
    st.write(
        "The Autoencoder compresses the Warli artwork into a compact latent "
        "representation and reconstructs it."
    )

    if st.button("Generate Autoencoder Reconstruction", key="ae_btn"):
        with st.spinner("Running Autoencoder…"):
            try:
                ae_out, ae_ms = autoencoder_reconstruct(autoencoder, input_image)
                ae_path = save_image(ae_out, "autoencoder", "reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original", use_container_width=True)
                with c2:
                    st.image(ae_out, caption="Autoencoder Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse_v  = compute_mse(orig, ae_out)
                mae_v  = compute_mae(orig, ae_out)
                psnr_v = compute_psnr(orig, ae_out)
                ssim_v = compute_ssim(orig, ae_out)
                b_cls, b_lbl = quality_badge(psnr_v)

                st.success("Reconstruction complete.")
                st.markdown('<div class="section-title">Performance Metrics</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                with m5: metric_card("Latency", f"{ae_ms:.1f} ms",  "Inference time")

                st.markdown(
                    f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Saved to: {ae_path}")
                log_performance("Autoencoder", {
                    "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                    "ssim": ssim_v, "latency_ms": ae_ms,
                })
                # Store for Grammar Analyzer
                st.session_state["ae_output"] = ae_out
            except Exception as e:
                st.error("Autoencoder inference failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 2 — VAE
# ──────────────────────────────────────────────────────────────

with tab2:
    st.header("Variational Autoencoder")
    st.write(
        "The VAE learns a probabilistic latent space of Warli art patterns. "
        "Reconstruct or generate new artwork by sampling from the latent distribution."
    )

    if st.button("Run VAE Reconstruction", key="vae_recon_btn"):
        with st.spinner("Running VAE…"):
            try:
                vae_out, z_mean, z_log_var, z, vae_ms, kl = vae_reconstruct(
                    encoder, decoder, input_image
                )
                vae_path = save_image(vae_out, "vae", "reconstruction.png")

                c1, c2 = st.columns(2)
                with c1:
                    st.image(input_image[0], caption="Original Warli", use_container_width=True)
                with c2:
                    st.image(vae_out, caption="VAE Reconstruction", use_container_width=True)

                orig = input_image[0]
                mse_v  = compute_mse(orig, vae_out)
                mae_v  = compute_mae(orig, vae_out)
                psnr_v = compute_psnr(orig, vae_out)
                ssim_v = compute_ssim(orig, vae_out)
                b_cls, b_lbl = quality_badge(psnr_v)

                st.success("VAE reconstruction complete.")
                st.markdown('<div class="section-title">Reconstruction Quality</div>', unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                with m5: metric_card("Latency", f"{vae_ms:.1f} ms", "Inference time")

                st.markdown(
                    f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                    unsafe_allow_html=True,
                )

                st.markdown('<div class="section-title">Latent Space Diagnostics</div>', unsafe_allow_html=True)
                l1, l2, l3 = st.columns(3)
                with l1: metric_card("Latent Shape",   str(z.shape),   "Spatial latent map")
                with l2: metric_card("KL Divergence",  f"{kl:.4f}",    "Regularity vs. N(0,1)")
                with l3:
                    active = int(np.sum(np.exp(z_log_var) < 0.5))
                    total  = int(np.prod(z.shape[1:]))
                    metric_card("Active Dims", f"{active} / {total}", "Posterior variance < 0.5")

                st.caption(f"Saved to: {vae_path}")
                log_performance("VAE (Reconstruction)", {
                    "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                    "ssim": ssim_v, "latency_ms": vae_ms, "kl_divergence": kl,
                })

                # cache for generation and Grammar Analyzer
                st.session_state["vae_input_image"] = input_image
                st.session_state["vae_output"] = vae_out

            except Exception as e:
                st.error("VAE reconstruction failed.")
                st.exception(e)

    st.divider()
    st.subheader("🎲 Generate New Warli Artwork")
    st.write("Sample a new latent vector and decode it into a novel artwork.")

    generation_count = st.slider("Number of samples", 1, 4, 1)

    if st.button("Generate New Artwork", key="vae_gen_btn"):
        with st.spinner("Generating artwork…"):
            try:
                ref = st.session_state.get("vae_input_image", input_image)
                cols = st.columns(generation_count)
                latencies = []
                for i in range(generation_count):
                    gen_out, gen_ms = vae_generate(encoder, decoder, ref)
                    latencies.append(gen_ms)
                    path = save_image(gen_out, "vae", f"generated_{i+1}.png")
                    with cols[i]:
                        st.image(gen_out, caption=f"Sample {i+1}", use_container_width=True)
                        st.caption(f"{gen_ms:.1f} ms  •  {path}")

                avg_ms = float(np.mean(latencies))
                st.success(f"Generation complete — avg {avg_ms:.1f} ms per sample.")
                log_performance("VAE (Generation)", {
                    "samples": generation_count, "latency_ms": avg_ms,
                })
            except Exception as e:
                st.error("VAE generation failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 3 — TRANSFORMER
# ──────────────────────────────────────────────────────────────

with tab3:
    st.header("Transformer Feature Extraction & Reconstruction")
    st.write(
        "The Transformer processes the Warli image as a sequence of patches "
        "and produces both a feature representation and a reconstructed image."
    )

    if st.button("Run Transformer", key="tr_btn"):
        with st.spinner("Running Transformer…"):
            try:
                token_feats, feat_vec, tr_ms = extract_transformer_features(
                    transformer, input_image
                )

                # Also get full reconstruction if the model outputs an image
                tr_out_raw = transformer.predict(input_image, verbose=0)
                if tr_out_raw.ndim == 4 and tr_out_raw.shape[-1] == 3:
                    tr_out = to_display(tr_out_raw)
                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(input_image[0], caption="Original", use_container_width=True)
                    with c2:
                        st.image(tr_out, caption="Transformer Reconstruction", use_container_width=True)

                    orig   = input_image[0]
                    mse_v  = compute_mse(orig, tr_out)
                    mae_v  = compute_mae(orig, tr_out)
                    psnr_v = compute_psnr(orig, tr_out)
                    ssim_v = compute_ssim(orig, tr_out)
                    b_cls, b_lbl = quality_badge(psnr_v)

                    st.markdown('<div class="section-title">Reconstruction Quality</div>', unsafe_allow_html=True)
                    m1, m2, m3, m4, m5 = st.columns(5)
                    with m1: metric_card("MSE",     f"{mse_v:.6f}",  "Lower is better")
                    with m2: metric_card("MAE",     f"{mae_v:.6f}",  "Lower is better")
                    with m3: metric_card("PSNR",    f"{psnr_v:.2f} dB", "Higher is better")
                    with m4: metric_card("SSIM",    f"{ssim_v:.4f}", "1.0 = identical")
                    with m5: metric_card("Latency", f"{tr_ms:.1f} ms",  "Inference time")

                    st.markdown(
                        f'<span class="status-pill {b_cls}">Reconstruction Quality: {b_lbl}</span>',
                        unsafe_allow_html=True,
                    )
                    tr_path = save_image(tr_out, "transformer", "reconstruction.png")
                    st.caption(f"Saved to: {tr_path}")
                    log_performance("Transformer", {
                        "mse": mse_v, "mae": mae_v, "psnr": psnr_v,
                        "ssim": ssim_v, "latency_ms": tr_ms,
                    })
                    # Store for Grammar Analyzer
                    st.session_state["transformer_output"] = tr_out

                st.markdown('<div class="section-title">Feature Analysis</div>', unsafe_allow_html=True)
                f1, f2, f3, f4 = st.columns(4)
                with f1: metric_card("Token Features Shape", str(token_feats.shape))
                with f2: metric_card("Feature Vector Dim",   str(feat_vec.shape[-1]))
                with f3: metric_card("L2 Norm",    f"{float(np.linalg.norm(feat_vec)):.3f}")
                with f4: metric_card("Latency",    f"{tr_ms:.1f} ms")

                f5, f6, f7 = st.columns(3)
                with f5: metric_card("Mean",    f"{feat_vec.mean():.4f}")
                with f6: metric_card("Std Dev", f"{feat_vec.std():.4f}")
                with f7:
                    sparsity = float(np.mean(np.abs(feat_vec) < 1e-3) * 100)
                    metric_card("Sparsity", f"{sparsity:.1f}%", "Near-zero activations")

                st.markdown('<div class="section-title">Feature Vector Profile</div>', unsafe_allow_html=True)
                st.line_chart(pd.Series(feat_vec.reshape(-1), name="Activation"))
                st.caption("Activation profile across all embedding dimensions.")

                npy_path = os.path.join(OUTPUTS_DIR, "transformer", "features.npy")
                os.makedirs(os.path.dirname(npy_path), exist_ok=True)
                np.save(npy_path, feat_vec)
                st.caption(f"Feature vector saved to: {npy_path}")

            except Exception as e:
                st.error("Transformer inference failed.")
                st.exception(e)


# ──────────────────────────────────────────────────────────────
# TAB 4 — AI VARIATION GENERATOR
# ──────────────────────────────────────────────────────────────

with tab4:
    st.header("🎲 AI Variation Generator")
    st.write(
        "Generate multiple Warli-inspired artistic variations from your uploaded image "
        "by sampling from the VAE's learned latent space. Control the degree of variation "
        "to create subtle refinements or bold new interpretations."
    )

    if not VAE_VARIATION_AVAILABLE:
        st.error(
            "❌ VAE Variation Generator module not found. "
            "Ensure `features/vae_variation.py` is present."
        )
    elif not models_loaded or not model_status.get("VAE Encoder") or not model_status.get("VAE Decoder"):
        st.warning(
            "⚠️ VAE models are not loaded. The variation generator requires both "
            "encoder and decoder to function."
        )
    else:
        st.markdown('<div class="section-title">Input Image</div>', unsafe_allow_html=True)
        col_preview = st.columns([1, 2, 1])
        with col_preview[1]:
            st.image(pil_image, caption="Original Artwork", use_container_width=True)

        st.markdown('<div class="section-title">Generation Settings</div>', unsafe_allow_html=True)
        
        col_settings = st.columns([1, 1])
        with col_settings[0]:
            num_variations = st.selectbox(
                "Number of variations",
                options=[2, 4, 6, 8],
                index=1,  # default: 4
                help="How many variations to generate in one batch"
            )
        
        with col_settings[1]:
            # Variation strength with preset values
            strength_presets = {
                "Low (0.3)": 0.3,
                "Moderate (0.7)": 0.7,
                "Normal (1.0)": 1.0,
                "Strong (1.5)": 1.5
            }
            strength_label = st.selectbox(
                "Variation strength",
                options=list(strength_presets.keys()),
                index=2,  # default: Normal (1.0)
                help=(
                    "Controls diversity:\n"
                    "• Low: Subtle changes, high similarity\n"
                    "• Moderate: Balanced diversity\n"
                    "• Normal: Standard sampling\n"
                    "• Strong: High diversity, may reduce quality"
                )
            )
            alpha = strength_presets[strength_label]

        st.info(
            f"ℹ️ **Variation strength: {strength_label}** — "
            "Stronger variation increases diversity but may reduce similarity to the input and affect output quality."
        )

        generate_btn = st.button("🎨 Generate Variations", key="variation_gen_btn", type="primary")

        if generate_btn:
            with st.spinner(f"Generating {num_variations} variations (alpha={alpha})…"):
                try:
                    import time as time_module
                    t0 = time_module.perf_counter()
                    
                    variations = generate_variations(
                        encoder=encoder,
                        decoder=decoder,
                        image=input_image,
                        num_variations=num_variations,
                        alpha=alpha,
                        seed=None  # Allow stochastic generation each time
                    )
                    
                    total_time_ms = (time_module.perf_counter() - t0) * 1000
                    avg_time_ms = total_time_ms / num_variations

                    st.success(f"✅ Generated {num_variations} variations in {total_time_ms:.1f} ms (avg {avg_time_ms:.1f} ms per image)")

                    st.markdown('<div class="section-title">Generated Variations</div>', unsafe_allow_html=True)
                    
                    # Display in responsive grid
                    num_cols = 2 if num_variations <= 4 else 4
                    cols = st.columns(num_cols)
                    
                    for i, var_image in enumerate(variations):
                        with cols[i % num_cols]:
                            st.image(var_image, caption=f"Variation {i+1}", use_container_width=True)
                            
                            # Individual download button
                            buf = io.BytesIO()
                            var_image.save(buf, format='PNG')
                            buf.seek(0)
                            st.download_button(
                                label=f"💾 Download #{i+1}",
                                data=buf,
                                file_name=f"warli_variation_{i+1}.png",
                                mime="image/png",
                                key=f"download_var_{i}"
                            )

                    # Download all as ZIP
                    st.markdown('<div class="section-title">Batch Download</div>', unsafe_allow_html=True)
                    
                    zip_buf = io.BytesIO()
                    with zipfile.ZipFile(zip_buf, 'w', zipfile.ZIP_DEFLATED) as zf:
                        for i, var_image in enumerate(variations):
                            img_buf = io.BytesIO()
                            var_image.save(img_buf, format='PNG')
                            zf.writestr(f"warli_variation_{i+1}.png", img_buf.getvalue())
                    zip_buf.seek(0)
                    
                    st.download_button(
                        label=f"📦 Download All {num_variations} Variations (ZIP)",
                        data=zip_buf,
                        file_name="warli_variations.zip",
                        mime="application/zip",
                        key="download_all_variations"
                    )

                    # Log performance
                    log_performance("VAE Variation Generator", {
                        "num_variations": num_variations,
                        "alpha": alpha,
                        "latency_ms": avg_time_ms,
                        "total_time_ms": total_time_ms,
                    })
                    # Store for Grammar Analyzer
                    st.session_state["vae_variations"] = variations

                except Exception as e:
                    st.error("❌ Variation generation failed.")
                    st.exception(e)

        # Technical details expander
        with st.expander("🔍 How it works"):
            st.markdown(
                """
                **Latent Space Sampling**
                
                1. **Encode**: The input image is encoded into a probabilistic latent space 
                   representation with shape `[1, 32, 32, 16]`, where each spatial location 
                   has a mean (`z_mean`) and log-variance (`z_log_var`).
                
                2. **Sample**: Multiple latent vectors are sampled using the reparameterization 
                   trick: `z = z_mean + alpha × exp(0.5 × z_log_var) × ε`, where `ε ~ N(0, 1)` 
                   is random noise and `alpha` controls variation strength.
                
                3. **Decode**: Each sampled latent vector is independently decoded into a 
                   256×256×3 RGB image, producing diverse but semantically related outputs.
                
                **Variation Strength (`alpha`)**
                - `alpha = 0.0`: No noise → all variations identical (sanity check)
                - `alpha = 0.3`: Low noise → subtle variations, high fidelity
                - `alpha = 1.0`: Normal sampling → balanced diversity and quality
                - `alpha > 1.5`: High noise → maximum diversity, potential quality loss
                
                **Note**: This is not pure prior sampling (which would use `z ~ N(0, 1)` 
                without encoding). Variations are anchored to the input image's latent 
                distribution, ensuring outputs remain stylistically related to the original.
                """
            )


# ──────────────────────────────────────────────────────────────
# TAB 5 — WARLI GRAMMAR ANALYZER
# ──────────────────────────────────────────────────────────────

with tab5:
    st.header("📐 Warli Grammar Analyzer")
    st.write(
        "Analyze the visual structure of a Warli-style image using classical computer vision. "
        "This tool measures geometric shapes, composition, and edge characteristics. "
        "It does not use any deep learning model and makes no claim about cultural meaning or artistic quality."
    )

    if not GRAMMAR_ANALYZER_AVAILABLE:
        st.error(
            "❌ Grammar Analyzer module not found. "
            "Ensure `features/warli_grammar.py` and `features/structural_comparison.py` exist."
        )
    else:
        # ── Image selector ──────────────────────────────────────
        st.markdown('<div class="section-title">Select Image to Analyze</div>', unsafe_allow_html=True)

        available_images = {"Original Upload": pil_image}
        if "ae_output" in st.session_state:
            available_images["Autoencoder Output"] = Image.fromarray(
                (np.clip(st.session_state["ae_output"], 0, 1) * 255).astype(np.uint8)
            )
        if "vae_output" in st.session_state:
            available_images["VAE Output"] = Image.fromarray(
                (np.clip(st.session_state["vae_output"], 0, 1) * 255).astype(np.uint8)
            )
        if "transformer_output" in st.session_state:
            available_images["Transformer Output"] = Image.fromarray(
                (np.clip(st.session_state["transformer_output"], 0, 1) * 255).astype(np.uint8)
            )
        for _i, _var in enumerate(st.session_state.get("vae_variations", [])[:4]):
            available_images[f"VAE Variation {_i + 1}"] = _var

        image_choice = st.selectbox(
            "Image source",
            options=list(available_images.keys()),
            help="Run models in their respective tabs first to unlock more options here.",
        )
        selected_pil = available_images[image_choice]

        _prev_col1, _prev_col2, _prev_col3 = st.columns([1, 2, 1])
        with _prev_col2:
            st.image(selected_pil, caption=f"Selected: {image_choice}", use_container_width=True)

        # ── Settings ────────────────────────────────────────────
        st.markdown('<div class="section-title">Settings</div>', unsafe_allow_html=True)

        with st.expander("⚙️ Advanced settings", expanded=False):
            _sc1, _sc2 = st.columns(2)
            with _sc1:
                _min_area = st.slider(
                    "Minimum shape area (px)", 30, 600, 100, 10,
                    help="Shapes with fewer pixels than this are ignored.",
                )
                _circularity = st.slider(
                    "Circularity threshold", 0.50, 0.95, 0.75, 0.05,
                    help="Ratio 4πA/P² at or above this value → classified as circle. "
                         "A perfect circle scores 1.0.",
                )
            with _sc2:
                _epsilon = st.slider(
                    "Contour approximation ε", 0.01, 0.10, 0.04, 0.01,
                    help="Fraction of perimeter used as approximation tolerance. "
                         "Lower = more vertices retained.",
                )
                _thresh_method = st.selectbox(
                    "Threshold method",
                    ["otsu", "adaptive"],
                    help="Otsu works well for bimodal histograms; "
                         "adaptive handles uneven lighting.",
                )

        grammar_config = AnalysisConfig(
            min_area=_min_area,
            approx_epsilon=_epsilon,
            circularity_threshold=_circularity,
        )

        # ── Run analysis ────────────────────────────────────────
        @st.cache_data(show_spinner=False)
        def _cached_analysis(img_bytes: bytes, cfg_tuple: tuple) -> dict:
            """Cache analysis on (image bytes, config tuple) so re-clicks are free."""
            from features.warli_grammar import analyze_image, AnalysisConfig
            import numpy as np
            from PIL import Image as _PILImage
            import io as _io
            _img = _PILImage.open(_io.BytesIO(img_bytes)).convert("RGB")
            _arr = np.array(_img)
            _cfg = AnalysisConfig(**dict(cfg_tuple))
            return analyze_image(_arr, config=_cfg)

        if st.button("🔍 Run Analysis", key="grammar_btn", type="primary"):
            with st.spinner("Analysing image structure…"):
                try:
                    _buf = io.BytesIO()
                    selected_pil.save(_buf, format="PNG")
                    _img_bytes = _buf.getvalue()
                    _cfg_tuple = tuple(sorted(asdict(grammar_config).items()))

                    result = _cached_analysis(_img_bytes, _cfg_tuple)

                    # Store result in session state keyed by image name
                    if "grammar_results" not in st.session_state:
                        st.session_state["grammar_results"] = {}
                    st.session_state["grammar_results"][image_choice] = result

                except Exception as _exc:
                    st.error("❌ Grammar analysis failed.")
                    st.exception(_exc)

        # ── Display (persists until a new image is uploaded) ────
        _result = (st.session_state.get("grammar_results") or {}).get(image_choice)

        if _result is not None:

            # Warnings
            for _w in _result.get("warnings", []):
                st.warning(f"⚠️ {_w}")

            st.success("Analysis complete.")

            # ── Visualisations ───────────────────────────────────
            st.markdown('<div class="section-title">Visual Analysis</div>', unsafe_allow_html=True)

            _vc1, _vc2, _vc3 = st.columns(3)
            with _vc1:
                st.image(_result["annotated_image"],
                         caption="Detected candidate shapes", use_container_width=True)
                st.caption(
                    "Red = triangle  |  Green = quadrilateral  |  "
                    "Blue = circle  |  Cyan = other polygon"
                )
            with _vc2:
                st.image(_result["binary_mask"],
                         caption=f"Foreground mask  ({_result['polarity']})",
                         use_container_width=True)
            with _vc3:
                st.image(_result["edge_map"],
                         caption="Edge map (Canny)",
                         use_container_width=True)

            # ── Shape counts ──────────────────────────────────────
            st.markdown('<div class="section-title">Candidate Shape Counts</div>', unsafe_allow_html=True)
            _m1, _m2, _m3, _m4, _m5 = st.columns(5)
            with _m1: metric_card("Triangles",       str(_result["triangle_count"]),      "3-vertex contours")
            with _m2: metric_card("Quadrilaterals",  str(_result["quadrilateral_count"]), "4-vertex contours")
            with _m3: metric_card("Circles",         str(_result["circle_count"]),        "High circularity")
            with _m4: metric_card("Other Polygons",  str(_result["other_polygon_count"]), "5+ vertices")
            with _m5:
                _total = (_result["triangle_count"] + _result["quadrilateral_count"]
                          + _result["circle_count"] + _result["other_polygon_count"])
                metric_card("Total Shapes", str(_total), "All candidates")

            # ── Composition metrics ────────────────────────────────
            st.markdown('<div class="section-title">Composition Metrics</div>', unsafe_allow_html=True)
            _occ = _result["foreground_occupancy"]
            _c1, _c2, _c3 = st.columns(3)
            with _c1:
                metric_card(
                    "Foreground Occupancy",
                    f"{_occ['occupancy_percent']:.1f}%",
                    f"{_occ['foreground_pixels']:,} / {_occ['foreground_pixels'] + _occ['background_pixels']:,} px",
                )
            with _c2:
                metric_card(
                    "Edge Density",
                    f"{_result['edge_density']:.2f}%",
                    "Structural complexity indicator",
                )
            with _c3:
                metric_card(
                    "Polarity",
                    _result["polarity"],
                    "Auto-detected foreground/background",
                )

            # ── Composition heatmap ────────────────────────────────
            st.markdown('<div class="section-title">Spatial Distribution Grid</div>', unsafe_allow_html=True)
            _hm_fig = plot_composition_heatmap(
                _result["composition_grid"],
                title=f"3×3 Composition Grid — {image_choice}",
            )
            st.pyplot(_hm_fig)
            plt.close(_hm_fig)
            st.caption(
                "Each cell shows the percentage of foreground pixels in that region of the image. "
                "No layout is judged as better or worse than another."
            )

            # ── Metric explanations ───────────────────────────────
            with st.expander("📖 What these metrics mean (and their limits)"):
                st.markdown("""
**Candidate Shape Detection**
Contours are found in the foreground mask and approximated as polygons.
- **Triangle**: approximated contour has exactly 3 vertices
- **Quadrilateral**: approximated contour has exactly 4 vertices
- **Circle**: circularity ratio 4πA/P² ≥ threshold (default 0.75)
- **Other polygon**: everything else that passes the size filter

These are *candidate* labels based purely on geometry. A triangle is not assumed to be a human figure; a circle is not assumed to be a drum. The labels carry no cultural or symbolic meaning.

**Foreground Occupancy**
Percentage of pixels classified as foreground after Otsu (or adaptive) thresholding with Gaussian blur and morphological cleaning. Sensitive to background texture, lighting gradients, and canvas colour.

**Edge Density**
Fraction of pixels detected as edges by the Canny detector. A higher number indicates more structural complexity (more lines and boundaries), not higher artistic quality.

**Spatial Distribution Grid**
The image is divided into a 3×3 grid. Each cell value is the foreground occupancy of that sub-region. This shows *where* content is concentrated — it does not prescribe an ideal layout.

**Known limits**
- Results change with the threshold settings above
- Coloured Warli paintings (orange/yellow backgrounds) often segment differently from traditional white-on-mud paintings
- Complex, overlapping figures may merge into a single contour
- The reference dataset is small (~97 training images, 4 test images) — no results should be treated as statistically reliable benchmarks
""")

            # ── Downloads ─────────────────────────────────────────
            st.markdown('<div class="section-title">Export</div>', unsafe_allow_html=True)
            _dl1, _dl2 = st.columns(2)

            with _dl1:
                _ann_buf = io.BytesIO()
                Image.fromarray(_result["annotated_image"]).save(_ann_buf, format="PNG")
                st.download_button(
                    label="💾 Download annotated image (PNG)",
                    data=_ann_buf.getvalue(),
                    file_name=f"warli_grammar_{image_choice.lower().replace(' ', '_')}.png",
                    mime="image/png",
                    key="grammar_dl_img",
                )

            with _dl2:
                _json_payload = {
                    "image_name":          image_choice,
                    "triangle_count":      _result["triangle_count"],
                    "quadrilateral_count": _result["quadrilateral_count"],
                    "circle_count":        _result["circle_count"],
                    "other_polygon_count": _result["other_polygon_count"],
                    "foreground_occupancy": _result["foreground_occupancy"],
                    "composition_grid":    _result["composition_grid"].tolist(),
                    "edge_density":        _result["edge_density"],
                    "polarity":            _result["polarity"],
                    "warnings":            _result["warnings"],
                    "config":              _result["config"],
                }
                st.download_button(
                    label="📄 Download results (JSON)",
                    data=json.dumps(_json_payload, indent=2),
                    file_name=f"warli_grammar_{image_choice.lower().replace(' ', '_')}.json",
                    mime="application/json",
                    key="grammar_dl_json",
                )

        # ── Structural comparison table ────────────────────────────
        _all_results = st.session_state.get("grammar_results", {})
        if len(_all_results) > 1:
            st.markdown('<div class="section-title">Structural Comparison — This Session</div>',
                        unsafe_allow_html=True)
            st.caption(
                "Only images analysed with the same settings are directly comparable. "
                "Changing thresholds between runs will affect counts."
            )
            _cmp_data = create_comparison_summary(_all_results)
            st.dataframe(pd.DataFrame(_cmp_data), use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────
# TAB 6 — PERFORMANCE DASHBOARD
# ──────────────────────────────────────────────────────────────

with tab6:
    st.header("📊 Performance Dashboard")
    st.write("Consolidated metrics for every model run this session.")

    log = st.session_state.get("performance_log", [])
    if not log:
        st.info("No runs yet — go to any model tab and generate a result.")
    else:
        df = pd.DataFrame(log)
        st.markdown('<div class="section-title">Run History</div>', unsafe_allow_html=True)
        st.dataframe(df, use_container_width=True)

        recon_df = df[df["model"].isin(["Autoencoder", "VAE (Reconstruction)", "Transformer"])].copy()
        if not recon_df.empty:
            latest = recon_df.sort_values("timestamp").groupby("model").tail(1).set_index("model")
            st.markdown('<div class="section-title">Reconstruction Quality Comparison</div>', unsafe_allow_html=True)

            colA, colB = st.columns(2)
            with colA:
                if "psnr" in latest.columns:
                    st.bar_chart(latest["psnr"])
                    st.caption("PSNR by model — higher is better")
            with colB:
                if "ssim" in latest.columns:
                    st.bar_chart(latest["ssim"])
                    st.caption("SSIM by model — closer to 1 is better")

            colC, colD = st.columns(2)
            with colC:
                if "mse" in latest.columns:
                    st.bar_chart(latest["mse"])
                    st.caption("MSE by model — lower is better")
            with colD:
                if "latency_ms" in latest.columns:
                    st.bar_chart(latest["latency_ms"])
                    st.caption("Inference latency (ms)")

            if "psnr" in latest.columns:
                best = latest["psnr"].idxmax()
                st.markdown(
                    f'<span class="status-pill status-good">Best this session: '
                    f'{best} ({latest.loc[best, "psnr"]:.2f} dB PSNR)</span>',
                    unsafe_allow_html=True,
                )

        with st.expander("ℹ️ Metric definitions"):
            st.markdown(
                "- **MSE** — mean squared pixel error (lower = better)\n"
                "- **MAE** — mean absolute pixel error (lower = better)\n"
                "- **PSNR** — peak signal-to-noise ratio in dB (higher = better; ≥30 dB is excellent)\n"
                "- **SSIM** — structural similarity index; 1.0 = identical\n"
                "- **KL Divergence** — VAE latent regularity vs. N(0,1) prior\n"
                "- **Latency** — wall-clock inference time for one forward pass"
            )


# ──────────────────────────────────────────────────────────────
# TAB 7 — MODEL INFORMATION
# ──────────────────────────────────────────────────────────────

with tab7:
    st.header("Model Information")

    st.subheader("Autoencoder")
    try:
        st.write("Input shape:",  autoencoder.input_shape)
        st.write("Output shape:", autoencoder.output_shape)
        st.write("Parameters:",   f"{autoencoder.count_params():,}")
    except Exception:
        st.warning("Autoencoder info unavailable.")

    st.divider()

    st.subheader("VAE Encoder")
    st.write("Input shape:",   encoder.input_shape)
    st.write("Output shape:",  encoder.output_shape)
    st.write("Note:", "Outputs a combined [z_mean | z_log_var] spatial tensor — "
             "split on the channel axis (first half = mean, second = log-variance).")
    st.write("Parameters:", f"{encoder.count_params():,}")

    st.divider()

    st.subheader("VAE Decoder")
    st.write("Input shape:",   decoder.input_shape)
    st.write("Output shape:",  decoder.output_shape)
    st.write("Parameters:",    f"{decoder.count_params():,}")

    st.divider()

    st.subheader("Transformer")
    st.write("Model name:",    transformer.name)
    st.write("Input shape:",   transformer.input_shape)
    st.write("Output shape:",  transformer.output_shape)
    st.write("Parameters:",    f"{transformer.count_params():,}")

    st.divider()

    st.subheader("Parameter Comparison")
    try:
        param_df = pd.DataFrame({
            "Model": ["Autoencoder", "VAE Encoder", "VAE Decoder", "Transformer"],
            "Parameters": [
                autoencoder.count_params(),
                encoder.count_params(),
                decoder.count_params(),
                transformer.count_params(),
            ],
        }).set_index("Model")
        st.bar_chart(param_df)
    except Exception:
        st.caption("Parameter comparison unavailable.")


# ============================================================
# FOOTER
# ============================================================

st.divider()
st.caption("Warli Generative AI  •  Autoencoder  •  VAE  •  Transformer  •  Performance Analytics")
