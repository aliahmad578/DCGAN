"""DCGAN demo: detect real vs fake images, and generate new fakes."""
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image

HERE = Path(__file__).parent
LATENT_DIM = 100
IMG_SIZE = 32

st.set_page_config(page_title="Real or Fake? DCGAN detector")


# ---------- Models (same layers as in the training notebook) ----------
class Generator(nn.Module):
    def __init__(self, channels):
        super().__init__()
        ch = 256
        layers = [nn.ConvTranspose2d(LATENT_DIM, ch, 4, 1, 0, bias=False), nn.BatchNorm2d(ch), nn.ReLU(True)]
        for _ in range(2):
            layers += [nn.ConvTranspose2d(ch, ch // 2, 4, 2, 1, bias=False), nn.BatchNorm2d(ch // 2), nn.ReLU(True)]
            ch //= 2
        layers += [nn.ConvTranspose2d(ch, channels, 4, 2, 1, bias=False), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(z)


class Detector(nn.Module):
    def __init__(self, channels):
        super().__init__()

        def block(a, b):
            return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.MaxPool2d(2)]

        self.net = nn.Sequential(*block(channels, 32), *block(32, 64), *block(64, 128),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, 1))

    def forward(self, x):
        return self.net(x).view(-1)


@st.cache_resource
def load_models():
    det_weights = torch.load(HERE / "detector.pth", map_location="cpu", weights_only=True)
    gen_weights = torch.load(HERE / "generator.pth", map_location="cpu", weights_only=True)
    channels = det_weights["net.0.weight"].shape[1]  # 1 = grayscale, 3 = colour
    detector, generator = Detector(channels), Generator(channels)
    detector.load_state_dict(det_weights)
    generator.load_state_dict(gen_weights)
    return detector.eval(), generator.eval(), channels


# ---------- Helpers ----------
def prepare(img, channels):
    """Any image -> uint8 array (32, 32, channels), as in training."""
    img = img.convert("L" if channels == 1 else "RGB")
    if img.size == (28, 28):  # original Fashion-MNIST size: pad, as in training
        padded = Image.new(img.mode, (IMG_SIZE, IMG_SIZE))
        padded.paste(img, (2, 2))
        img = padded
    side = min(img.size)
    left, top = (img.width - side) // 2, (img.height - side) // 2
    img = img.crop((left, top, left + side, top + side))
    if img.size != (IMG_SIZE, IMG_SIZE):
        img = img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)
    return np.array(img).reshape(IMG_SIZE, IMG_SIZE, channels)


@torch.no_grad()
def prob_real(detector, arr):
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    return torch.sigmoid(detector(x)).item()


@torch.no_grad()
def generate(generator, n):
    out = generator(torch.randn(n, LATENT_DIM, 1, 1))
    return ((out + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def enlarge(arr, size=256):
    return Image.fromarray(arr.squeeze()).resize((size, size), Image.NEAREST)


def verdict(p):
    return ("REAL" if p > 0.5 else "FAKE"), max(p, 1 - p)


# ---------- Page ----------
st.title("Real or fake?")
st.write("A DCGAN learned to create fake images. A second CNN tells them apart from real dataset images.")

missing = [f for f in ("detector.pth", "generator.pth") if not (HERE / f).exists()]
if missing:
    st.error("Missing from the repository: " + ", ".join(missing) + ". Upload next to app.py.")
    st.stop()

detector, generator, channels = load_models()
tab_detect, tab_generate = st.tabs(["Detect an image", "Generate fakes"])

with tab_detect:
    samples = sorted(HERE.glob("real_[0-9].png")) + sorted(HERE.glob("fake_[0-9].png"))
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    choice = None
    if samples:
        choice = st.selectbox("Or try a sample", samples, index=None, format_func=lambda p: p.name,
                              placeholder="Choose a sample image")
    source = upload or choice
    if source:
        try:
            arr = prepare(Image.open(source), channels)
        except Exception:
            st.error("That file could not be read as an image.")
        else:
            label, confidence = verdict(prob_real(detector, arr))
            st.image(enlarge(arr), caption="What the model sees (32 x 32 pixels)")
            (st.success if label == "REAL" else st.error)(f"Prediction: {label} ({confidence:.1%} confident)")
    st.caption("Works only for images like the training dataset. It cannot judge ordinary photos "
               "or images from other AI generators.")

with tab_generate:
    if st.button("Generate 8 fake images", type="primary"):
        st.session_state.fakes = generate(generator, 8)
    if "fakes" in st.session_state:
        cols = st.columns(4)
        for i, arr in enumerate(st.session_state.fakes):
            label, confidence = verdict(prob_real(detector, arr))
            cols[i % 4].image(enlarge(arr, 160), caption=f"Detector says {label} ({confidence:.0%})")
