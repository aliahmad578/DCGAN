"""DCGAN demo: make fakes from an uploaded image, then detect real vs fake."""
import io
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageOps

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
def photo_to_dataset_style(img):
    """Ordinary photo -> 32x32 grayscale, bright object on black, like Fashion-MNIST."""
    img = img.convert("L")
    img.thumbnail((512, 512))
    a = np.asarray(img, dtype=np.float32)
    background = np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]))
    if background > 127:  # light background: make a negative, as the dataset authors did
        a, background = 255 - a, 255 - background
    a = np.clip(a - background, 0, None)
    a *= 255 / max(a.max(), 1)
    rows, cols = np.where((a > 40).mean(1) > 0.01)[0], np.where((a > 40).mean(0) > 0.01)[0]
    if len(rows) and len(cols):  # trim the empty border
        a = a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    obj = Image.fromarray(a.astype(np.uint8))
    scale = 28 / max(obj.size)
    obj = obj.resize((max(1, round(obj.width * scale)), max(1, round(obj.height * scale))), Image.LANCZOS)
    out = Image.new("L", (IMG_SIZE, IMG_SIZE))
    out.paste(obj, ((IMG_SIZE - obj.width) // 2, (IMG_SIZE - obj.height) // 2))
    return out


def prepare(img, channels):
    """Any image -> uint8 array (32, 32, channels). 28x28 and 32x32 files are kept pixel for pixel."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):  # transparent areas become white
        img = img.convert("RGBA")
        img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    if img.size == (28, 28):
        img = ImageOps.expand(img.convert("L" if channels == 1 else "RGB"), 2)
    elif img.size != (IMG_SIZE, IMG_SIZE):
        img = photo_to_dataset_style(img) if channels == 1 else ImageOps.fit(img.convert("RGB"), (IMG_SIZE, IMG_SIZE))
    return np.array(img.convert("L" if channels == 1 else "RGB")).reshape(IMG_SIZE, IMG_SIZE, channels)


@torch.no_grad()
def prob_real(detector, arr):
    x = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    return torch.sigmoid(detector(x)).item()


@torch.no_grad()
def generate(generator, z):
    out = generator(z)
    return ((out + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()


def find_noise(generator, arr, steps=200, starts=16):
    """GAN inversion: search for the noise vector whose generated image is closest to arr."""
    generator.requires_grad_(False)
    target = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 127.5 - 1
    z = torch.randn(starts, LATENT_DIM, 1, 1, requires_grad=True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(steps):
        error = ((generator(z) - target) ** 2).mean((1, 2, 3))
        loss = (error + 0.002 * (z ** 2).mean((1, 2, 3))).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        error = ((generator(z) - target) ** 2).mean((1, 2, 3))
    return z[error.argmin()].detach()[None]


def vary(z, amount, n=8):
    """The closest match first, then n-1 variations made by mixing in fresh noise."""
    mixed = (1 - amount ** 2) ** 0.5 * z + amount * torch.randn(n - 1, LATENT_DIM, 1, 1)
    return torch.cat([z, mixed])


def enlarge(arr, size=256):
    return Image.fromarray(arr.squeeze()).resize((size, size), Image.NEAREST)


def png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr.squeeze()).save(buf, "PNG")
    return buf.getvalue()


def verdict(p):
    return ("REAL" if p > 0.5 else "FAKE"), max(p, 1 - p)


# ---------- Page ----------
st.title("Real or fake?")
st.write("Give the DCGAN an image, let it create fake versions, then test them in the detector.")

missing = [f for f in ("detector.pth", "generator.pth") if not (HERE / f).exists()]
if missing:
    st.error("Missing from the repository: " + ", ".join(missing) + ". Upload next to app.py.")
    st.stop()

detector, generator, channels = load_models()
tab_make, tab_detect, tab_random = st.tabs(["1. Make fakes from my image", "2. Detect real or fake", "Random fakes"])

with tab_make:
    photo = st.file_uploader("Upload an image of one clothing item, shoe or bag on a plain background",
                             type=["png", "jpg", "jpeg"], key="photo")
    amount = st.slider("How different should the fakes be?", 0.1, 0.9, 0.3, 0.1)
    if photo and st.button("Generate fakes from my image", type="primary"):
        try:
            arr = prepare(Image.open(photo), channels)
        except Exception:
            st.error("That file could not be read as an image.")
        else:
            with st.spinner("Finding the closest image the DCGAN can make..."):
                fakes = generate(generator, vary(find_noise(generator, arr), amount))
            st.session_state.mine = (arr, fakes)
    if "mine" in st.session_state:
        arr, fakes = st.session_state.mine
        st.image(enlarge(arr, 160), caption="Your image as the model sees it")
        st.subheader("Fakes made by the DCGAN")
        for start in (0, 4):
            cols = st.columns(4)
            for i in range(start, start + 4):
                cols[i % 4].image(enlarge(fakes[i], 160), caption=f"Fake {i + 1}" + (" (closest)" if i == 0 else ""))
                cols[i % 4].download_button("Download", png_bytes(fakes[i]), f"my_fake_{i + 1}.png", "image/png", key=f"dl{i}")
        st.info("Next: open tab 2. Upload a downloaded fake, or pick it from the list there.")

with tab_detect:
    options = {}
    if "mine" in st.session_state:
        options.update({f"My fake {i + 1}": f for i, f in enumerate(st.session_state.mine[1])})
    for p in sorted(HERE.glob("real_[0-9].png")) + sorted(HERE.glob("fake_[0-9].png")):
        options[f"Sample {p.name}"] = p
    upload = st.file_uploader("Upload an image to check", type=["png", "jpg", "jpeg"], key="check")
    choice = st.selectbox("Or pick one", list(options), index=None, placeholder="Choose an image") if options else None
    if upload and choice:
        st.caption("Checking the uploaded file. Remove it to use the list.")
    source = upload or (options[choice] if choice else None)
    if source is not None:
        try:
            arr = source if isinstance(source, np.ndarray) else prepare(Image.open(source), channels)
        except Exception:
            st.error("That file could not be read as an image.")
        else:
            label, confidence = verdict(prob_real(detector, arr))
            st.image(enlarge(arr), caption="What the model sees (32 x 32 pixels)")
            (st.success if label == "REAL" else st.error)(f"Prediction: {label} ({confidence:.1%} confident)")
    st.caption("Reliable only for images from the training dataset and fakes from this DCGAN. "
               "An ordinary photo may be called FAKE even though it is real.")

with tab_random:
    if st.button("Generate 8 random fakes"):
        st.session_state.fakes = generate(generator, torch.randn(8, LATENT_DIM, 1, 1))
    if "fakes" in st.session_state:
        cols = st.columns(4)
        for i, arr in enumerate(st.session_state.fakes):
            label, confidence = verdict(prob_real(detector, arr))
            cols[i % 4].image(enlarge(arr, 160), caption=f"Detector says {label} ({confidence:.0%})")
