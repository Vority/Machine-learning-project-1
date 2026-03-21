from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, ImageDraw
from torchvision import models


@dataclass
class AnalysisResult:
    estimated_findings: int
    hotspots: List[Tuple[int, int]]
    confidence: float
    proposed_label: str


@dataclass
class DogCatPrediction:
    label: str
    confidence: float
    model_source: str


DOG_CAT_MODEL_CUSTOM = "Egen modell"
DOG_CAT_MODEL_RESNET = "ResNet18 (ImageNet)"


def get_dog_cat_model_path() -> Path:
    return Path(__file__).resolve().parents[1] / "models" / "saved_models" / "cats_vs_dogs_demo.pt"


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * (64 // 8) * (64 // 8), 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


@st.cache_resource
def load_dog_cat_model() -> tuple[nn.Module, str]:
    model_path = get_dog_cat_model_path()
    if not model_path.exists():
        raise FileNotFoundError(f"Fant ikke modellfil: {model_path}")

    model = SimpleCNN()
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()
    return model, "Egen trent demo-modell (02_cats_vs_dogs)"


@st.cache_resource
def load_resnet18_model() -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.eval()
    return model


def predict_dog_or_cat_custom(image: Image.Image) -> DogCatPrediction:
    model, source = load_dog_cat_model()
    image_array = np.array(image.convert("RGB").resize((64, 64)), dtype=np.float32) / 255.0
    image_array = (image_array - 0.5) / 0.5
    x = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)
    classes = ["katt", "hund"]
    idx = int(torch.argmax(probs).item())
    confidence = float(probs[idx].item())
    return DogCatPrediction(label=classes[idx], confidence=confidence, model_source=source)


def predict_dog_or_cat_resnet(image: Image.Image) -> DogCatPrediction:
    model = load_resnet18_model()
    weights = models.ResNet18_Weights.DEFAULT
    preprocess = weights.transforms()
    x = preprocess(image.convert("RGB")).unsqueeze(0)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    cat_ids = [281, 282, 283, 284, 285]
    dog_ids = list(range(151, 269))

    cat_prob = float(probs[cat_ids].sum().item())
    dog_prob = float(probs[dog_ids].sum().item())

    if dog_prob >= cat_prob:
        return DogCatPrediction(label="hund", confidence=dog_prob, model_source="ResNet18 (ImageNet)")
    return DogCatPrediction(label="katt", confidence=cat_prob, model_source="ResNet18 (ImageNet)")


def detect_hotspots(image: Image.Image, max_spots: int = 4) -> List[Tuple[int, int]]:
    gray = np.array(image.convert("L"), dtype=np.float32)
    h, w = gray.shape
    if h < 10 or w < 10:
        return []

    threshold = np.percentile(gray, 98)
    ys, xs = np.where(gray >= threshold)
    if len(xs) == 0:
        return []

    values = gray[ys, xs]
    order = np.argsort(values)[::-1]
    xs = xs[order]
    ys = ys[order]

    min_dist = max(16, int(min(h, w) * 0.08))
    spots: List[Tuple[int, int]] = []

    for x, y in zip(xs, ys):
        if all((x - sx) ** 2 + (y - sy) ** 2 >= min_dist**2 for sx, sy in spots):
            spots.append((int(x), int(y)))
            if len(spots) >= max_spots:
                break

    return spots


def analyze_image(image: Image.Image, target_condition: str) -> AnalysisResult:
    hotspots = detect_hotspots(image)
    findings = len(hotspots)
    base_conf = 0.58 + min(findings, 3) * 0.08
    confidence = float(min(base_conf, 0.86))

    if findings == 0:
        label = f"Ingen tydelige funn relatert til {target_condition.lower()}"
    elif findings == 1:
        label = f"Mulig funn relatert til {target_condition.lower()}"
    else:
        label = f"Flere mulige funn relatert til {target_condition.lower()}"

    return AnalysisResult(
        estimated_findings=findings,
        hotspots=hotspots,
        confidence=confidence,
        proposed_label=label,
    )


def overlay_hotspots(image: Image.Image, hotspots: List[Tuple[int, int]]) -> Image.Image:
    out = image.convert("RGB").copy()
    draw = ImageDraw.Draw(out)
    radius = max(12, int(min(out.size) * 0.03))

    for index, (x, y) in enumerate(hotspots, start=1):
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(255, 0, 0), width=3)
        draw.text((x + radius + 2, y - radius), f"F{index}", fill=(255, 0, 0))

    return out


def main() -> None:
    st.set_page_config(page_title="Diagno", layout="wide")
    st.title("Diagno")
    st.caption("Demo for møte. Ikke ment for klinisk bruk.")

    with st.sidebar:
        st.header("Innstillinger")
        condition = st.selectbox(
            "Måltilstand",
            [
                "Hjernesvulst",
                "Lungekreft",
                "Brystkreft",
                "Annet",
                "Hund eller katt"
            ],
        )
        dog_cat_model_choice = DOG_CAT_MODEL_CUSTOM
        if condition == "Hund eller katt":
            dog_cat_model_choice = st.radio(
                "Modellvalg (demo)",
                [DOG_CAT_MODEL_CUSTOM, DOG_CAT_MODEL_RESNET],
                index=0,
            )
        st.markdown("Denne demoen viser arbeidsflyt: last opp bilde, få foreslått funn og markerte områder.")

    uploaded_file = st.file_uploader("Last opp et bilde", type=["png", "jpg", "jpeg"])

    if uploaded_file is None:
        st.info("Last opp et bilde for å starte analysen.")
        return

    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Originalbilde")
        st.image(image, use_container_width=True)

    if st.button("Analyser bilde", type="primary"):
        if condition == "Hund eller katt":
            if dog_cat_model_choice == DOG_CAT_MODEL_CUSTOM:
                try:
                    prediction = predict_dog_or_cat_custom(image)
                except FileNotFoundError:
                    model_path = get_dog_cat_model_path()
                    st.error("Fant ikke trenet modell for Hund eller katt-modus.")
                    st.info(f"Kjør notebooken og lagre modellen til: {model_path}")
                    st.stop()
            else:
                try:
                    prediction = predict_dog_or_cat_resnet(image)
                except Exception as error:
                    st.error("Kunne ikke laste ResNet18-modellen.")
                    st.info("Sjekk nettverk første gang (for nedlasting av vekter), og prøv igjen.")
                    st.caption(str(error))
                    st.stop()

            with col2:
                st.subheader("Analyseresultat")
                st.image(image.convert("RGB"), use_container_width=True)
                st.metric("Predikert klasse", prediction.label.capitalize())
                st.metric("Confidence", f"{prediction.confidence * 100:.1f}%")
                st.caption(prediction.model_source)
            st.divider()
            st.warning("Denne applikasjonen er en teknisk prototype for dialog og illustrasjon.")
            return

        result = analyze_image(image, condition)
        annotated = overlay_hotspots(image, result.hotspots)

        with col2:
            st.subheader("Analyseresultat")
            st.image(annotated, use_container_width=True)
            st.metric("Estimert antall funn", result.estimated_findings)
            st.metric("Model confidence (demo)", f"{result.confidence * 100:.1f}%")
            st.write(f"Forslag: **{result.proposed_label}**")
            if result.hotspots:
                st.write("Lokasjoner (x, y):")
                st.write(result.hotspots)
            else:
                st.write("Ingen hotspots oppdaget.")

    st.divider()
    st.warning("Denne applikasjonen er en teknisk prototype for dialog og illustrasjon.")


if __name__ == "__main__":
    main()
