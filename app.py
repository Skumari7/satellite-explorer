import torch
import streamlit as st
from PIL import Image
from torchvision import models

NAMES = ["Annual Crop", "Forest", "Herbaceous Vegetation", "Highway",
         "Industrial Buildings", "Pasture", "Permanent Crop",
         "Residential Buildings", "River", "SeaLake"]

@st.cache_resource
def load():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(NAMES))
    model.fc.load_state_dict(torch.load("fc.pth", map_location="cpu"))
    model.eval()
    return model, weights.transforms()

model, prep = load()

st.title("Satellite Explorer")
st.write("Classifies Sentinel-2 satellite image patches into 10 land types (EuroSAT, ResNet18).")

file = st.file_uploader("Upload a satellite image", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    with torch.no_grad():
        probs = model(prep(img).unsqueeze(0)).softmax(1)[0]
    st.subheader("Prediction")
    for p, n in sorted(zip(probs.tolist(), NAMES), reverse=True)[:3]:
        st.write(f"**{n}**: {p:.0%}")
        st.progress(p)
    st.caption("Scores are uncalibrated model outputs, not real-world probabilities.")
