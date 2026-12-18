import time
import torch
import streamlit as st
from PIL import Image
from torchvision import models
from google import genai

NAMES = ["Annual Crop", "Forest", "Herbaceous Vegetation", "Highway",
         "Industrial Buildings", "Pasture", "Permanent Crop",
         "Residential Buildings", "River", "SeaLake"]
MAX_QUESTIONS = 5

@st.cache_resource
def load():
    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Linear(model.fc.in_features, len(NAMES))
    model.fc.load_state_dict(torch.load("fc.pth", map_location="cpu"))
    model.eval()
    return model, weights.transforms()

@st.cache_resource
def get_llm():
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    for m in client.models.list():
        n = m.name.removeprefix("models/")
        if "gemini" not in n or "flash" not in n or any(
                w in n for w in ["image", "tts", "audio", "live"]):
            continue
        try:
            client.models.generate_content(model=n, contents="hi")
            return client, n
        except Exception:
            pass
    raise RuntimeError("No Gemini model available right now")

def ask(client, model_name, found, history, question):
    past = "\n".join(f"{m['role']}: {m['content']}" for m in history[-6:])
    prompt = f"""You are Satellite Explorer, a remote sensing assistant.
A land-use classifier predicted: {found}.
You cannot see the image, only these predictions. The percentages are
uncalibrated model scores, so never describe them as real-world chances.
Land type alone cannot establish flood risk, population or safety. If asked,
say what data would be needed. Don't invent a location or other details.
Conversation so far: {past}
User: {question}"""
    for attempt in range(3):
        try:
            return client.models.generate_content(model=model_name, contents=prompt).text
        except Exception as e:
            if "503" not in str(e) or attempt == 2:
                raise
            time.sleep(4 * 2 ** attempt)

model, prep = load()

st.title("Satellite Explorer")
st.write("Classifies Sentinel-2 satellite image patches into 10 land types (EuroSAT, ResNet18), "
         "and a Gemini chatbot explains the result.")

file = st.file_uploader("Upload a satellite image", type=["png", "jpg", "jpeg"])
if file:
    img = Image.open(file).convert("RGB")
    st.image(img, width=300)
    with torch.no_grad():
        probs = model(prep(img).unsqueeze(0)).softmax(1)[0]
    top = sorted(zip(probs.tolist(), NAMES), reverse=True)[:3]
    st.subheader("Prediction")
    for p, n in top:
        st.write(f"**{n}**: {p:.0%}")
        st.progress(p)
    st.caption("Scores are uncalibrated model outputs, not real-world probabilities.")
    found = ", ".join(f"{n} ({p:.0%})" for p, n in top)

    if st.session_state.get("file_id") != file.file_id:
        st.session_state.update(file_id=file.file_id, messages=[], asked=0)

    st.subheader("Ask about this image")
    for m in st.session_state.messages:
        st.chat_message(m["role"]).write(m["content"])

    if st.session_state.asked >= MAX_QUESTIONS:
        st.info(f"Demo limit reached ({MAX_QUESTIONS} questions per image). Upload another image to continue.")
    elif q := st.chat_input("e.g. What type of land is this?"):
        st.chat_message("user").write(q)
        try:
            client, model_name = get_llm()
            answer = ask(client, model_name, found, st.session_state.messages, q)
        except Exception:
            answer = "The chatbot is busy or unavailable right now. Please try again in a minute."
        st.chat_message("assistant").write(answer)
        st.session_state.messages += [{"role": "user", "content": q},
                                      {"role": "assistant", "content": answer}]
        st.session_state.asked += 1
