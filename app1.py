# app_resnet.py
import streamlit as st
import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

device = torch.device("cpu")
# ==============================
# Load ResNet Model
# ==============================
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 6)
model.load_state_dict(torch.load("resnet_garbage.pth", map_location=device))
model.eval()

CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
# ==============================
# Streamlit UI
# ==============================
st.title("Garbage Classification (ResNet18)")
st.write("Upload waste image for classification")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

# ==============================
# Prediction
# ==============================
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, width=300)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    img_tensor = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
        pred = output.argmax(1).item()

    st.subheader(f"Predicted: {CLASSES[pred]}")