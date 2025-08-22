import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F
import pandas as pd

# --------------------------
# Classes
classes = {
    'cardboard': 'Cardboard',
    'glass': 'Glass',
    'metal': 'Metal',
    'paper': 'Paper',
    'plastic': 'Plastic',
    'trash': 'Trash'
}

recyclable_classes = ['Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic']

# Load model
device = torch.device("cpu")
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(torch.load("waste1_model.pth", map_location=device))
model.eval()

# Transform
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# Prediction function
def predict_image(image, model, threshold=0.75):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        if conf.item() < threshold:
            return "Unknown", conf.item()
        else:
            return list(classes.values())[pred.item()], conf.item()

# --------------------------
# Streamlit UI
st.set_page_config(page_title="Waste Classification", page_icon="♻️", layout="wide")

# Professional title
st.markdown(
    "<h1 style='text-align: center; background: linear-gradient(to right, #4CAF50, #1E88E5); "
    "color: white; padding: 15px; border-radius: 10px;'>♻️ Waste Classification</h1>", 
    unsafe_allow_html=True
)
st.write("Upload one or more images to classify them as **Plastic, Paper, Metal, Glass, Cardboard, Trash**, or **Unknown**.")

# Upload images
uploaded_files = st.file_uploader("Upload image(s)", type=["jpg","png","jpeg"], accept_multiple_files=True)

results = []
if uploaded_files:
    cols = st.columns(3)  # grid layout

    for idx, uploaded_file in enumerate(uploaded_files):
        image = Image.open(uploaded_file).convert("RGB")
        label, confidence = predict_image(image, model, threshold=0.75)

        # Show image in grid with updated parameter
        with cols[idx % 3]:
            st.image(image, caption=f"Prediction: {label} ({confidence*100:.1f}%)", use_container_width=True)
            
            # Colored confidence bar
            conf_percent = int(confidence * 100)
            if conf_percent >= 75:
                st.progress(conf_percent)
            elif conf_percent >= 50:
                st.progress(conf_percent)
            else:
                st.progress(conf_percent)

            # Recycle advisor
            if label in recyclable_classes:
                st.success("Recyclable: ✅ Can be recycled")
            elif label == "Unknown":
                st.warning("Unknown: ⚠️ Cannot determine. Handle safely")
            else:
                st.info("Non-recyclable: ℹ️ Dispose safely")

        results.append({"Filename": uploaded_file.name, "Prediction": label, "Confidence": round(confidence,2)})

    # Convert to DataFrame
    df = pd.DataFrame(results)
    st.subheader("Prediction Results")
    st.dataframe(df, use_container_width=True)

    # Summary statistics
    st.subheader("Summary")
    st.write(f"Total Images: {len(df)}")
    st.write(f"Recyclable Items: {df[df['Prediction'].isin(recyclable_classes)].shape[0]}")
    st.write(f"Non-recyclable Items: {df[df['Prediction'].isin(['Trash'])].shape[0]}")
    st.write(f"Unknown Items: {df[df['Prediction']=='Unknown'].shape[0]}")

    # Download CSV
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download Results CSV", csv, "predictions.csv", "text/csv")

    # Class distribution chart
    st.subheader("Class Distribution")
    st.bar_chart(df["Prediction"].value_counts())
