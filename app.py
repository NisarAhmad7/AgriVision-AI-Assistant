
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from pathlib import Path

from src.model import PlantCNN


# Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/plant_cnn.pth")

DATASET_DIR = Path(r"I:\Data\plantvillage dataset\color")

IMG_SIZE = (128, 128)
NUM_CLASSES = 38


# Class Names
class_names = sorted([
    folder.name
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
])


# Image Transformation
transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])


# Load Saved Model
@st.cache_resource
def load_model():

    model = PlantCNN(num_classes=NUM_CLASSES)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# Prediction Function
def predict_image(image, model):

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        predicted_class = torch.argmax(
            outputs, dim=1
        )

    predicted_index = predicted_class.item()

    predicted_name = class_names[predicted_index]

    return predicted_name


# Streamlit Interface
st.set_page_config(
    page_title="PlantVillage AI",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 PlantVillage Disease Detection")

st.write(
    "Upload a plant leaf image to predict its disease."
)

st.caption(f"Running on: {DEVICE}")


# Upload Image
uploaded_file = st.file_uploader(
    "Upload a Leaf Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    # Medium Image Size
    st.image(
        image,
        caption="Uploaded Plant Image",
        width=350
    )

    if st.button("Predict Disease"):

        if len(class_names) != NUM_CLASSES:

            st.error(
                f"Expected 38 classes, found {len(class_names)}. "
                "Check your dataset folder."
            )

        elif not MODEL_PATH.exists():

            st.error("Trained model file not found!")

        else:

            with st.spinner("Analyzing image..."):

                model = load_model()

                predicted_name = predict_image(
                    image, model
                )

            # Prediction Result
            st.success("Prediction Completed!")

            st.subheader("Prediction Result")

            st.write(f"**Disease:** {predicted_name}")