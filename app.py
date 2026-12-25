
import os
import streamlit as st
import torch
import torch.nn.functional as F
import logging

from PIL import Image
from torchvision import transforms
from pathlib import Path

from src.model import PlantCNN
from src.llm import explain_disease



# Logging Configuration
logging.basicConfig(
    filename="log.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)

logger.info("PlantVillage AI application started.")



# Configuration


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_PATH = Path("models/plant_cnn.pth")

DATASET_DIR = Path(
    os.getenv("PLANT_DATASET_DIR", "color")
)

IMG_SIZE = (128, 128)
NUM_CLASSES = 38


class_names = sorted([
    folder.name
    for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
])

logger.info("Loaded %d disease classes.", len(class_names))



# Image Transformation


transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])



# Load Saved Model

@st.cache_resource
def load_model():

    logger.info("Loading trained CNN model.")

    try:

        model = PlantCNN(num_classes=NUM_CLASSES)

        model.load_state_dict(
            torch.load(
                MODEL_PATH,
                map_location=DEVICE
            )
        )

        model.to(DEVICE)
        model.eval()

        logger.info("Model loaded successfully on %s.", DEVICE)

        return model

    except Exception:

        logger.exception("Failed to load CNN model.")
        raise



# Prediction Function


def predict_image(image, model):

    logger.info("Starting image prediction.")

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs, dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities, dim=1
        )

    predicted_index = predicted_class.item()

    predicted_name = class_names[predicted_index]

    confidence_score = confidence.item() * 100

    logger.info(
        "Prediction completed: %s | Confidence: %.2f%%",
        predicted_name,
        confidence_score
    )

    return predicted_name, confidence_score



# Streamlit Interface


st.set_page_config(
    page_title="PlantVillage AI",
    page_icon="🌿",
    layout="centered"
)

st.title("🌿 PlantVillage AI Assistant")

st.write(
    "Upload a plant leaf image to detect its disease "
    "and ask AI for more information."
)

st.caption(f"Running on: {DEVICE}")



# Upload Image


uploaded_file = st.file_uploader(
    "Upload a Leaf Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded Plant Image",
        width=350
    )

    if st.button("Predict Disease"):

        if len(class_names) != NUM_CLASSES:

            logger.error(
                "Class count mismatch. Expected %d, found %d.",
                NUM_CLASSES,
                len(class_names)
            )

            st.error(
                f"Expected 38 classes, found {len(class_names)}. "
                "Check your dataset folder."
            )

        elif not MODEL_PATH.exists():

            logger.error("Model file not found: %s", MODEL_PATH)

            st.error("Trained model file not found!")

        else:

            with st.spinner("Analyzing image..."):

                try:

                    model = load_model()

                    predicted_name, confidence = predict_image(
                        image, model
                    )

                    st.session_state["prediction"] = predicted_name
                    st.session_state["confidence"] = confidence
                    st.session_state["image_name"] = uploaded_file.name

                except Exception:

                    logger.exception("Image prediction failed.")

                    st.error(
                        "An error occurred during prediction. "
                        "Please check the application logs."
                    )


    
    # Prediction Result
    

    if (
        "prediction" in st.session_state
        and st.session_state.get("image_name") == uploaded_file.name
    ):

        predicted_name = st.session_state["prediction"]
        confidence = st.session_state["confidence"]

        st.divider()

        st.success("Prediction Completed!")

        st.subheader("Prediction Result")

        st.write(f"**Disease:** {predicted_name}")

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        if confidence < 60:

            logger.warning(
                "Low prediction confidence: %.2f%%",
                confidence
            )

            st.warning(
                "The model has low confidence. "
                "The prediction may be unreliable."
            )


        
        # LLM Assistant

        st.divider()

        st.subheader("AI Plant Disease Assistant")

        user_input = st.text_area(
            "Ask anything about this disease:",
            placeholder=(
                "Example: How can I treat this disease?\n"
                "مثلاً: چگونه این بیماری را درمان کنم؟"
            )
        )

        if st.button("💬 Ask AI"):

            if not user_input.strip():

                st.warning("Please enter your question.")

            else:

                with st.spinner(
                    "AI is preparing your explanation..."
                ):

                    try:

                        logger.info(
                            "Sending disease question to LLM for: %s",
                            predicted_name
                        )

                        answer = explain_disease(
                            predicted_name,
                            user_input
                        )

                        logger.info(
                            "LLM explanation generated successfully."
                        )

                        st.subheader("AI Explanation")

                        st.markdown(answer)

                    except Exception:

                        logger.exception(
                            "LLM explanation generation failed."
                        )

                        st.error(
                            "AI explanation failed. "
                            "Please check the application logs."
                        )
