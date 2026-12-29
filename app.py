
import json
import logging
import streamlit as st
import torch

from pathlib import Path
from PIL import Image
from torchvision import transforms

from src.model import PlantCNN
from src.llm import explain_disease



#Project Paths


BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "plant_cnn.pth"

CLASS_NAMES_PATH = BASE_DIR / "src" / "class_names.json"






logging.basicConfig(
    filename=str(BASE_DIR / "log.log"),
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

IMG_SIZE = (128, 128)
NUM_CLASSES = 38

logger.info("Application running on: %s", DEVICE)



#Load Class Names


if not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}"
    )

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

if not isinstance(class_names, list):
    raise ValueError("class_names.json must contain a JSON list.")

if len(class_names) != NUM_CLASSES:
    raise ValueError(
        f"Expected {NUM_CLASSES} classes, found {len(class_names)}."
    )

logger.info("Loaded %d disease classes.", len(class_names))



# Image Transformation


transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor()
])



#Load Trained CNN Model


@st.cache_resource
def load_model():

    logger.info("Loading trained CNN model.")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    try:

        model = PlantCNN(num_classes=NUM_CLASSES)

        state_dict = torch.load(
            MODEL_PATH,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(state_dict)

        model.to(DEVICE)
        model.eval()

        logger.info(
            "Model loaded successfully on %s.",
            DEVICE
        )

        return model

    except Exception:

        logger.exception("Failed to load CNN model.")
        raise



# Image Prediction


def predict_image(image, model):

    logger.info("Starting image prediction.")

    image = image.convert("RGB")

    image_tensor = transform(image)

    image_tensor = image_tensor.unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        if outputs.shape[1] != len(class_names):
            raise ValueError(
                f"Model outputs {outputs.shape[1]} classes, "
                f"but {len(class_names)} class names were loaded."
            )

        probabilities = torch.softmax(
            outputs,
            dim=1
        )

        confidence, predicted_class = torch.max(
            probabilities,
            dim=1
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





uploaded_file = st.file_uploader(
    "Upload a Leaf Image",
    type=["jpg", "jpeg", "png"]
)


if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Plant Image",
        width=350
    )

    if st.button("Predict Disease"):

        with st.spinner("Analyzing plant image..."):

            try:

                model = load_model()

                predicted_name, confidence = predict_image(
                    image,
                    model
                )

                st.session_state["prediction"] = predicted_name
                st.session_state["confidence"] = confidence
                st.session_state["image_name"] = uploaded_file.name

            except Exception:

                logger.exception("Image prediction failed.")

                st.error(
                    "Prediction failed. Please check the application logs."
                )


    
    # Display Prediction
    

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

            st.warning(
                "The model has low confidence. "
                "The prediction may be unreliable."
            )

            logger.warning(
                "Low prediction confidence: %.2f%%",
                confidence
            )
        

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
                            "Sending disease question to LLM: %s",
                            predicted_name
                        )

                        answer = explain_disease(
                            predicted_name,
                            user_input
                        )

                        st.subheader("AI Explanation")

                        st.markdown(answer)

                        logger.info(
                            "LLM explanation generated successfully."
                        )

                    except Exception:

                        logger.exception(
                            "LLM explanation generation failed."
                        )

                        st.error(
                            "AI explanation failed. "
                            "Please check the application logs."
                        )
