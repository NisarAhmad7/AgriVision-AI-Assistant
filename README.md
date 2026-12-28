# AgriVision AI Assistant 🌱

An end-to-end plant disease detection and agricultural assistance application built with PyTorch, FastAPI, Streamlit, LangChain, and Groq.

AgriVision classifies plant leaf images using a custom CNN and provides multilingual explanations, disease management guidance, and prevention recommendations through an LLM-powered assistant.

The project includes model training, inference, automated testing, logging, REST API endpoints, Docker deployment, and GitHub Actions CI.

## Project Status

![CI](https://github.com/NisarAhmad7/AgriVision-AI-Assistant/actions/workflows/ci.yml/badge.svg)
- [Demo Video](https://drive.google.com/file/d/1No_QPJFuuUGWFO6L4yEIpipuUbMXjQ6R/view?usp=drive_link)
- [GitHub Actions](https://github.com/NisarAhmad7/AgriVision-AI-Assistant/actions)
- [Docker Hub](https://hub.docker.com/r/YOUR_USERNAME/agrivision-ai-assistant)

## Key Features

- Custom PyTorch CNN for 38 plant leaf classes.
- Healthy and diseased leaf classification.
- Prediction confidence and low-confidence warnings in Streamlit.
- AI-generated disease explanations and management guidance.
- English, Persian (Dari), and Pashto responses.
- FastAPI REST API with interactive Swagger documentation.
- Automated unit tests using pytest.
- Application and error logging using Python logging.
- Docker containerization and GitHub Actions CI.

## System Architecture

```text
Plant Leaf Image
       |
       v
Image Preprocessing (RGB, 128 x 128, Tensor)
       |
       v
PyTorch CNN
       |
       v
Predicted Class + Confidence
       |
       +--------------------------+
       |                          |
       v                          v
Streamlit / FastAPI       Prediction + User Question
                                  |
                                  v
                          LangChain + Groq LLM
                                  |
                                  v
                        Explanation and Guidance
```

## Tech Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | CNN, Pillow |
| Data Processing | Pandas, NumPy, Scikit-learn |
| LLM | `openai/gpt-oss-120b` via Groq |
| LLM Framework | LangChain |
| Web Interface | Streamlit |
| REST API | FastAPI, Pydantic |
| Testing | pytest |
| Logging | Python logging |
| Containerization | Docker |
| CI | GitHub Actions |

## Project Structure

```text
AgriVision-AI-Assistant/
├── .github/
│   └── workflows/
│       └── ci.yml
├── dataset/
│   └── color/
├── eda/
│   └── EDA.ipynb
├── images/
│   ├── confident.png
│   ├── healthy.png
│   ├── Response.png
│   ├── Response2.png
│   ├── fastapi.png
│   ├── pytest.png
│   ├── github-actions.png
│   └── dockerhub.png
├── models/
│   └── plant_cnn.pth
├── reports/
│   └── report.md
├── src/
│   ├── data_preprocessing.py
│   ├── dataset.py
│   ├── model.py
│   ├── train.py
│   ├── test.py
│   └── llm.py
├── tests/
│   └── ...
├── app.py
├── api.py
├── Dockerfile
├── .env.example
├── .gitignore
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

The project uses the [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), which contains healthy and diseased plant leaf images.

### Dataset Split

| Split | Percentage | Images |
|---|---:|---:|
| Training | 80% | 4,000 |
| Validation | 10% | 500 |
| Testing | 10% | 500 |
| Total | 100% | 5,000 |

### Preprocessing

- Collect image paths and extract class labels.
- Encode labels using `LabelEncoder`.
- Sample up to 5,000 images with a fixed random seed.
- Use stratified splitting for training, validation, and testing.
- Convert images to RGB and resize to 128 × 128.
- Convert images to PyTorch tensors.

## CNN Model

The custom `PlantCNN` uses four convolutional blocks with batch normalization, ReLU, and max pooling, followed by adaptive average pooling and a fully connected classifier with dropout.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | PlantCNN |
| Classes | 38 |
| Image Size | 128 × 128 |
| Batch Size | 32 |
| Epochs | 25 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Device | CPU / CUDA |

### Model Performance

| Metric | Accuracy |
|---|---:|
| Training Accuracy | 93.15% |
| Validation Accuracy | 88.34% |

The training and validation accuracy gap suggests room for improved generalization. See the [project report](reports/report.md) for detailed experiments and analysis.

The best checkpoint is saved according to validation accuracy:

```text
models/plant_cnn.pth
```

## AI Assistant

The CNN performs image classification. The LLM receives the predicted class and the user's question, not the image itself.

The assistant provides:

- Disease descriptions, possible causes, and symptoms.
- Treatment and management guidance.
- Prevention recommendations.
- Practical agricultural advice.
- Multilingual responses.

### Safety and Limitations

Predictions are not confirmed diagnoses. The assistant is instructed to acknowledge uncertainty and avoid unsafe chemical dosage recommendations. Softmax confidence is not a calibrated measure of diagnostic certainty. Consult a qualified agricultural specialist before applying treatments.

## Application Screenshots

### Plant Disease Detection

![Disease prediction](images/confident.png)

### Healthy Leaf Detection

![Healthy leaf](images/healthy.png)

### Prediction Confidence

![Prediction confidence](images/Response.png)

### AI Disease Explanation

![AI explanation](images/Response2.png)

## FastAPI REST API

The API exposes endpoints for image prediction, AI explanations, and application health.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application health |
| POST | `/predict` | Upload a leaf image |
| POST | `/ask` | Ask about a predicted disease |
| GET | `/docs` | Swagger UI |

### Swagger UI

![FastAPI Swagger](images/fastapi.png)
### API Response
![FastAPI Swagger](images/respoonse.png)
### Example: Ask the AI Assistant

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"prediction":"Tomato___Early_blight","question":"How can I manage this disease?"}'
```

### Example: Image Prediction

```bash
curl -X POST http://localhost:8000/predict \
  -F "file=@leaf.jpg"
```

## Automated Testing

The project uses pytest to verify model behavior, data processing, training, LLM integration, and API functionality.

Run the test suite from the project root:

```bash
python -m pytest tests/ -v
```

### Test Results

![Pytest results](images/pytest.png)

## Logging

Python's `logging` module records application events and exceptions across the project.

- Dataset loading and preprocessing.
- Model initialization and training metrics.
- Prediction results and confidence.
- LLM requests and failures.
- API requests and errors.

Example log format:

```text
2026-01-01 10:00:00 | INFO | src.model | PlantCNN initialized successfully.
```

Log files should remain local and should not be committed to Git.

## GitHub Actions CI

The CI workflow automates project checks on GitHub. View workflow runs and test results in the [Actions tab](https://github.com/NisarAhmad7/AgriVision-AI-Assistant/actions).

![GitHub Actions workflow](images/github-actions.png)

## Docker

Docker packages the application and its dependencies into a portable container.

### Build the Image

```bash
docker build -t agrivision-ai-assistant .
```

### Run the Container

For the Streamlit application, if the Dockerfile exposes port 8501:

```bash
docker run --rm -p 8501:8501 --env-file .env agrivision-ai-assistant
```

Ensure the model weights and class names are available inside the container. If they are not included in the image, mount the required files or directories.

### Docker Hub

[View Docker Hub Repository](https://hub.docker.com/r/YOUR_USERNAME/agrivision-ai-assistant)

![Docker Hub repository](images/dockerhub.png)

## Installation

### Prerequisites

- Python 3.10+
- pip
- [Groq API key](https://console.groq.com/keys)
- PlantVillage dataset and trained model weights
- Docker (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/NisarAhmad7/AgriVision-AI-Assistant.git
cd AgriVision-AI-Assistant
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
PLANT_DATASET_DIR=dataset/color
```

Never commit API keys or `.env` files.

### 5. Prepare Dataset and Model

Download the dataset and extract the class folders into `dataset/color/`.

Update the dataset path in `src/data_preprocessing.py` if it is hardcoded. Ensure the same class ordering is used during training and inference.

Train the model or provide compatible weights at `models/plant_cnn.pth`.

## Run Locally

### Train the Model

```bash
python src/train.py
```

### Start Streamlit

```bash
streamlit run app.py
```

Open http://localhost:8501.

### Start FastAPI

```bash
uvicorn api:app --reload
```

Open http://localhost:8000/docs.

## How to Use

1. Upload a plant leaf image.
2. Click **Predict Disease**.
3. Review the predicted class and confidence.
4. Enter a question about the prediction.
5. Click **Ask AI** for an explanation.

## Project Report

See [reports/report.md](reports/report.md) for:

- Exploratory data analysis.
- Model architecture and training experiments.
- Evaluation metrics and confusion matrix.
- Error analysis and limitations.
- Future research and improvements.

## Future Improvements

- Add data augmentation and transfer learning.
- Evaluate on real-world leaf images.
- Add Grad-CAM explainability.
- Save class mappings with model artifacts.
- Integrate trusted agricultural knowledge sources.
- Deploy a public application.

## Author

**Nisar Ahmad Zamani**  
AI/ML Engineer | Deep Learning | NLP | Agentic AI

- [GitHub](https://github.com/NisarAhmad7)
- [LinkedIn](https://www.linkedin.com/in/nisar-ahmad-zamani-7b10b63a9/)

## License

See [LICENSE](LICENSE) for details.