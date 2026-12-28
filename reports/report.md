# AgriVision AI Assistant — Technical Report

## 1. Project Overview

AgriVision AI Assistant combines a custom CNN with an LLM-powered assistant to classify plant leaf images and explain the predicted condition.

The project includes a Streamlit interface, a FastAPI REST API, automated tests, logging, Docker containerization, and GitHub Actions CI.

## 2. Dataset and Exploratory Data Analysis

The project uses the [PlantVillage dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset), which contains healthy and diseased plant leaf images.

The preprocessing script samples up to 5,000 images using a fixed random seed of 42. It then uses stratified splitting to preserve class proportions as closely as possible.

| Split | Percentage | Images if 5,000 are sampled |
|---|---:|---:|
| Training | 80% | 4,000 |
| Validation | 10% | 500 |
| Testing | 10% | 500 |

### Preprocessing

1. Collect image paths and extract labels from class folders.
2. Encode labels with `LabelEncoder`.
3. Sample images and split the data.
4. Convert images to RGB, resize to 128 × 128, and convert to tensors.

### EDA

The [EDA notebook](../eda/EDA.ipynb) is the starting point for examining the dataset.

<!-- Add class distribution and sample leaf images here when available. -->
![Class distribution](../images/class-distribution.png) -->

## 3. Model Architecture

`PlantCNN` uses four convolutional blocks. Each block contains convolution, batch normalization, ReLU, and max pooling.

| Block | Output channels |
|---|---:|
| Conv 1 | 32 |
| Conv 2 | 64 |
| Conv 3 | 128 |
| Conv 4 | 256 |

Adaptive average pooling reduces each feature map to one value. The classifier then uses a hidden layer of 128 units, ReLU, dropout of 0.4, and a final layer with 38 outputs.

The model returns logits. During inference, softmax converts them into class scores, and the highest score determines the predicted class.

## 4. Training and Evaluation

| Parameter | Value |
|---|---|
| Image size | 128 × 128 |
| Batch size | 32 |
| Epochs | 25 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Checkpoint | `models/plant_cnn.pth` |

The training script saves the checkpoint whenever validation accuracy improves.

### Reported Results

| Metric | Result |
|---|---:|
| Training accuracy | 93.15% |
| Validation accuracy | 88.34% |
| Test accuracy | Not yet reported |

The training–validation gap is 4.81 percentage points. This suggests room to improve generalization, but the gap alone does not establish overfitting. Evaluate the saved checkpoint on the held-out test set before drawing conclusions about test performance.

## 4. LLM Integration

The CNN predicts the leaf class. The LLM receives the predicted class and the user's question, not the image.

- **Framework:** LangChain
- **Provider:** Groq
- **Model:** `openai/gpt-oss-120b`
- **Temperature:** 0.2

The assistant can explain symptoms, possible causes, management, and prevention in English, Persian (Dari), and Pashto. Its instructions discourage confirmed diagnoses and unsafe chemical dosage advice.

The Streamlit interface warns when the highest softmax score is below 60%. This threshold is a UI rule, not a validated measure of diagnostic reliability.

## 5. Application and API

Streamlit provides image upload, prediction, confidence display, and a question interface.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application status |
| POST | `/predict` | Classify an uploaded image |
| POST | `/ask` | Generate an explanation |

The API caches the model and class names after their first load. The `/health` endpoint reports application status and device selection; it does not verify that the model or dataset is available.

## 6. Automated Testing

The project includes pytest tests for the model, dataset, preprocessing, training, LLM integration, and API.

Run from the repository root:

```bash
python -m pytest tests/ -v
```

Model tests check output shape, configurable class counts, and finite output values.

<!-- Record the actual passed/failed counts and run date here. -->
![Pytest results](../images/pytest.png) -->

## 7. Logging and Deployment

Python logging records preprocessing, training metrics, predictions, LLM requests, and exceptions. The API writes to `api_log.log`; Streamlit writes to `log.log`.

Docker packages the application for container execution. GitHub Actions provides automated CI checks. See the [README](../README.md) for setup commands and repository links.

<!-- Add evidence from your actual workflow and published image. -->
![GitHub Actions run](../images/github-actions.png) -->
![Docker Hub repository](../images/dockerhub.png) -->

## 8. Limitations and Next Experiments

- **Real-world images:** Evaluate on leaves photographed under different lighting and backgrounds.
- **Class mapping:** Save the label mapping with the checkpoint so inference does not depend on dataset folder names.
- **Confidence:** Evaluate calibration and low-confidence errors on held-out data.
- **Model comparison:** Compare the custom CNN with a pretrained model using the same splits.
- **Agricultural guidance:** Review generated recommendations against trusted agricultural sources.

## 9. Reproducibility

Record the checkpoint, random seed, dataset version, and evaluation command alongside each experiment. Keep the test set separate from model selection and report per-class precision, recall, and F1 alongside overall accuracy.