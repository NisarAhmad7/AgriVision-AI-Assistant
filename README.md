# AgriVision AI Assistant 🌱

An AI-powered plant disease detection and agricultural assistance system built using PyTorch, Convolutional Neural Networks (CNN), LangChain, and Groq LLM.

AgriVision AI Assistant detects plant diseases from uploaded leaf images using a trained CNN model and provides AI-powered explanations, treatment recommendations, and prevention guidance through an interactive Streamlit application.

The system combines Deep Learning and Generative AI to help users understand plant diseases and make better agricultural decisions.

## Architecture

```text
User
 │
 ▼
Upload Plant Leaf Image
 │
 ▼
Image Preprocessing
(Resize 128 × 128, RGB, ToTensor)
 │
 ▼
PyTorch CNN Model
 │
 ▼
Disease Classification (38 Classes)
 │
 ▼
Softmax → Prediction + Confidence Score
 │
 ▼
Predicted Disease + User Question
 │
 ▼
LangChain + Groq LLM
(openai/gpt-oss-120b)
 │
 ▼
AI Plant Disease Assistant
 │
 ▼
Disease Explanation, Treatment
and Prevention Recommendations
 │
 ▼
Streamlit Web Application
```

**Deep Learning Model:** Custom CNN built with PyTorch  
**LLM:** `openai/gpt-oss-120b` served by [Groq](https://groq.com)  
**LLM Framework:** [LangChain](https://www.langchain.com)  
**Web Interface:** [Streamlit](https://streamlit.io)

## Key Features

- Plant disease classification using a PyTorch CNN model.
- Supports 38 plant disease and healthy leaf classes.
- Healthy and diseased leaf detection.
- Prediction confidence score.
- AI-powered disease explanations using Groq.
- Disease causes and symptom explanations.
- Treatment and prevention recommendations.
- Multilingual responses in English, Persian (Dari), and Pashto.
- Interactive image upload and prediction interface using Streamlit.

## Project Structure

```text
AgriVision-AI-Assistant/
│
├── color/                      # PlantVillage dataset images
│
├── eda/
│   └── EDA.ipynb               # Exploratory Data Analysis
│
├── models/
│   └── plant_cnn.pth           # Trained CNN model weights
│
├── src/
│   ├── data_preprocessing.py   # Dataset preprocessing
│   ├── dataset.py              # PyTorch Dataset and DataLoaders
│   ├── llm.py                  # LangChain and Groq integration
│   ├── model.py                # CNN architecture
│   ├── test.py                 # Model testing
│   └── train.py                # Model training
├── report/
│   └── report.md
│   
│
├── .env                        # Environment variables
├── .gitignore                  # Git ignored files
├── app.py                      # Streamlit application
├── LICENSE                     # Project license
└── requirements.txt             # Project dependencies
└── README.md
```

## Dataset

This project uses the PlantVillage Dataset from Kaggle.

**Dataset:** [PlantVillage Dataset – Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset?resource=download)

The dataset contains images of healthy and diseased plant leaves across multiple plant species.

### Dataset Preprocessing

The preprocessing pipeline performs the following operations:

1. Collects image paths from dataset class folders.
2. Extracts labels from folder names.
3. Creates a Pandas DataFrame containing image paths and labels.
4. Encodes categorical labels using LabelEncoder.
5. Randomly selects 5,000 images.
6. Splits the dataset into training, validation, and testing sets.
7. Uses stratified splitting to maintain class distribution.

### Dataset Split

| Dataset | Percentage | Images |
|---|---:|---:|
| Training | 80% | 4,000 |
| Validation | 10% | 500 |
| Testing | 10% | 500 |
| **Total** | **100%** | **5,000** |

### Image Preprocessing

- Image format: RGB
- Image resizing: 128 × 128
- Tensor conversion: `transforms.ToTensor()`
- Batch size: 32

## Model Training

The classification model is developed using PyTorch and a CNN architecture.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | PlantCNN |
| Framework | PyTorch |
| Number of Classes | 38 |
| Image Size | 128 × 128 |
| Batch Size | 32 |
| Epochs | 25 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Device | CPU / CUDA |

### Model Performance

The model achieved the following accuracy during training:

| Metric | Accuracy |
|---|---:|
| Training Accuracy | 93.15% |
| Validation Accuracy | 88.34% |

The difference between training and validation accuracy indicates a possible generalization gap. Further experimentation with data augmentation, regularization, and hyperparameter tuning could improve performance.

The trained model is saved at:

```text
models/plant_cnn.pth
```

## LLM Integration

AgriVision AI Assistant integrates a Large Language Model through LangChain and Groq.

**Model:** `openai/gpt-oss-120b`

The CNN model is responsible for image classification, while the LLM provides explanations based on the CNN prediction and the user's question.

### AI Assistant Capabilities

- Disease descriptions.
- Possible causes.
- Common symptoms.
- Treatment and management guidance.
- Prevention recommendations.
- Practical agricultural advice.

### Multilingual Support

The assistant follows the language used by the user:

- English
- Persian (Dari)
- Pashto

### Safety Rules

- Uses the CNN prediction as the primary diagnostic context.
- Does not independently analyze the uploaded image through the LLM.
- Does not present predictions as confirmed diagnoses.
- Explains uncertainty when predictions have low confidence.
- Avoids unsafe chemical dosage recommendations.
- Politely handles questions unrelated to plant diseases.

## Prerequisites

- Python 3.10+
- pip
- A [Groq API key](https://console.groq.com/keys)
- PlantVillage Dataset from Kaggle

## Setup

**1. Clone the Repository**

```bash
git clone https://github.com/NisarAhmad7/AgriVision-AI-Assistant.git

cd AgriVision-AI-Assistant
```

**2. Create a Virtual Environment**

```bash
python -m venv venv
```

Activate the environment:

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

**3. Install Dependencies**

```bash
pip install -r requirements.txt
```

**4. Download the Dataset**

Download the PlantVillage dataset from Kaggle:

```text
https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
```

Extract the dataset and configure the dataset paths in:

```text
src/data_preprocessing.py
app.py
```

Make sure both paths point to the correct dataset folders on your computer.

**5. Configure Environment Variables**

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Get your API key from:

https://console.groq.com/keys

Never upload your `.env` file or API key to GitHub.

## Running the Project

**1. Train the CNN Model**

```bash
python src/train.py
```

The training script saves the best model based on validation accuracy:

```text
models/plant_cnn.pth
```

**2. Run the Streamlit Application**

```bash
streamlit run app.py
```

The application opens in your browser at:

```text
http://localhost:8501
```


## Application Results

### 1. Plant Disease Detection

![Plant Disease Detection](images/confident.png)

### 2. Healthy Leaf Detection

![Healthy Leaf Detection](images/healthy.png)

### 3. Prediction Confidence

![Prediction Confidence](images/Response.png)

### 4. AI Disease Explanation

![AI Disease Explanation](images/Response2.png)

# Demo:


**3. Using the Application**

1. Upload a plant leaf image.
2. Click the Predict Disease button.
3. View the predicted disease or healthy classification.
4. Check the model confidence score.
5. Enter a question about the predicted disease.
6. Click Ask AI to receive an explanation and recommendations.

## Application Results

The following screenshots demonstrate the main functionality of AgriVision AI Assistant.

### 1. Plant Disease Detection

Upload a diseased plant leaf image and display the predicted disease.

### 2. Healthy Leaf Detection

Upload a healthy plant leaf image and display the healthy classification result.

### 3. Disease Prediction and Confidence

Display the predicted disease name and the model's confidence score.

### 4. AI Disease Explanation

Show the AI assistant explaining the predicted disease, its causes, and symptoms.

### 5. AI Treatment and Prevention

Show the AI-generated treatment guidance and prevention recommendations.

## Reports

Project documentation, experiments, and additional analysis are maintained in the `reports/` directory.

```text
reports/
└── report.md
```

## Future Improvements

- Improve model generalization through data augmentation.
- Experiment with ResNet and EfficientNet architectures.
- Implement Grad-CAM for visual model explainability.
- Expand the dataset with additional plant species.
- Improve classification performance on real-world leaf images.
- Integrate trusted agricultural knowledge sources.
- Deploy the application for public access.

## Author

**Nisar Ahmad Zamani**

AI Engineer | Machine Learning | Deep Learning | NLP | Agentic AI

- GitHub: https://github.com/NisarAhmad7
- LinkedIn: https://www.linkedin.com/in/nisar-ahmad-zamani-7b10b63a9/

## License

This project is licensed under the terms specified in the LICENSE file.

---

**AgriVision AI Assistant — Combining Computer Vision and Generative AI for Smarter Agriculture.** 🌱