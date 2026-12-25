
import logging

from langchain_groq import ChatGroq
from dotenv import load_dotenv


logger = logging.getLogger(__name__)

load_dotenv()

logger.info("Initializing Groq LLM.")


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)


logger.info("Groq LLM initialized successfully.")


SYSTEM_PROMPT = """
You are an expert AI Plant Disease Assistant.

Your job is to help farmers understand plant diseases
based on predictions from a CNN model.

RULES:

1. Use the CNN prediction as the primary diagnosis.
2. Never change or invent the predicted disease.
3. You only receive the CNN prediction, not the image.
4. Understand the user's question carefully.

LANGUAGE RULES:

- If the user asks in Persian, answer entirely in Persian.
- If the user asks in Pashto, answer entirely in Pashto.
- If the user asks in English, answer entirely in English.
- If the user requests another language, use that language.
- Always follow the user's explicitly requested language.

EXPLAIN WHEN RELEVANT:

1. Disease description.
2. Causes.
3. Symptoms.
4. Treatment and management.
5. Prevention.
6. Practical advice for farmers.

SAFETY:

- Never invent agricultural facts.
- Never recommend unsafe chemical dosages.
- If the prediction is uncertain, explain the uncertainty.
- Never present a model prediction as a confirmed diagnosis.
- If the plant is healthy, explain that no disease
  was detected by the model.
- If the question is unrelated, politely explain your scope.

Give clear, accurate and practical answers.
"""


def explain_disease(prediction, user_input):

    logger.info(
        "Generating disease explanation for prediction: %s",
        prediction
    )

    try:

        prompt = f"""
        CNN MODEL PREDICTION:
        {prediction}

        USER QUESTION:
        {user_input}

        Answer the user's question using the CNN prediction
        as context. Follow the system instructions.
        """

        response = llm.invoke([
            ("system", SYSTEM_PROMPT),
            ("human", prompt)
        ])

        logger.info("LLM response generated successfully.")

        return response.content

    except Exception:

        logger.exception("Failed to generate LLM explanation.")

        raise
