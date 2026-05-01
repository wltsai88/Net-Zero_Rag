import os
import asyncio

from bs4 import BeautifulSoup
from datasets import Dataset
import pandas as pd
from langchain_community.chat_models import BedrockChat
from langchain_community.embeddings import BedrockEmbeddings
from dotenv import load_dotenv
from ragas import evaluate
from ragas.metrics import (
    context_precision,
    context_recall,
    answer_relevancy,
    # faithfulness,
    # answer_similarity,
    # answer_correctness
)

load_dotenv()


def _get_required_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


def _get_bedrock_config():
    return {
        "credentials_profile_name": _get_required_env("AWS_PROFILE"),
        "region_name": _get_required_env("AWS_REGION"),
        "model_id": _get_required_env("BEDROCK_MODEL_ID"),
        "model_kwargs": {"temperature": 0.0},
    }


def _create_bedrock_model():
    config = _get_bedrock_config()
    return BedrockChat(
        credentials_profile_name=config["credentials_profile_name"],
        region_name=config["region_name"],
        endpoint_url=f"https://bedrock-runtime.{config['region_name']}.amazonaws.com",
        model_id=config["model_id"],
        model_kwargs=config["model_kwargs"],
    )


def _create_bedrock_embeddings():
    config = _get_bedrock_config()
    return BedrockEmbeddings(
        credentials_profile_name=config["credentials_profile_name"],
        region_name=config["region_name"],
    )


def is_ctx_match_QA(question, answer, contexts, llm_model=None):
    if llm_model is None:
        llm_model = _create_bedrock_model()

    prompt = f"""This is given Question:'{question}', Answer:'{answer}' and the Context:'{contexts}'.
    Please judge whether the answer provided fully answers the question, and the source of the answer is obtained from the given contexts.
    Return True if the judgement is correct else return False.
    Write down True/False between tag <h1> and </h1>.
    <h1> </h1>
    """
    response = llm_model.predict(prompt)
    soup = BeautifulSoup(response, "html.parser")
    result = soup.find("h1").text
    return result


async def evaluate_metrics(_dataset):
    bedrock_model = _create_bedrock_model()
    bedrock_embeddings = _create_bedrock_embeddings()
    result = evaluate(
        _dataset,
        metrics=[
            answer_relevancy,
            # faithfulness,
            context_recall,
            context_precision,
            # answer_similarity,
            # answer_correctness
        ],
        llm=bedrock_model,
        embeddings=bedrock_embeddings,
    )
    return result


# result = asyncio.run(evaluate_metrics(dataset))
# df = result.to_pandas()
# df.to_excel("/home/shared/samba/smb/Personal/Bob/Ragas_study/Bedrock_result.xlsx", index=False)
