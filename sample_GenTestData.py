import asyncio
import glob
import os
import random

from datasets import Dataset
from dotenv import load_dotenv
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_openai.embeddings import AzureOpenAIEmbeddings
from langchain_openai.chat_models import AzureChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ragas.llms.prompt import Prompt
from ragas.run_config import RunConfig
from ragas.testset.evolutions import simple
from ragas.testset.generator import TestsetGenerator

from sample_Eval_Bedrock import evaluate_metrics, is_ctx_match_QA

load_dotenv()


def _get_required_env(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


directory_path = os.getenv("PDF_DIRECTORY_PATH", "Question/Context/Ground_Truth/tpower/")
output_excel_path = os.getenv(
    "OUTPUT_EXCEL_PATH",
    "Question/Generate_QA/TestDataset_result_custom_pt.xlsx",
)
output_dir = os.path.dirname(output_excel_path)
pdf_files = glob.glob(f"{directory_path}*.pdf")

all_documents = []
text_splitter = RecursiveCharacterTextSplitter(
    separators=[
        "\n\n",
        "\n",
        " ",
        ".",
        ",",
    ]
)
for pdf_file in pdf_files:
    loader = PyMuPDFLoader(pdf_file)
    documents = loader.load()
    all_documents.extend(documents)

azure_api_key = _get_required_env("AZURE_OPENAI_API_KEY")
azure_api_version = _get_required_env("AZURE_OPENAI_API_VERSION")
azure_endpoint = _get_required_env("AZURE_OPENAI_ENDPOINT")
azure_deployment = _get_required_env("AZURE_OPENAI_DEPLOYMENT")
azure_model = _get_required_env("AZURE_OPENAI_MODEL")

generator_llm = AzureChatOpenAI(
    api_key=azure_api_key,
    api_version=azure_api_version,
    azure_endpoint=azure_endpoint,
    azure_deployment=azure_deployment,
    model=azure_model,
    validate_base_url=False,
)
critic_llm = AzureChatOpenAI(
    api_key=azure_api_key,
    api_version=azure_api_version,
    azure_endpoint=azure_endpoint,
    azure_deployment=azure_deployment,
    model=azure_model,
    validate_base_url=False,
)
embeddings = AzureOpenAIEmbeddings(
    api_key=azure_api_key,
    api_version=azure_api_version,
    azure_endpoint=azure_endpoint,
    azure_deployment=azure_deployment,
    model=azure_model,
)

generator = TestsetGenerator.from_langchain(
    generator_llm,
    critic_llm,
    embeddings,
)

seed_question_prompt = Prompt(
    name="seed_question_simple",
    instruction="Generate a question that can be fully answered from given context. The question should be formed using topic. Ensure the questions are clear and concise.",
    examples=[
        {
            "context": "Hydrogen energy density on a volumetric basis (MJ/m^3) is much lower in comparison at the relatively low working pressures that underground storage facilities are designed to operate. This is because hydrogen has a much lower volumetric mass density (kg/m^3) compared to natural gas over the same pressure range.",
            "keyphrase": "underground storage",
            "question": "What are the main differences in underground storage requirements between hydrogen and natural gas due to their respective energy densities?",
        },
        {
            "context": "Gas can be cycled in and out of salt caverns very quickly, giving cavern storage greater operational flexibility and faster dynamic response to peak demand compared to depleted reservoirs and aquifers that have a slower response.",
            "keyphrase": "gas cycling",
            "question": "How does the frequency of gas cycling impact the choice of underground storage type for natural gas and hydrogen?",
        },
        {
            "context": "Hydrogen is also highly volatile and extremely combustible with a much broader flammability range (4-75% in air) and lower minimum ignition energy (0.02 mJ) compared to natural gas (5-15%; 0.29 mJ). Unlike natural gas, however, no federal regulations specific to the construction and operation of underground hydrogen storage facilities exist today.",
            "keyphrase": "regulatory challenges",
            "question": "What are the current regulatory challenges specifically related to the underground storage of hydrogen compared to natural gas?",
        },
        {
            "context": "Natural gas is stored underground in three types of geologic settings including: (1) depleted oil and gas reservoirs, (2) aquifers containing groundwater and (3) solution-mined salt caverns.",
            "keyphrase": "geological environment",
            "question": "What role does the geological environment play in determining the effectiveness of underground gas storage facilities?",
        },
        {
            "context": "Hydrogen storage capacity is very limited and currently associated with supplying large volumes primarily to specific industries and applications. The number of underground facilities storing hydrogen today is a very small fraction of those used for natural gas.",
            "keyphrase": "global energy markets",
            "question": "What are the projected implications of expanding hydrogen storage on global energy markets?",
        },
    ],
    input_keys=["context", "keyphrase"],
    output_key="question",
    output_type="str",
)
simple.seed_question_prompt = seed_question_prompt

distributions = {
    simple: 1.0,
}

run_config = RunConfig(seed=random.randint(30, 100))


async def generate_dataset():
    result = generator.generate_with_langchain_docs(
        all_documents, 20, distributions, run_config
    )
    return result


result = asyncio.run(generate_dataset())
df = result.to_pandas()


def reconstruct_question(question_input, model):
    prompt = f"""Your purpose as a question reconstruction tool is to help rephrase questions in a casual, everyday language.
    This is given Question: '{question_input}'.
    Follow the rules given below to reconstruct.
        1. The reconstructed question has the same meaning as the original question.
        2. The reconstructed question must be reasonable and must be understood and responded by humans.
    """
    response = model.predict(prompt)
    return response.strip()


def answer_question(question_input, contexts, model):
    prompt = f"""You are a answer reconstruction tool whose purpose is to help complicate answers based on a given context.
    This is given Question: '{question_input}' and the Context: '{contexts}'.
    Follow the rules given below to answer questions.
        1. The answer must be found in the given context.
        2. The answer must be as detail as possible base on the given context.
        3. Using multiple rows to list all the answers. Don't use just one line to express. For example:"- answer1\n- answer2\n- answer3\n ..."
        4. If this row of answers contains text that explains pictures or explains charts, exclude this row of answers.
        5. Each rows should be clear, reasonable and must be understood and responded by humans.
    """
    response = model.predict(prompt)
    return response.strip()


def testset_filter(dataframe, relevence_threshold=0.8):
    tmp = dataframe[dataframe["context_recall"] > 0.0]
    tmp = tmp[tmp["context_precision"] > 0.0]
    result = tmp[tmp["answer_relevancy"] > relevence_threshold]
    return result


df["question_EN"] = df.apply(
    lambda row: reconstruct_question(row["question"], generator_llm), axis=1
)
df["answer_EN"] = df.apply(
    lambda row: answer_question(row["question"], row["contexts"], generator_llm), axis=1
)


def translate_text(english_text, model):
    prompt = f"Translate the following English text to Traditional Chinese: '{english_text}'. Mainland China terms must be excluded. The sentences must be fluent and colloquial. Punctuation can be added"
    response = model.predict(prompt)
    return response.strip()


df["question"] = df["question_EN"].apply(lambda x: translate_text(x, generator_llm))
df["answer"] = df["answer_EN"].apply(lambda x: translate_text(x, generator_llm))

df.drop(["evolution_type", "episode_done"], axis=1, inplace=True)
result = asyncio.run(evaluate_metrics(Dataset.from_pandas(df)))
df = result.to_pandas()
df = testset_filter(df, 0.6)

df["Q/A_ctx_bedrock"] = df.apply(
    lambda row: is_ctx_match_QA(row["question"], row["answer"], row["contexts"]),
    axis=1,
)
df["Q/A_ctx_azure"] = df.apply(
    lambda row: is_ctx_match_QA(
        row["question"], row["answer"], row["contexts"], generator_llm
    ),
    axis=1,
)

if output_dir:
    os.makedirs(output_dir, exist_ok=True)

df.to_excel(output_excel_path, index=False)
