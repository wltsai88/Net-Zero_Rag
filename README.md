# RAGAS Test Data Samples

This repository contains two sample scripts for generating and evaluating RAG test data with Azure OpenAI and AWS Bedrock.

## Files

- `sample_GenTestData.py`: Loads PDF files, generates question/answer pairs, translates them to Traditional Chinese, evaluates them, and exports the result to Excel.
- `sample_Eval_Bedrock.py`: Provides Bedrock-based evaluation utilities used by the generator script.

## Requirements

- Python 3.10+
- An Azure OpenAI deployment
- AWS credentials with access to Amazon Bedrock

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Copy `.env.example` to `.env` or set the variables in your shell:

```env
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_API_VERSION=
AZURE_OPENAI_ENDPOINT=
AZURE_OPENAI_DEPLOYMENT=
AZURE_OPENAI_MODEL=

AWS_PROFILE=
AWS_REGION=
BEDROCK_MODEL_ID=

PDF_DIRECTORY_PATH=Question/Context/Ground_Truth/tpower/
OUTPUT_EXCEL_PATH=Question/Generate_QA/TestDataset_result_custom_pt.xlsx
```

## Usage

Generate and evaluate the dataset:

```bash
python sample_GenTestData.py
```

## Expected Input and Output

- Input PDFs are read from `PDF_DIRECTORY_PATH`
- The generated Excel file is written to `OUTPUT_EXCEL_PATH`

Make sure the input directory exists and contains the PDF documents you want to process.

## Notes Before Publishing

- Do not commit real API keys, AWS credentials, or private datasets.
- If your PDFs or generated Excel files are not meant to be public, keep them out of the repository.
- The scripts now read runtime configuration from environment variables instead of hard-coded values.

## License

This repository is released under the MIT License. See `LICENSE` for details.
