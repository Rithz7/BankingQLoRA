# BankingQLoRA

### Banking Domain Question Answering and Workflow Support Using QLoRA, RAG and Streamlit

BankingQLoRA is an AI-powered banking domain project that explores the use of **Quantized Low-Rank Adaptation (QLoRA)** and **Retrieval-Augmented Generation (RAG)** to build domain-oriented language model applications.

The project combines fine-tuning experiments with a retrieval-based knowledge layer and a Streamlit interface for banking service and operational workflows.

## Key Features

- **QLoRA Fine-Tuning:** Training and experimentation with Qwen-based language models using parameter-efficient fine-tuning.
- **Multiple Training Versions:** Versioned training scripts (V2–V7) to support experimentation and evaluation.
- **RAG-Based Question Answering:** Retrieval of relevant banking knowledge to support context-grounded responses.
- **Knowledge Base Management:** Banking FAQ storage and knowledge base update utilities.
- **Streamlit Application:** Interactive interface for banking incidents, service requests and SLA management.
- **Evaluation Utilities:** Scripts for model testing, evaluation and targeted validation.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Language Model | Qwen |
| Fine-Tuning | QLoRA |
| Model Quantization | 4-bit |
| Retrieval-Augmented Generation | RAG |
| Application Framework | Streamlit |
| AI / LLM Integration | LangChain |
| Data Handling | CSV, JSON |
| Version Control | Git and GitHub |

## Project Structure

```text
BankingQLoRA/
│
├── langchain_copilot/
│   └── copilot.py
│
├── rag/
│   ├── answer_with_rag.py
│   ├── answer_with_rag1.py
│   ├── retrieve.py
│   ├── update_knowledge_base.py
│   └── knowledge_base/
│       └── banking_faqs.json
│
├── streamlit_app/
│   ├── app.py
│   ├── data/
│   │   └── service_requests.csv
│   ├── pages/
│   │   ├── 1_Incident_List.py
│   │   ├── 2_Request_Workbench.py
│   │   ├── 3_SLA_Management.py
│   │   └── 4_Supervisor_Dashboard.py
│   └── services/
│       └── sla_service.py
│
├── evaluate_banking_lora.py
├── evaluate_banking_lora_v3.py
├── evaluate_banking_lora_v4.py
├── evaluate_banking_lora_v5.py
├── evaluate_banking_lora_v5_targeted.py
├── evaluate_banking_lora_v5_test.py
├── evaluate_banking_lora_v6.py
├── evaluate_banking_lora_v7.py
│
├── train_qlora.py
├── train_banking_lora_v2.py
├── train_banking_lora_v3.py
├── train_banking_lora_v4.py
├── train_banking_lora_v5.py
├── train_banking_lora_v6.py
├── train_banking_lora_v7.py
│
├── test_banking_lora.py
├── test_qwen_4bit.py
├── evaluate_one.py
├── update_upi_record.py
│
├── requirements_before_langchain.txt
└── .gitignore
```

## Architecture Overview

The project brings together three major components:

### 1. QLoRA Model Fine-Tuning

QLoRA enables parameter-efficient fine-tuning of a pretrained language model by using quantization and low-rank adaptation.

The project includes multiple training scripts for experimenting with different versions of the banking domain model.

### 2. Retrieval-Augmented Generation

The RAG component provides a knowledge retrieval layer for banking-related questions.

The main modules include:

- `retrieve.py` – retrieval functionality.
- `answer_with_rag.py` – RAG-based answer generation.
- `update_knowledge_base.py` – knowledge base maintenance.
- `banking_faqs.json` – banking FAQ knowledge source.

### 3. Streamlit Banking Application

The Streamlit application provides an interactive interface for banking operational workflows.

It includes:

- Incident List
- Request Workbench
- SLA Management
- Supervisor Dashboard

## Getting Started

### Prerequisites

- Python 3.10 or later
- pip
- Git
- GPU with compatible CUDA support for GPU-based model training and inference
- Sufficient GPU memory for the selected model

### 1. Clone the Repository

```bash
git clone https://github.com/Rithz7/BankingQLoRA.git
cd BankingQLoRA
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install Dependencies

The repository currently contains `requirements_before_langchain.txt`.

Review the dependency list and install the compatible packages:

```bash
pip install -r requirements_before_langchain.txt
```

Additional packages may be required depending on the training, RAG or application workflow being executed.

### 4. Run the Streamlit Application

```bash
streamlit run streamlit_app/app.py
```

The application will open in your browser, usually at:

```text
http://localhost:8501
```

## Model Training and Evaluation

The repository includes versioned QLoRA training scripts:

```text
train_qlora.py
train_banking_lora_v2.py
train_banking_lora_v3.py
train_banking_lora_v4.py
train_banking_lora_v5.py
train_banking_lora_v6.py
train_banking_lora_v7.py
```

Evaluation scripts are provided for testing different model versions.

**Note:** Model checkpoints, LoRA adapter weights and training datasets are not included in this repository. They need to be obtained or generated separately.

## Security and Data Considerations

- Do not commit real customer information, account details, transaction records or confidential banking data.
- Use synthetic or publicly available datasets for demonstrations and testing.
- Store API keys and credentials in environment variables rather than source code.
- Model weights and large training datasets are excluded from version control.

## Future Enhancements

Potential areas for further development include:

- Improved banking domain response accuracy.
- Enhanced RAG retrieval and relevance evaluation.
- Integration of additional banking knowledge sources.
- More comprehensive model evaluation and benchmarking.
- Expanded operational dashboards and workflow automation.
- Deployment of the application as a scalable banking AI assistant.

## Author

**Rithvik Rahul**

GitHub: [@Rithz7](https://github.com/Rithz7)

## License

This project is available for educational and research purposes. A formal open-source license can be added separately.
