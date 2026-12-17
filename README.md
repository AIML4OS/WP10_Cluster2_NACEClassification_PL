# AI-Based Business Activity Classification: From Web Data to LLMs and RAG

**AIML4OS | Work Package 10 – Text-to-Code | Cluster 2 | Statistics Poland**

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Objectives](#2-objectives)
3. [Project Workflow](#3-project-workflow)
4. [Data Sources](#4-data-sources)
5. [Methodological Background and Experiments](#5-methodological-background-and-experiments)
6. [Example Code – Practical Implementations](#6-example-code--practical-implementations)
   - [Scraping – Web Data Collection](#61-scraping--web-data-collection)
   - [Summary – Text Processing and Summarisation](#62-summary--text-processing-and-summarisation)
   - [RAG – Retrieval-Augmented Generation](#63-rag--retrieval-augmented-generation)
   - [PEFT – Parameter-Efficient Fine-Tuning](#64-peft--parameter-efficient-fine-tuning)
   - [How the Four Components Fit Together](#65-how-the-four-components-fit-together)
7. [Results and Evaluation](#7-results-and-evaluation)
8. [Repository Structure](#8-repository-structure)
9. [Getting Started](#9-getting-started)
10. [Technologies and Tools](#10-technologies-and-tools)
11. [Limitations and Further Development](#11-limitations-and-further-development)
12. [Project Documentation and References](#12-project-documentation-and-references)
13. [Acknowledgements](#13-acknowledgements)

---

## 1. Project Overview

This repository presents the work carried out by the Polish team within **Work Package 10 (WP10) – Text-to-Code**, Cluster 2 of the European project **AIML4OS – Artificial Intelligence and Machine Learning for Official Statistics**.

The project explores the application of Artificial Intelligence (AI), Machine Learning (ML) and Large Language Models (LLMs) to the automatic classification of business activities based on textual information collected from company websites.

The main objective is to investigate how publicly available online information about enterprises can support the assignment of appropriate economic activity classification codes.

The work focuses on the Polish Classification of Activities (PKD), which is based on the European Classification of Economic Activities (NACE).

Several approaches are investigated, ranging from traditional machine learning algorithms and transformer-based language models to more advanced LLM-based solutions, including Retrieval-Augmented Generation (RAG) and Parameter-Efficient Fine-Tuning (PEFT).

The repository combines methodological documentation, experimental results and practical implementation examples. It provides an overview of the approaches investigated and demonstrates how different AI techniques can be applied at various stages of the business activity classification process.

## 2. Objectives

The main objectives of the project are:

- **Exploring alternative data sources:** investigating whether information available on company websites can complement existing statistical and administrative data sources.
- **Automating business activity classification:** developing and evaluating methods for assigning PKD/NACE codes based on textual descriptions of enterprise activities.
- **Comparing classification approaches:** examining the performance and practical applicability of traditional machine learning algorithms, transformer models and LLM-based solutions.
- **Improving text preparation:** exploring methods for extracting, cleaning, summarising and standardising unstructured website content.
- **Addressing data limitations:** investigating the use of synthetic data to mitigate class imbalance and insufficient training examples.
- **Exploring LLM-based classification:** testing approaches that combine language models with external classification knowledge or adapt pre-trained models to the specific task.
- **Supporting official statistics:** assessing the potential of AI-based methods to improve the efficiency and consistency of business activity coding in National Statistical Institutes (NSIs).

The overall aim is to investigate how AI can support the classification process, potentially reducing manual effort while maintaining appropriate classification quality.

## 3. Project Workflow

The project covers several stages, from obtaining information about enterprises to assigning and evaluating business activity classification codes.

The main workflow consists of the following stages:

1. **Web data collection:** retrieving textual information from company websites, particularly descriptions of business activities, products and services.
2. **Text processing and summarisation:** extracting relevant information and transforming unstructured website content into concise descriptions of enterprise activities.
3. **Data preparation:** preparing textual descriptions and corresponding classification codes for machine learning and language model applications.
4. **Classification:** investigating different approaches to assigning PKD/NACE codes, including traditional machine learning, RAG and PEFT.
5. **Evaluation:** assessing the quality of predictions and comparing the performance of different methods.

The repository contains both experimental work and practical examples illustrating selected stages of this workflow.

The four main components in `example_code/` focus on practical implementations of web scraping, summarisation and two alternative LLM-based classification approaches.

## 4. Data Sources

### 4.1. Company Website Data

The primary data source consists of textual information collected from publicly available company websites.

Particular attention is given to pages describing company profiles and business activities, such as:

- About us
- Company information
- Business activities
- Products and services

These pages often contain detailed descriptions of the actual activities performed by enterprises and can provide valuable information for identifying their economic activity.

Website content is generally unstructured and varies considerably in length, format and quality. Therefore, an important part of the project involves extracting relevant information and transforming it into a form suitable for automated classification.

### 4.2. Synthetic Data

One of the challenges identified during the project was the limited availability of observations for certain PKD classes and the resulting imbalance in the dataset.

In some cases, the number of observations varied substantially between classes, with some categories represented by very few examples or none at all.

To address this issue, synthetic textual examples were generated using a Large Language Model accessed through the Groq API.

The generated data followed a standardised structure consisting of:

- **Description:** a textual description of an enterprise's business activities.
- **PKD:** the corresponding classification code.

LM Arena was also used to assess the consistency and overall quality of generated descriptions.

The synthetic data was incorporated into subsequent experiments to investigate whether enriching the training dataset could improve classification performance, particularly for less frequent classes.

Synthetic data should be treated as supplementary training material and not as a substitute for validated real-world observations.

## 5. Methodological Background and Experiments

The project investigates several approaches to processing textual information and assigning business activity classification codes.

### 5.1. Text Preprocessing and Standardisation

The initial approach involved conventional text preprocessing, including:

- HTML tag removal;
- text cleaning and normalisation;
- removal of special characters and irrelevant information;
- conversion to lowercase;
- filtering of email addresses and telephone numbers;
- removal of potentially confidential information.

In a subsequent stage, the approach was extended using the Polish language model **Bielik-1.5B-v3.0-Instruct**.

Instead of relying exclusively on traditional preprocessing techniques, the model was used to generate concise summaries of long and unstructured website content.

It also supported the processing of multilingual descriptions, including translation into a common language.

This approach simplified the preparation pipeline and reduced the need for additional NLP operations such as stemming and lemmatisation.

Due to its size and open-source nature, Bielik could be executed locally on Statistics Poland's infrastructure, avoiding the need to transfer potentially sensitive information to external services.

### 5.2. Text Vectorisation

Textual descriptions were transformed into numerical representations suitable for machine learning algorithms.

TF-IDF was among the vectorisation approaches investigated.

The resulting representations were used as input to classification models.

### 5.3. Traditional Machine Learning

Several traditional classification algorithms were tested:

- Logistic Regression;
- Decision Trees;
- Random Forests.

Hyperparameter optimisation was performed using GridSearchCV with three-fold cross-validation.

These experiments provided a baseline for comparing traditional machine learning methods with more advanced language-model-based approaches.

### 5.4. Transformer-Based Classification

The project also investigated **XLM-RoBERTa (XLM-R)**, a multilingual transformer-based language model.

The model was fine-tuned using NACE-related data from Norway and Denmark.

This approach allowed the team to explore the potential of multilingual transformer architectures for business activity classification.

### 5.5. LLM-Based Classification

In addition to traditional machine learning and transformer-based approaches, the project investigates the use of Large Language Models for classification.

Two approaches are explored in the practical implementation examples:

- Retrieval-Augmented Generation (RAG), which provides the model with relevant external information during classification.
- Parameter-Efficient Fine-Tuning (PEFT), which adapts a pre-trained model to the classification task.

Their implementations are described in Section 6.

## 6. Example Code – Practical Implementations

The `example_code/` directory contains the main practical components of the project.

It brings together four complementary implementation areas demonstrating how AI and LLM-based techniques can be applied to different stages of business activity classification.

The directory is organised into four main components:

| Directory | Main purpose | Role in the workflow |
|---|---|---|
| `Scraping/` | Collecting information from company websites | Data acquisition |
| `Summary/` | Processing and summarising website content | Text preparation |
| `RAG/` | Classification supported by external knowledge retrieval | LLM-based classification |
| `PEFT/` | Adapting pre-trained language models | Model fine-tuning |

The first two components contain practical notebook examples designed to run in the **Onyxia environment (SSP Cloud)**. They demonstrate how company website information can be collected and transformed into useful textual descriptions.

The remaining two components present separate approaches to LLM-based business activity classification.

Each component can be explored independently. The four directories are not necessarily intended to be executed as one continuous pipeline: RAG and PEFT represent alternative approaches to the classification task.

### 6.1. Scraping – Web Data Collection

**Purpose:** Demonstrate how to collect textual information from company websites and prepare it for subsequent processing and classification.

The `Scraping/` directory contains Jupyter notebook examples illustrating the web scraping process in the Onyxia environment.

Company websites are an important source of information about enterprises, but their content is usually presented in an unstructured form and distributed across different pages.

The scraping examples focus on retrieving information from company websites, particularly content describing their business profiles, activities, products and services.

The collected information provides the raw textual input for subsequent processing and summarisation.

**Main topics covered:**

- Accessing company websites and retrieving their content.
- Extracting relevant textual information from web pages.
- Working with website content, including dynamically generated pages where applicable.
- Preparing extracted text for further processing.
- Saving or organising the collected information for subsequent stages.

**Output:** Extracted textual content from company websites, which can be used as input for the summarisation process.

**Environment:** Onyxia / SSP Cloud.

### 6.2. Summary – Text Processing and Summarisation

**Purpose:** Demonstrate how Large Language Models can transform unstructured website content into concise and informative descriptions of company activities.

The `Summary/` directory contains Jupyter notebook examples developed for execution in the Onyxia environment.

Company websites often contain large amounts of information, including marketing content, navigation elements, product descriptions and general corporate information. Not all of this content is equally relevant for identifying the actual business activities of an enterprise.

The summarisation process aims to identify the most useful information and generate shorter descriptions that capture the main activities of a company.

LLMs can support this process by interpreting website content, identifying relevant business information and producing standardised textual descriptions.

This step is particularly important because the quality and relevance of the input text can influence the performance of subsequent classification methods.

The examples also relate to the broader work carried out in the project using the Polish language model Bielik.

**Main topics covered:**

- Processing textual information collected from company websites.
- Using LLMs to identify relevant information about business activities.
- Generating concise summaries of company profiles and activities.
- Reducing irrelevant information and unnecessary text.
- Standardising descriptions for subsequent classification tasks.

**Output:** Concise textual summaries of company activities, suitable for use as input to machine learning and LLM-based classification methods.

**Environment:** Onyxia / SSP Cloud.

### 6.3. RAG – Retrieval-Augmented Generation

**Purpose:** Demonstrate an LLM-based classification approach in which the model uses relevant information retrieved from an external knowledge base when assigning business activity codes.

Retrieval-Augmented Generation combines information retrieval with Large Language Model generation.

Instead of relying exclusively on the knowledge encoded in the model, RAG provides the model with additional information retrieved from an external knowledge base.

In the context of business activity classification, this approach can be used to provide relevant PKD/NACE definitions, descriptions and other supporting information during the classification process.

The project explores the use of a vector database, **ChromaDB**, to store and retrieve relevant information.

The general RAG workflow consists of the following stages:

1. **Knowledge base preparation:** collecting and organising relevant classification information and company descriptions.
2. **Text embedding:** transforming documents into numerical vector representations.
3. **Information retrieval:** searching for documents or classification descriptions that are semantically similar to the input text.
4. **Context augmentation:** incorporating the retrieved information into the prompt provided to the LLM.
5. **Classification:** asking the LLM to analyse the company description together with the retrieved context and propose an appropriate classification code.
6. **Evaluation:** comparing predictions with reference classifications to assess the performance of the approach.

The main advantage of this approach is the possibility of providing the model with relevant classification information at the time of prediction.

This may be particularly useful when distinguishing between closely related business activities or when the classification requires knowledge of detailed definitions and classification rules.

**Main topics covered:**

- Preparing a knowledge base containing classification-related information.
- Storing textual information in a vector database.
- Creating and using vector embeddings.
- Implementing semantic search and information retrieval.
- Constructing prompts enriched with retrieved information.
- Generating business activity classification predictions.
- Evaluating the classification process.

**Output:** Business activity classification predictions generated by an LLM supported by information retrieved from an external knowledge base.

**Key technology:** ChromaDB.

### 6.3.1 RAG – PKD Classifier Application

**Purpose:** Provide an interactive application that analyses a company's business profile and suggests relevant PKD classification codes using Retrieval-Augmented Generation.

The `RAG/` directory contains the **PKD Classifier – RAG**, an application developed using the Streamlit framework.

Unlike a notebook-based experiment, the application provides a user interface through which a company description can be entered, analysed and matched with relevant PKD codes.

The solution combines text analysis, information extraction, semantic search and a language model with a dedicated PKD knowledge base.

The application is designed to support preliminary business activity classification by identifying the most relevant PKD codes based on the information provided by the user.

#### Application Files

The main application files are:

| File | Description |
|---|---|
| `app.py` | Main Streamlit application. Handles the user interface and coordinates the classification workflow. |
| `conf.py` | Configuration module containing application configuration and settings. |

The application also uses dedicated modules responsible for text processing, website content extraction, PKD dataset preparation, vector database operations and communication with the language model.

#### Application Configuration

When the application starts, the Streamlit environment is initialised and the required modules are loaded.

The user can select the interface language: **Polish or English**.

The sidebar provides access to the main RAG configuration parameters:

- **Embedding Model:** converts text into numerical vector representations used for semantic similarity searches.
- **Reranker Model:** reorders retrieved documents according to their relevance to the input query.
- **Retriever K:** determines the number of documents retrieved from the knowledge base during the search process.

These parameters allow the user to configure selected elements of the information retrieval process.

#### PKD Knowledge Base and Vector Database

The application uses a dedicated dataset containing information about PKD classification codes.

Before the vector database is created, the dataset is divided into two subsets:

- **Training set:** 80% of the data.
- **Testing set:** 20% of the data.

The division uses stratified sampling to preserve the distribution of individual PKD classes.

The training subset is used to build a vector database using **ChromaDB**.

The classification information is represented as numerical vectors, allowing the system to retrieve relevant descriptions based on semantic similarity rather than exact keyword matching.

This is particularly useful when the wording used by a company differs from the terminology used in official PKD descriptions.

The database initialisation process is cached to prevent unnecessary rebuilding whenever the Streamlit application is refreshed.

#### Input Data – Company Business Description

The application supports two ways of providing company information.

**Method 1 – Manual description**

The user can directly enter a description of the company's business activities into a text field.

This option is useful when a company description is already available or when the user wants to provide selected information manually.

**Method 2 – Website content extraction**

The user can provide the URL of the company's website.

The application retrieves the website content and performs initial text processing, including:

1. Validating the URL.
2. Downloading website content using an HTTP request.
3. Limiting the size of the downloaded data.
4. Parsing the HTML document.
5. Removing irrelevant elements, such as scripts, styles, navigation sections, headers, footers and forms.
6. Extracting textual content.
7. Removing unnecessary characters and excessive whitespace.
8. Limiting the length of the extracted text.

The cleaned text is then displayed in the application interface.

Importantly, the user can edit the extracted content before starting the classification process.

#### Business Profile Analysis

After the company description has been provided, the user starts the analysis.

The input text is passed to a dedicated text analysis module, which generates a more structured business profile.

The analysis aims to identify the most important information about the company's activities, including:

- Type of business activity.
- Products and services offered.
- Manufacturing processes performed.
- Nature of the company's operations.
- Main areas of business activity.

The resulting business profile is more concise and structured than the original input.

It serves as the basis for the subsequent semantic search in the PKD knowledge base.

#### Retrieval of Relevant PKD Codes

The generated business profile is passed to the RAG mechanism, which searches the previously prepared ChromaDB vector database.

The retrieval process is based on semantic similarity.

This means that the system can identify relevant PKD descriptions even when the company uses different terminology from that found in the official classification.

The retriever returns a predefined number of the most relevant documents. The number of retrieved results depends on the **Retriever K** parameter configured by the user.

The retrieved information is then processed to identify the corresponding PKD codes.

#### Classification Results

After the retrieval process, the application extracts and organises the suggested PKD codes.

The result-processing stage includes:

- Extracting the retrieved PKD codes.
- Removing unnecessary textual prefixes.
- Organising the retrieved results.
- Formatting the codes by inserting a dot after the first two digits.

The application presents the results in the following way:

- **Main suggested PKD code:** the first retrieved code, representing the primary recommendation.
- **Additional PKD suggestions:** other retrieved codes that may correspond to different aspects of the company's business activities.

Providing multiple suggestions allows users to consider alternative classifications when a company performs several types of activities or when its business profile is not sufficiently specific.

#### Application Workflow

The complete classification process can be summarised as follows:

```text
              COMPANY DATA INPUT
                       |
             +---------+---------+
             |                   |
       Manual text          Website URL
             |                   |
             |             Web content
             |             extraction
             |                   |
             |             Text cleaning
             |                   |
             +---------+---------+
                       |
                       v
             BUSINESS PROFILE ANALYSIS
                       |
                       v
                STRUCTURED PROFILE
                       |
                       v
               SEMANTIC SEARCH (RAG)
                       |
                       v
             PKD VECTOR DATABASE
                  (ChromaDB)
                       |
                       v
               RESULTS PROCESSING
                       |
                       v
              SUGGESTED PKD CODES
                       |
              +--------+--------+
              |                 |
              v                 v
          Main code       Additional codes
```

#### Error Handling

The application includes mechanisms for handling common input and execution problems, including:

- Missing company descriptions.
- Invalid URL addresses.
- Problems downloading website content.
- Missing data in the RAG database.
- Invalid responses from the text analysis module.
- Communication errors involving external services.
- Unexpected application errors.

Information about detected problems is displayed directly in the application interface.

#### Practical Application and Limitations

The PKD Classifier – RAG is intended to support the preliminary classification of business activities.

It combines natural language processing with information retrieval from a dedicated PKD knowledge base, allowing users to obtain suggested classification codes without having to manually analyse all available PKD descriptions.

The application supports both manually provided business descriptions and information extracted directly from company websites.

**The application generates suggested PKD codes and does not provide a formal or legally binding classification.** The final decision should be made by the user and verified against the applicable PKD classification.

### 6.4. PEFT – Parameter-Efficient Fine-Tuning

**Purpose:** Demonstrate how a pre-trained language model can be adapted to the business activity classification task using Parameter-Efficient Fine-Tuning techniques.

Unlike RAG, which provides additional information to a model during inference, PEFT focuses on adapting the model itself to a specific task.

The general idea is to use a pre-trained language model as a starting point and adapt it using examples of business activity descriptions and their corresponding classification codes.

Parameter-Efficient Fine-Tuning techniques aim to reduce the computational and memory requirements of model adaptation by updating only a relatively small number of parameters rather than retraining the entire model.

One of the techniques investigated in the project is **Low-Rank Adaptation (LoRA)**.

The general workflow consists of the following stages:

1. **Training data preparation:** preparing examples containing business activity descriptions and corresponding PKD/NACE codes.
2. **Model selection:** selecting a pre-trained language model suitable for the task.
3. **Fine-tuning configuration:** defining the adaptation method and its parameters.
4. **Model adaptation:** training the selected model using the prepared classification examples.
5. **Inference:** applying the adapted model to previously unseen business activity descriptions.
6. **Evaluation:** comparing the predicted codes with reference classifications.

This approach investigates whether adapting a language model to the terminology and structure of business activity classifications can improve its ability to assign appropriate codes.

**Main topics covered:**

- Preparing labelled data for language model adaptation.
- Selecting and configuring a pre-trained language model.
- Applying parameter-efficient fine-tuning techniques.
- Exploring LoRA-based model adaptation.
- Using an adapted model for business activity classification.
- Evaluating classification performance.

**Output:** An adapted language model intended for business activity classification.

### 6.5. How the Four Components Fit Together

The four components represent complementary elements of the broader project workflow.

`Scraping/` and `Summary/` focus on obtaining and preparing textual information about enterprises.

`RAG/` and `PEFT/` explore two different approaches to using language models for the classification task.

The conceptual relationship between these components is illustrated below:

```text
                  COMPANY WEBSITES
                         |
                         v
                   1. SCRAPING
              Collecting website content
                         |
                         v
                    2. SUMMARY
              Processing and summarising
                 relevant information
                         |
                         v
              BUSINESS ACTIVITY TEXT
                         |
                 +-------+-------+
                 |               |
                 v               v
                3. RAG          4. PEFT
             Retrieval-        Fine-tuning
             Augmented          a language
             Generation         model
                 |               |
                 v               v
              CLASSIFICATION RESULTS
                 |               |
                 +-------+-------+
                         |
                         v
                 EVALUATION AND
                   COMPARISON
```

The diagram represents the conceptual relationship between the components rather than a requirement to execute all four directories sequentially.

In particular, RAG and PEFT are alternative approaches to the classification task:

- **RAG** enhances the information available to the model by retrieving relevant external knowledge.
- **PEFT** adapts the model to the specific classification task through efficient fine-tuning.

Together, the four components provide practical examples of different techniques that can support automated business activity classification.

## 7. Results and Evaluation

The project evaluates classification performance using standard classification metrics, including:

- Accuracy
- Precision
- Recall
- Top-5 accuracy
- Top-10 accuracy

### 7.1. Experiments Using Company Website Data

Among the traditional machine learning approaches tested, Logistic Regression combined with TF-IDF achieved the best results.

This may be related to the characteristics of the analysed dataset, where the relationships between textual features and classification labels could be captured effectively using a relatively simple linear model.

### 7.2. Experiments Using Web Data and Synthetic Data

The addition of synthetic observations improved the results for two-digit classification.

In particular, Top-5 and Top-10 accuracy increased, suggesting that enriching the training dataset can help address some of the challenges associated with class imbalance.

The experiments were also repeated for four-digit classification.

The results were less satisfactory than for two-digit classification, which is consistent with the greater complexity of the task and the larger number of classes.

### 7.3. Further Evaluation

The project also investigates more advanced approaches based on language models.

The RAG and PEFT implementations provide additional opportunities to explore classification performance and compare alternative ways of using LLMs.

Detailed experimental results, comparisons and visualisations are available in the project documentation.

## 8. Repository Structure

The repository combines methodological documentation, practical implementations, configuration files and supporting resources.

The main structure is as follows:

```text
WP10_Cluster2_NACEClassification_PL/
│
├── example_code/
│   ├── Scraping/
│   │   └── Web scraping notebooks
│   │
│   ├── Summary/
│   │   └── Text processing and summarisation notebooks
│   │
│   ├── RAG/
│   │   └── Retrieval-Augmented Generation implementation
│   │
│   └── PEFT/
│       └── Parameter-Efficient Fine-Tuning implementation
│
├── notebooks/
│   ├── dataSource.qmd
│   ├── ModelApproach.qmd
│   ├── Results.qmd
│   └── currentResearch.qmd
│
├── chapters/
│   └── Additional documentation chapters
│
├── images/
│   └── Figures and visualisations
│
├── resources/
│   └── Supporting project resources
│
├── sspcloud/
│   └── SSP Cloud-related configuration
│
├── index.qmd
├── about.qmd
├── README.md
├── _quarto.yml
├── pyproject.toml
├── uv.lock
├── .python-version
├── init.sh
└── init_workspace.sh
```

The directory descriptions are intended to explain the main purpose of each component.

| Directory / File | Description |
|---|---|
| `example_code/` | Main practical implementation area containing the four key components: Scraping, Summary, RAG and PEFT. |
| `example_code/Scraping/` | Notebook examples demonstrating the collection of company website content in Onyxia. |
| `example_code/Summary/` | Notebook examples demonstrating text processing and summarisation in Onyxia. |
| `example_code/RAG/` | Implementation examples of Retrieval-Augmented Generation for business activity classification. |
| `example_code/PEFT/` | Implementation examples of Parameter-Efficient Fine-Tuning and model adaptation. |
| `notebooks/` | Methodological documentation and analytical results presented as Quarto documents. |
| `chapters/` | Additional project documentation chapters. |
| `images/` | Figures, diagrams and result visualisations used in the documentation. |
| `resources/` | Supporting project resources. |
| `sspcloud/` | Configuration and resources related to the SSP Cloud environment. |
| `index.qmd` | Main project introduction and metadata. |
| `about.qmd` | Additional information about the project. |
| `_quarto.yml` | Quarto website configuration. |
| `pyproject.toml` | Python project configuration and dependency declarations. |
| `uv.lock` | Locked Python dependency versions. |
| `.python-version` | Python version configuration. |
| `init.sh`, `init_workspace.sh` | Environment initialisation scripts. |

## 9. Getting Started

The repository provides practical examples designed to be explored and executed in the **Onyxia environment (SSP Cloud)**.

### 9.1. Launching the Environment

The easiest way to access the project is to use the Onyxia launch link available on the [project website](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/).

The environment launches Visual Studio Code with the repository loaded and the project configuration prepared.

This setup is intended to simplify access to the notebooks and provide a consistent environment for running the examples.

### 9.2. Selecting the Python Interpreter

After opening the project in Visual Studio Code:

1. Open the Command Palette using `Ctrl + Shift + P` or `F1`.
2. Select **Python: Select Interpreter**.
3. Choose **Enter interpreter path**.
4. Select the project's virtual environment:

   `example_code/.venv/bin/python`

### 9.3. Selecting the Jupyter Kernel

When opening a Jupyter notebook:

1. Select **Change Kernel**.
2. Choose **Select Another Kernel**.
3. Select **Python Environments**.
4. Choose the `.venv` environment.

### 9.4. Exploring the Examples

The four components in `example_code/` can be explored independently.

It is recommended to start with:

- `Scraping/` to understand how company website content is collected.
- `Summary/` to see how the collected information can be processed and summarised.
- `RAG/` to explore classification supported by external knowledge retrieval.
- `PEFT/` to explore the adaptation of pre-trained language models.

Each component may have its own dependencies, configuration requirements and execution instructions. These should be checked in the relevant notebooks and accompanying files before running the examples.

### 9.5. Local Development

For local development, Python dependencies are defined through the project configuration and lock file.

The `pyproject.toml` specifies Python 3.12 or later as the project requirement.

Quarto is used to build the project's documentation website.

Some examples may additionally require access to external APIs, language models, vector databases or suitable computational resources.

**Important:** API keys, passwords and other credentials should be configured separately and must not be committed to the repository.

## 10. Technologies and Tools

The project combines several technologies used for web scraping, text processing, machine learning and language model applications.

| Technology / Tool | Application |
|---|---|
| Python | Main programming language. |
| Jupyter Notebooks | Interactive development and execution of examples. |
| Onyxia / SSP Cloud | Environment for running practical notebook examples. |
| Quarto | Project documentation and website generation. |
| Playwright | Web scraping, including dynamically generated web pages. |
| Pandas / Polars | Data processing and manipulation. |
| Scikit-learn | Traditional machine learning, vectorisation and model evaluation. |
| TF-IDF | Text representation for classification. |
| Transformers | Working with transformer-based language models. |
| XLM-RoBERTa | Multilingual transformer-based classification. |
| Bielik | Polish-language model used for text processing and summarisation. |
| Groq API | Synthetic data generation. |
| ChromaDB | Vector database used in the RAG research. |
| PEFT / LoRA | Parameter-efficient language model adaptation. |

The exact dependencies required for each practical implementation should be checked in the corresponding project configuration and notebooks.

## 11. Limitations and Further Development

The project addresses several challenges associated with automated business activity classification.

### Data-related challenges

- Imbalanced training datasets and insufficient examples for certain classification categories.
- Variability in the quality, length and structure of company website descriptions.
- Multilingual website content and differences in terminology used by enterprises.
- The potential presence of irrelevant or outdated information on company websites.
- The need to validate synthetically generated training examples.

### Classification-related challenges

- Increasing complexity when moving from broader two-digit categories to more detailed four-digit codes.
- Difficulties in distinguishing between closely related business activities.
- Dependence on the quality and representativeness of training data.
- The need to assess model generalisation to enterprises not represented in the training dataset.

### Further research directions

The project explores several possible ways to address these challenges:

- Improving text extraction and summarisation methods.
- Expanding and balancing training datasets.
- Investigating the contribution of synthetic data to classification performance.
- Comparing traditional machine learning with transformer-based models.
- Improving RAG through better retrieval and knowledge base preparation.
- Exploring PEFT and LoRA for adapting language models to the classification task.
- Assessing the reliability and practical applicability of automated predictions.

Automated predictions should be treated as decision-support information rather than definitive classifications. Their practical application requires appropriate validation and, where necessary, expert review.

## 12. Project Documentation and References

The repository is accompanied by a Quarto-based documentation website containing additional information about the methodology, data sources and experimental results.

The main documentation sections are:

| Documentation | Content |
|---|---|
| [Introduction](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/) | Project background, objectives and general overview. |
| [Data Source](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/) | Description of web data and synthetic data generation. |
| [Model Approach](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/) | Text preprocessing, summarisation, vectorisation and classification methods. |
| [Results](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/) | Experimental results and model performance comparisons. |
| [Current Research](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/) | Ongoing work on RAG and LoRA. |

Additional information about the broader AIML4OS project and WP10 is available through the following resources:

- [AIML4OS – official project website](https://cros.ec.europa.eu/)
- [AIML4OS – GitHub organisation](https://github.com/AIML4OS)
- [AIML4OS WP10 – From Text to Code](https://github.com/AIML4OS/WP10)

## 13. Acknowledgements

This work was carried out by the Polish team of **Statistics Poland** within Work Package 10 (WP10) – Text-to-Code, Cluster 2 of the European AIML4OS project.

The work contributes to the exploration of AI and machine learning methods for improving classification and coding processes in official statistics.

**Organisation:** Statistics Poland  
**Project:** AIML4OS – Artificial Intelligence and Machine Learning for Official Statistics  
**Work Package:** WP10 – Text-to-Code  
**Cluster:** Cluster 2 – Comparing Approaches to NACE Classification: From Traditional Methods to LLMs and RAG

---

*This repository documents the methodological work, experiments and practical implementations developed by the Polish team. The examples are intended to support knowledge sharing and further exploration of AI-based methods for business activity classification.*