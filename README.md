# <img height="18" width="18" src="https://cdn.simpleicons.org/python/00ccff99" /> Cluster 2 - Comparing Approaches to NACE Classification: From Traditional Methods to LLMs and RAG

## Goal

This repository aims to share our experience in NACE classification.

This work was carried out within Work Package 10 "Text-to-Code" (WP10) of the AIMLL4OS project, and more specifically within the Cluster 2: Using RAG, LLMs and Transformers for statistical classification systems.

WP10 aims to explore and apply AI/ML methodologies to enhance the accuracy and efficiency of classification and coding processes used by National Statistical Institutes (NSIs).

You can find more information about WP10 on  the [CROS website](https://cros.ec.europa.eu/book-page/aiml4os-wp10-text-code-experiences-and-potential-use-aiml-classifying-and-coding), its [GitHub Repository](https://github.com/AIML4OS/WP10) and its dedicated [GitHub Pages](https://aiml4os.github.io/WP10/). 

## Our Team - Statistics Poland

  - [Peszat Klaudia](K.Peszat@stat.gov.pl)
  - [Piątkowska Krystyna](K.Piatkowska@stat.gov.pl)
  - [Niewiadomska Ewelina](E.Niewiadomska@stat.gov.pl)
  - [Brzostowska Beata](B.Brzostowska@stat.gov.pl)
  - [Dreger Justyna](J.Dreger@stat.gov.pl)
  - [Związek Marcin](M.Zwiazek@stat.gov.pl)
  - [Markuszewski Tomasz](T.Markuszewski@stat.gov.pl)
  - [Paruch Milena](M.Paruch@stat.gov.pl)


## Pipeline Overview

---

### Step 1 – Scraping data

#### Goal: 
- Get comapanys description to predict NACE (in Poland PKD) category 

---

### Step 2 Summarize the scrapped data
#### Goal
- Generate short, high-quality descriptions that improve RAG retrieval and LLM performance.

---

### Step 3 - RAG 
#### Goal 
- Predict the NACE category using different data sources.


## Code Structure

This project is built using:
1. **Python** - version 3.14.2
2. **ChromaDB** - vector database for storing embeddings
3. **Transformers** - library for working with LLMs
4. **Playwright** - library for scraping dynamic web pages

## Runnable Example

This repository follows the AIML4OS [template](https://aiml4os.github.io/training-material-starting-pack/) provided by the [Work Package 6](https://cros.ec.europa.eu/book-page/aiml4os-wp6-knowledge-repository-and-training-materials).

It demonstrates the work carried out within WP10 and its cluster through a runnable example, linked to an SSP-Cloud service with a toy dataset and all dependencies preconfigured.

You can test our example code on Onyxia. Click the button below to launch Onyxia with the Visual Studio Code service and our repository already loaded.

<a href="https://datalab.sspcloud.fr/launcher/ide/vscode-python?name=example_code_PL&version=2.5.7&s3=default&resources.requests.cpu=«25900m»&resources.requests.memory=«171Gi»&resources.limits.cpu=«30000m»&resources.limits.memory=«200Gi»&init.personalInit=«https%3A%2F%2Fraw.githubusercontent.com%2FAIML4OS%2FWP10_Cluster2_NACEClassification_PL%2Frefs%2Fheads%2Fmain%2Finit_workspace.sh»&git.repository=«https%3A%2F%2Fgithub.com%2FAIML4OS%2FWP10_Cluster2_NACEClassification_PL.git»&git.branch=«main»&autoLaunch=true" target="_blank" rel="noopener" data-original-href="https://datalab.sspcloud.fr/launcher/ide/vscode-python?name=example_code_PL&version=2.5.7&s3=default&resources.requests.cpu=«25900m»&resources.requests.memory=«171Gi»&resources.limits.cpu=«30000m»&resources.limits.memory=«200Gi»&init.personalInit=«https%3A%2F%2Fraw.githubusercontent.com%2FAIML4OS%2FWP10_Cluster2_NACEClassification_PL%2Frefs%2Fheads%2Fmain%2Finit_workspace.sh»&git.repository=«https%3A%2F%2Fgithub.com%2FAIML4OS%2FWP10_Cluster2_NACEClassification_PL.git»&git.branch=«main»&autoLaunch=true"><img src="https://custom-icon-badges.demolab.com/badge/SSP%20Cloud-Launch_with_VSCode-blue?logo=vsc&amp;logoColor=white" alt="Onyxia"></a>

### How to set enviorment

Check Python interpreter
1. Open Command Palette and change Python interpreter:

    *ctr+shift+p  or f1*

    *Python: Select Interpreter > Enter interpreter path > /home/onyxia/work/WP10_Cluster2_NACEClassification_PL/example_code/.venv/bin/python*


2. Open Jupyter notebook file and change kernel:

    *change kernel  -> Select another kernel > Python enviorments > .venv*

## Useful Documentation and Links

[Statistics Poland](https://stat.gov.pl/en/)

[Cluster 2 - Comparing Approaches to NACE Classification](https://aiml4os.github.io/WP10_Cluster2_NACEClassification_PL/)