# Automated Fact Checking For Climate Science Claims

This project is part of the COMP90042 Natural Language Processing course at the University of Melbourne, Semester 1, 2023.

![giphy](https://github.com/qvunguyen/automated_fact_checking_system/assets/125786884/7a936c57-ee06-4297-8fca-6a955e2d2236)

## Table of Contents

- [Introduction](#introduction)
- [Data](#data)
- [Methodologies](#methodologies)
- [Results](#results)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [License](#license)
- [Contact](#contact)

## Data

The project dataset is available at: [Google Drive](https://drive.google.com/drive/folders/1ytu9cuuy72Xqp5WS2qzvflwKsqMoA96b?usp=drive_link)

**Dataset Files:**

- `train-claims.json`, `dev-claims.json`: JSON files for the labelled training and development sets
- `test-claims-unlabelled.json`: JSON file for the unlabelled test set
- `evidence.json`: JSON file containing evidence passages (i.e., the "knowledge source")
- `dev-claims-baseline.json`: JSON file containing predictions of a baseline system on the development set
- `eval.py`: Python script to evaluate system performance

## Introduction

In the age of disinformation, reliable fact-checking methods are essential. This project aims to develop an automated fact-checking system for climate science claims. The system uses a two-step approach: evidence retrieval and claim classification.

## Methodologies

### Evidence Retrieval

Three models were experimented with for evidence retrieval:

1. **BM25**: A probabilistic information retrieval model that considers term frequency, inverse document frequency, and document length.
2. **Dense Retrieval**: Uses complex language models to comprehend text semantics and retrieve relevant documents.
3. **Ensemble Model**: Combines the strengths of both BM25 and Dense Retrieval.

### Claim Classification

For claim classification, traditional machine learning classifiers were tested, as well as a transformer-based model:

1. **Gaussian Naive Bayes**
2. **Logistic Regression**
3. **Support Vector Machines (SVMs)**
4. **Random Forest**
5. **DistilBERT**: A transformer-based model that excels in NLP tasks.

## Results

The system struggled in both evidence retrieval and claim categorisation, highlighting the complexity of automated fact-checking. It requires sophisticated models that can understand complicated language contexts and semantic linkages.

## Future Work

The results provide the groundwork for future study and the creation of more comprehensive and effective fact-checking systems to counteract disinformation. Future work will focus on:

- Refining phrase embeddings and the ranking mechanism for the evidence retrieval model
- Researching other architectures or attention processes for the claim classification model
- Exploring ensemble approaches for improved performance
- Investigating advanced transformer models for better semantic understanding

## Project Structure

```
automated_fact_checking_system/
├── README.md                  # This file
├── project_code.ipynb         # Main Jupyter notebook with all code
├── project_report.pdf         # Detailed project report
├── project_spec.pdf           # Project specifications
└── project-data/             # Data folder (to be downloaded separately)
    ├── train-claims.json
    ├── dev-claims.json
    ├── test-claims-unlabelled.json
    ├── evidence.json
    ├── dev-claims-baseline.json
    └── eval.py
```

## Installation

### Prerequisites

This project requires Python 3.7+ and is designed to run on Google Colab with Google Drive integration.

### Required Libraries

Install the required Python libraries using the following commands:

```bash
pip install transformers rank-bm25 tabulate imbalanced-learn accelerate
pip install nltk numpy pandas matplotlib scikit-learn torch tqdm
```

**Note:** The following are built-in Python modules and do not need separate installation: `os`, `json`, `re`, `pickle`, `collections`, `random`, `heapq`, `concurrent.futures`

## How to Run

**Note:** This code is designed to run on Google Colab with Google Drive mounted.

### Project Workflow

The notebook is organized into 4 main steps:

0. **Environment Setup and Import Libraries**
1. **Preprocessing and Data Exploration**
2. **Build a Retrieval System**
3. **Build Classifier**
4. **System Integration**

### Step-by-Step Instructions

1. **Mount Google Drive:**
   - Execute ONLY the first two code cells under "Mount Google Drive" and "Create a new folder for project on Drive"
   - This will mount your Colab session to Google Drive and create a "project" folder in "My Drive"

2. **Setup Data:**
   - Download the dataset from the [Data link](#data) above
   - Copy the "project-data" folder into the "project" folder created in step 1

3. **Configure Paths:**

   The default paths are set as:
   ```python
   path = '/content/drive/MyDrive/project'              # Path for code and project data
   data_path = '/content/drive/MyDrive/project/project-data'  # Path of project data
   ```

   If you use different paths, update these variables accordingly.

4. **Run the Notebook:**
   - After setup, you can run all remaining cells sequentially

### Testing on Custom Dataset

To evaluate the system on a different dataset:

1. Load your dataset following the format in "Load dataset" subsection under Step 1
2. In Step 4, under "Predict labels for test data", replace:
   ```python
   data = test_data
   ```
   with:
   ```python
   data = your_data
   ```

### Evaluation

**Important:** The evaluation code cell under "Evaluate final system on dev dataset using eval.py" may throw errors if paths are not configured correctly. If this happens:

1. Comment out the problematic code cell
2. Download `dev-claims-predictions.json` to the folder containing `eval.py`
3. Run the evaluation command from the terminal as specified in the project specifications

## Key Technologies

This project uses the following key technologies and libraries:

### Machine Learning & NLP
- **Transformers**: Transformer models, specifically DistilBERT for claim classification
- **NLTK**: Natural language processing and text preprocessing
- **Scikit-learn**: Traditional machine learning algorithms and evaluation metrics

### Information Retrieval
- **Rank-BM25**: BM25 algorithm for probabilistic information retrieval
- **Dense Retrieval**: Semantic search using embedding models

### Data Processing & Visualization
- **NumPy & Pandas**: Numerical computations and data manipulation
- **Matplotlib**: Data visualization and result plotting

### Deep Learning
- **PyTorch**: Neural network model creation and training
- **Accelerate**: Optimizing PyTorch operations

### Utilities
- **Imbalanced-Learn**: Handling imbalanced datasets with SMOTE and other techniques
- **TQDM**: Progress bars for long-running operations
- **Tabulate**: Formatted table output

## License

Copyright © The University of Melbourne, 2023

## Contact

For questions or inquiries about this project:

**Email:** vunguyen.career@gmail.com

## Acknowledgments

This project was completed as part of the COMP90042 Natural Language Processing course at the University of Melbourne. Special thanks to the course instructors and teaching team for their guidance and support.
