# News Classification Project

A comprehensive Jupyter notebook-based machine learning project for classifying news articles into four categories: **World**, **Sports**, **Business**, and **Science/Tech**.

## Overview

This project demonstrates a complete machine learning pipeline for text classification, including data exploration, preprocessing, feature extraction, model training, and evaluation. Multiple algorithms are implemented and compared to identify the best performer.

## Dataset

**Source**: AG News Classification Dataset from Kaggle  
**Dataset Name**: `amananandrai/ag-news-classification-dataset`

### Classes
- **Class 1 (Index 0)**: World News
- **Class 2 (Index 1)**: Sports News
- **Class 3 (Index 2)**: Business News
- **Class 4 (Index 3)**: Science/Tech News

### Data Statistics
- **Training Samples**: ~120,000
- **Test Samples**: ~7,600
- **Features**: Title, Description, Class Index
- **Balanced**: Relatively balanced across all 4 classes

## Installation

### Requirements
- Python 3.8+
- Jupyter Notebook or JupyterLab
- kagglehub (for dataset download)

### Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn spacy contractions wordcloud kagglehub
python -m spacy download en_core_web_sm
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

## Notebook Structure

### 1. **Imports & Setup**
All necessary libraries are imported including data processing, visualization, NLP, and ML tools.

### 2. **Data Loading**
- Downloads the AG News dataset from Kaggle
- Loads training and test datasets as pandas DataFrames

### 3. **Exploratory Data Analysis (EDA)**
- Display sample records
- Check data shape and info
- Identify duplicates
- Class distribution visualization (pie chart)
- Word clouds for each news category to identify common keywords

### 4. **Data Preprocessing**
Two-stage text cleaning process:

**Stage 1 - Text Cleaning:**
- Remove URLs (http://, https://, www., domain-only)
- Convert HTML entities (&quot;, &lt;, etc.) to actual characters
- Normalize whitespace and convert to lowercase

**Stage 2 - Advanced Preprocessing:**
- Expand contractions (don't → do not)
- Tokenization using spaCy
- Lemmatization (buying → buy)
- Remove stopwords
- Filter non-alphabetic tokens

**Pipeline:**
- Combine Title and Description
- Apply both cleaning stages
- Convert labels from [1,2,3,4] to [0,1,2,3]

### 5. **Feature Extraction**
- **TF-IDF Vectorization** with:
  - Max features: 5,000
  - N-gram range: (1, 2) - unigrams and bigrams
- Splits data into X_train, y_train, X_test, y_test

### 6. **Model Training with Cross-Validation**
5 different classification models trained with 5-fold stratified cross-validation:

#### **Logistic Regression (Softmax)**
- Algorithm: Logistic regression with multinomial classification
- Solver: LBFGS
- Max iterations: 3,000
- Performance: ~94-95% validation accuracy

#### **Naive Bayes**
- Algorithm: Multinomial Naive Bayes
- Probabilistic approach suitable for text
- Performance: ~85-86% validation accuracy

#### **Support Vector Machine (SVM)**
- Algorithm: Linear SVM
- Loss: Squared hinge
- Max iterations: 3,000
- Performance: ~94-95% validation accuracy

#### **Random Forest**
- Number of trees: 500
- Best for capturing complex patterns
- Performance: ~91-92% validation accuracy

#### **Extra Trees (Extremely Randomized Trees)**
- Number of trees: 500
- Min samples per leaf: 5
- Faster variant of Random Forest
- Performance: ~91-92% validation accuracy

### 7. **Results Comparison**
- Fold-by-fold accuracy for each model
- Mean training and validation accuracies
- Standard deviation of validation scores
- Bar chart comparing validation performance

### 8. **Final Model Evaluation**
Best performing models (Logistic Regression & SVM) are:
- Fitted on full training data
- Evaluated on test set
- Test accuracy reported
- Confusion matrix visualization

## Key Findings

✅ **Best Performers**: Logistic Regression and SVM achieve ~94-95% validation accuracy  
✅ **Good Baseline**: Naive Bayes provides decent results (~85-86%) with fast training  
✅ **Ensemble Methods**: Random Forest and Extra Trees achieve ~91-92% accuracy  
✅ **Balanced Classes**: Model performs consistently across all 4 news categories

## How to Use

1. **Open the Notebook**
   ```bash
   jupyter notebook News_Classification.ipynb
   ```

2. **Run All Cells**
   - Execute cells sequentially from top to bottom
   
3. **Key Sections to Explore**
   - Cells 7-14: Data exploration and visualization
   - Cells 17-20: Text preprocessing pipeline
   - Cells 22-31: Logistic Regression training
   - Cells 32-39: Naive Bayes training
   - Cells 40-45: SVM training
   - Cells 46-53: Random Forest training
   - Cells 54-62: Final evaluation

4. **Visualizations**
   - Word clouds show most frequent words per category
   - Bar chart compares model performance
   - Confusion matrices show classification accuracy per class

## File Descriptions

- **Title**: Article headline
- **Description**: Full or partial article text
- **Class Index**: Category label (1-4, converted to 0-3)
- **text** (created): Combined Title + Description after preprocessing



## Output Metrics

For each model, you'll see:
- **Train Accuracy**: How well model fits training data
- **Validation Accuracy**: How well model generalizes
- **CV Std Dev**: Consistency across folds
- **Test Accuracy**: Final performance on holdout test set
- **Confusion Matrix**: Per-class classification breakdown



