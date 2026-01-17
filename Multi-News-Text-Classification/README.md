# Turkish News Text Classification

Multi-class text classification system for Turkish news articles using Machine Learning algorithms.

## Overview

This project implements a multi-class news text classifier that categorizes Turkish news articles into 7 distinct categories:
- **Siyaset** (Politics)
- **Dünya** (World)
- **Ekonomi** (Economy)
- **Kültür** (Culture)
- **Sağlık** (Health)
- **Spor** (Sports)
- **Teknoloji** (Technology)

## Dataset

- **Dataset**: TTC-4900 (Turkish Text Categorization)
- **Total Articles**: 4,900
- **Categories**: 7 balanced categories
- **Language**: Turkish

## Installation

### Requirements
- Python 3.8+

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/turkish-news-text-classifier.git
cd turkish-news-text-classifier
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Place the dataset file `7allV03.csv` in the project directory.

2. Run the classification script:
```bash
python multi_class_news_text_classification.py
```

The script will:
- Load and preprocess the Turkish news dataset
- Train two classification models:
  - Naive Bayes (MultinomialNB)
  - Logistic Regression
- Generate evaluation metrics and visualizations
- Save performance comparison charts as PNG files

## Project Pipeline

### 1. Text Preprocessing
- Convert to lowercase
- Remove punctuation and special characters
- Remove numbers
- Remove Turkish stopwords
- Clean line breaks

### 2. Feature Extraction
- TF-IDF (Term Frequency-Inverse Document Frequency) vectorization
- Max features: 5,000 most frequent terms

### 3. Model Training
Two classification algorithms are implemented:
- **Naive Bayes**: Probabilistic classifier
- **Logistic Regression**: Linear discriminative model

### 4. Evaluation
- Accuracy score
- Classification report (precision, recall, F1-score)
- Confusion matrix visualization

## Results

Models are evaluated on a 80-20 train-test split:

| Model | Accuracy |
|-------|----------|
| Naive Bayes | ~90.10% |
| Logistic Regression | ~90.51% |

## Output Files

The script generates the following visualization files:
- `category_distribution.png` - Distribution of articles across categories
- `confusion_matrix_nb.png` - Confusion matrix for Naive Bayes
- `model_comparison.png` - Performance comparison chart

## Project Structure

```
turkish-news-text-classifier/
├── multi_class_news_text_classification.py  # Main script
├── 7allV03.csv                             # Dataset file
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Git ignore file
├── LICENSE                                 # MIT License
└── README.md                               # This file
```

## Dependencies

- **pandas**: Data manipulation and analysis
- **numpy**: Numerical computing
- **scikit-learn**: Machine learning algorithms and preprocessing
- **matplotlib**: Data visualization
- **seaborn**: Statistical data visualization
- **kagglehub**: Kaggle dataset download (optional)

## Algorithm Details

### Naive Bayes
- Probabilistic classifier based on Bayes' theorem
- Assumes feature independence
- Efficient and fast for text classification

### Logistic Regression
- Linear classification algorithm
- Learns feature weights
- Better performance on this dataset

## Turkish Stopwords

The model filters the following Turkish stopwords:
`ve`, `ile`, `bir`, `bu`, `şu`, `o`, `ama`, `fakat`, `lakin`, `da`, `de`, `ki`, `için`, `gibi`, `kadar`, `en`, `çok`, `daha`

## Author

Bkaan

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## References

- **Dataset**: [TTC-4900 - Turkish Text Categorization Dataset](https://www.kaggle.com/datasets/savasy/ttc4900)
- **Scikit-learn**: [Machine Learning Library](https://scikit-learn.org/)

## Acknowledgments

- Kaggle for providing the TTC-4900 dataset
- Open source ML community
