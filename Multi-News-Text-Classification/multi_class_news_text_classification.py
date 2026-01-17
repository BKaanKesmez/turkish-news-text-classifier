# -*- coding: utf-8 -*-
"""
Multi-Class News Text Classification Using TTC-4900 Dataset And Project Report
"""

import kagglehub
import os
import pandas as pd
import numpy as np
import re
import string
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

print("Loading Dataset...")
# CSV file is in the same directory
csv_path = os.path.join(os.path.dirname(__file__), '7allV03.csv')

print(f"Loading data from: {csv_path}")
df = pd.read_csv(csv_path)

print("Original Columns:", df.columns)

df.columns = ['category', 'text']

# Check the data
print(f"\nTotal Data Count: {len(df)}")
print("\nFirst 5 Row:")
print(df.head())

# Checking the Categories (It must be 7 )
print("\nCategories:", df['category'].unique())

# Visulasition
plt.figure(figsize=(10,5))
sns.countplot(y=df['category'], palette='viridis')
plt.title('Category Distribution')
plt.savefig('category_distribution.png')
plt.close()

# 3. Text Cleaning (Preprocessing)
# Turkish stopwords
stop_words = ['ve', 'ile', 'bir', 'bu', 'şu', 'o', 'ama', 'fakat', 'lakin', 'da', 'de', 'ki', 'için', 'gibi', 'kadar', 'en', 'çok', 'daha']

def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    # Remove punctuation
    text = re.sub(f'[{string.punctuation}]', '', text)
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Clean line breaks
    text = text.replace('\n', ' ').replace('\r', '')
    # Stopwords cleaning
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

df['clean_text'] = df['text'].apply(clean_text)

print("Cleaned Example Data:")
print(df['clean_text'].iloc[0][:150])

# 4. Preparing the Data
le = LabelEncoder()
df['label'] = le.fit_transform(df['category']) # Convert categories to numbers (0,1,2..)

X_train, X_test, y_train, y_test = train_test_split(
    df['clean_text'],
    df['label'], 
    test_size=0.2, # %20 Test, %80 Training
    random_state=42
)

# TF-IDF Vectorizer
tfidf = TfidfVectorizer(max_features=5000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# Model Training - Naive Bayes
nb_model = MultinomialNB()
nb_model.fit(X_train_vec, y_train)
y_pred = nb_model.predict(X_test_vec)

# 5. Results and Report
print("Model Success (Accuracy):", accuracy_score(y_test, y_pred))
print("\nCategorization Report:\n")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# Confusion Matrix Graph
plt.figure(figsize=(10,8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix (Which class was confused with which?)')
plt.xlabel('Predicted')
plt.ylabel('Real')
plt.savefig('confusion_matrix_nb.png')
plt.close()

print("Training the Logistic Regression model...")

# We set max_iter=1000 so that the model has enough time to learn
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_vec, y_train)

# Prediction
y_pred_lr = lr_model.predict(X_test_vec)

# Results
lr_acc = accuracy_score(y_test, y_pred_lr)
print(f"\nLogistic Regression Accuracy: {lr_acc:.4f}")
print("-" * 30)
print(classification_report(y_test, y_pred_lr, target_names=le.classes_))

# Combine scores
models = ['Naive Bayes', 'Logistic Regression']
accuracies = [accuracy_score(y_test, y_pred), lr_acc]

# Comparison Chart
plt.figure(figsize=(8, 5))
sns.barplot(x=models, y=accuracies, palette='magma')
plt.ylim(0, 1.1) # Y-axis between 0 and 1
plt.title('Model Performance Comparison (Accuracy)')
plt.ylabel('Accuracy Rate')

for i, v in enumerate(accuracies):
    plt.text(i, v + 0.02, f"%{v*100:.2f}", ha='center', fontweight='bold')

plt.savefig('model_comparison.png')
plt.close()

"""Project Report: Multi-Class News Text Classification

1. Introduction & Objective
The primary objective of this project is to build an NLP pipeline to classify Turkish news articles into seven distinct categories (Politics, Sports, Economy, World, Health, Technology, Culture-Arts). The TTC-4900 dataset, consisting of labeled news texts, was used for training and evaluation.

2. Methodology
2.1. Dataset Description

Source: TTC-4900(7allV03.csv) (Turkish Text Categorization) dataset.

Structure: 7 balanced categories.

Task: Multi-class classification.

2.2. Pre-processing Pipeline To ensure the quality of the input data, the following "traditional NLP" steps were applied:

Normalization: All text was converted to lowercase.

Noise Removal: Punctuation marks, digits, and special characters were removed.

Stopword Removal: Common Turkish stopwords (e.g., "ve", "ile", "bir") were filtered out to focus on meaningful content.

2.3. Feature Extraction


TF-IDF (Term Frequency-Inverse Document Frequency): The textual data was vectorized using TF-IDF to reflect the importance of words within the corpus, limiting the features to the top 5,000 most frequent terms.

3. Algorithm Comparison
Two different machine learning approaches were implemented and compared as requested in the project guidelines:

Naive Bayes (MultinomialNB): Chosen for its efficiency in text classification tasks and probabilistic approach.

Logistic Regression: Chosen to establish a linear decision boundary and compare performance against the probabilistic model.

4. Experimental Results
Both models were evaluated on the test set (20% split). The accuracy scores are as follows:

Naive Bayes Accuracy: 90.10%

Logistic Regression Accuracy: 90.51%

As seen in the comparison chart above, both models achieved high performance, demonstrating the effectiveness of the pre-processing steps.

5. Conclusion and Discussion
Performance: Logistic Regression slightly outperformed Naive Bayes by a margin of 0.41%.

Analysis: The results indicate that the dataset is well-structured and the TF-IDF features are highly discriminative for these categories. While Naive Bayes assumes independence between features (words), Logistic Regression discriminates classes by learning the weights of the features.

Final Verdict: Although Logistic Regression provided the highest accuracy (90.51%), the computational cost and performance of Naive Bayes (90.10%) make both models viable solutions for this specific problem.
"""