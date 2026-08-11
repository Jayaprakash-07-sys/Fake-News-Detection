import pandas as pd 
import numpy as np 
import re 
import string 
 
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import TfidfVectorizer 
from sklearn.naive_bayes import MultinomialNB 
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix 
fake = pd.read_csv("fake.csv") 
real = pd.read_csv("true.csv") 
 
fake["label"] = 0 
real["label"] = 1 
 
data = pd.concat([fake, real], axis=0) 
 
data = data.sample(frac=1).reset_index(drop=True) 
 
print(data.head())  
def clean_text(text): 
    text = str(text).lower() 
    text = re.sub(r'\[.*?\]', '', text) 
    text = re.sub(r'https?://\S+|www\.\S+', '', text) 
    text = re.sub(r'<.*?>+', '', text) 
    text = re.sub(r'[%s]' % re.escape(string.punctuation), '', text) 
    text = re.sub(r'\n', '', text) 
    text = re.sub(r'\w*\d\w*', '', text) 
 
    return text 
 
data["text"] = data["text"].apply(clean_text) 
 
 
X = data["text"] 
y = data["label"] 
 
X_train, X_test, y_train, y_test = train_test_split( 
    X, 
    y, 
    test_size=0.2, 
    random_state=42 
) 

vectorizer = TfidfVectorizer(max_features=5000) 
 
X_train_tfidf = vectorizer.fit_transform(X_train) 
X_test_tfidf = vectorizer.transform(X_test) 

model = MultinomialNB() 
 
model.fit(X_train_tfidf, y_train) 

y_pred = model.predict(X_test_tfidf) 
 
print("Accuracy:", accuracy_score(y_test, y_pred)) 
 
print("\nClassification Report:\n") 
print(classification_report(y_test, y_pred)) 
 
print("\nConfusion Matrix:\n") 
print(confusion_matrix(y_test, y_pred)) 
 
def predict_news(news): 
 
    news = clean_text(news) 
 
    vector = vectorizer.transform([news]) 
 
    prediction = model.predict(vector) 
 
    if prediction[0] == 1: 
        return "REAL NEWS" 
    else: 
        return "FAKE NEWS"
