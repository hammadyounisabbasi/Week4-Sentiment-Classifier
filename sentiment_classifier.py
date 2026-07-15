# ==========================================================
# Week 4 - Machine Learning Basics
# AI Internship - Glaxit Software Company
#
# Concepts:
# • Classification
# • Training vs Testing
# • Evaluation Metrics
#
# Library:
# • scikit-learn
#
# Output:
# • Post
# • Sentiment
# • Confidence
# ==========================================================
# ==========================================================
# Import Required Libraries
# ==========================================================
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
# ==========================================================
# Step 1 : Create Sample Sentiment Dataset
# ==========================================================
data = {
    "Post": [
        "I love this product",
        "This is amazing",
        "Excellent service",
        "Very happy with the purchase",
        "Fantastic quality",
        "Highly recommended",
        "Best experience ever",
        "I really enjoyed it",
        "Very satisfied",
        "Absolutely wonderful",
        "Worst product",
        "Very bad experience",
        "I hate this",
        "Terrible service",
        "Not recommended",
        "Waste of money",
        "Very disappointed",
        "Poor quality",
        "Awful experience",
        "Completely useless"
    ],
    "Sentiment": [
        "Positive","Positive","Positive","Positive","Positive",
        "Positive","Positive","Positive","Positive","Positive",
        "Negative","Negative","Negative","Negative","Negative",
        "Negative","Negative","Negative","Negative","Negative"
    ]
}
df = pd.DataFrame(data)
print("=" * 60)
print("Dataset")
print("=" * 60)
print(df)
# ==========================================================
# Step 2 : Split Dataset into Training and Testing
# ==========================================================
X = df["Post"]
y = df["Sentiment"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)
print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))
# ==========================================================
# Step 3 : Convert Text into Numbers
# ==========================================================
vectorizer = CountVectorizer()
X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)
# ==========================================================
# Step 4 : Train Machine Learning Model
# ==========================================================
model = MultinomialNB()
model.fit(X_train_vector, y_train)
print("\nModel Training Completed Successfully!")
# ==========================================================
# Step 5 : Test the Model
# ==========================================================
predictions = model.predict(X_test_vector)
accuracy = accuracy_score(y_test, predictions)
print("\nAccuracy :", round(accuracy * 100, 2), "%")
print("\nClassification Report\n")
print(classification_report(y_test, predictions))
# ==========================================================
# Step 6 : Predict New Posts
# ==========================================================
new_posts = [
    "I really love this phone",
    "This product is terrible",
    "Amazing quality and fast delivery",
    "Worst customer support",
    "Excellent work",
    "Very disappointing experience"
]
new_posts_vector = vectorizer.transform(new_posts)
predicted_sentiments = model.predict(new_posts_vector)
confidence_scores = model.predict_proba(new_posts_vector)
# ==========================================================
# Step 7 : Display Results
# ==========================================================
print("\n" + "=" * 75)
print("{:<40} {:<12} {}".format("POST", "SENTIMENT", "CONFIDENCE"))
print("=" * 75)
for post, sentiment, probability in zip(
        new_posts,
        predicted_sentiments,
        confidence_scores):
    confidence = max(probability) * 100
    print("{:<40} {:<12} {:.2f}%".format(
        post[:40],
        sentiment,
        confidence
    ))
# ==========================================================
# Step 8 : Save Predictions
# ==========================================================
result = pd.DataFrame({
    "Post": new_posts,
    "Sentiment": predicted_sentiments,
    "Confidence": [
        round(max(prob) * 100, 2)
        for prob in confidence_scores
    ]
})
result.to_csv("sentiment_predictions.csv", index=False)
print("\nPrediction file saved as:")
print("sentiment_predictions.csv")
print("\nFirst Five Predictions:\n")
print(result.head())
print("\n" + "=" * 60)
print("Week 4 Assignment Completed Successfully!")
print("=" * 60)