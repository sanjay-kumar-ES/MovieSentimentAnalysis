import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Sample movie reviews dataset  # TF-IDF + Logistic Regression
data = {
    'review': [
        "I absolutely loved this movie! The acting was brilliant and the story was touching.",
        "Terrible movie. Waste of time and money.",
        "An average film, not too bad but not great either.",
        "Fantastic performance by the lead actor, really moving.",
        "I hated the plot, it was so predictable and boring.",
        "Such a masterpiece! Would definitely watch again.",
        "Poor direction and bad dialogue ruined it for me.",
        "Loved the visuals and music, felt very emotional.",
        "Mediocre acting but the cinematography was nice.",
        "Worst movie ever. Don’t bother watching."
    ],
    'sentiment': [
        'positive', 'negative', 'neutral', 'positive', 'negative',
        'positive', 'negative', 'positive', 'neutral', 'negative'
    ]
}

df = pd.DataFrame(data)

# 2️⃣ Simplify to binary classification (positive vs negative)
df = df[df['sentiment'] != 'neutral']

# 3️⃣ Split data
X_train, X_test, y_train, y_test = train_test_split(df['review'], df['sentiment'], test_size=0.3, random_state=42)

# 4️⃣ Convert text to numerical features using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english', max_features=100)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5️⃣ Train logistic regression model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# 6️⃣ Predict on test data
y_pred = model.predict(X_test_tfidf)

# 7️⃣ Evaluate
print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred))

# 8️⃣ Test on a new review
sample_review = ["This movie was full of amazing visuals and I loved every moment!"]
sample_tfidf = vectorizer.transform(sample_review)
pred = model.predict(sample_tfidf)[0]
print(f"\nSample review sentiment: {pred.upper()}")
