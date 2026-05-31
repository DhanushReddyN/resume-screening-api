import pandas as pd

df = pd.read_csv("dataset/Resume Screening.csv")

# print(df.shape)
# print(df.columns)
# print(df.head())

# print(df.isnull().sum())

# print(df["Category"].value_counts())

# print(df.loc[0, "Resume"][:2000])

# Preprocess the resume text
from utils.preprocess import clean_resume

sample = df.loc[0, "Resume"]

# print("BEFORE:\n")
# print(sample[:500])

# print("\nAFTER:\n")
# print(clean_resume(sample[:500]))

# Apply the cleaning function to the entire "Resume" column

df["cleaned_resume"] = df["Resume"].apply(clean_resume)
#print(df[["Category", "cleaned_resume"]].head())


# Encode the target variable
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
df["Category"] = encoder.fit_transform(df["Category"])
#print(df["Category"].head())


# Vectorize the cleaned resume text using TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(stop_words="english")

X = tfidf.fit_transform(df["cleaned_resume"])
y = df["Category"]

# print(X.shape)
# print(y.shape)

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# print(X_train.shape)
# print(X_test.shape)

# Train a logistic regression model
from sklearn.linear_model import LogisticRegression
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# Evaluate the model
from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Print classification report
# from sklearn.metrics import classification_report
# print(classification_report(y_test, y_pred))


# Save the model, tfidf vectorizer, and label encoder using pickle
import pickle

pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(tfidf, open("models/tfidf.pkl", "wb"))
pickle.dump(encoder, open("models/encoder.pkl", "wb"))

print("Saved Successfully!")