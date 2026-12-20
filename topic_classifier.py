# By Neal H
# Group: 33
# Subject: Text Mining for AI
# My Task: 3


# importing all necessary libraries

import re
import tarfile
import zipfile
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

random_state = 42


# unpackage the datasets

with zipfile.ZipFile("archive (1).zip", 'r') as z:
    with z.open("Restaurant_Reviews.tsv") as f:
        df_rest = pd.read_csv(f, sep="\t", quoting=3)
rest_texts = df_rest["Review"].dropna().astype(str).tolist()

with zipfile.ZipFile("archive.zip", "r") as z:
    with z.open("Reviews.csv") as f:
        df_books = pd.read_csv(f, encoding="latin-1")

# books need more code as the dataset is not clean and has many sentences in a single review. We will split them into sentences and filter out those that are too short or too long.

book_sentences = []
for review in df_books["ReviewContent"].dropna().astype(str):
    for sent in re.split(r"(?<=[.!?])\s+", review.strip()):
        if 8 <= len(sent.split()) <= 35:
            book_sentences.append(sent)

# movie reviews are split into negative and positive reviews. We will read both files and combine them into a single list of sentences.

movie_texts = []
with tarfile.open("rt-polaritydata.tar.gz", "r:*") as t:
    for member in ["rt-polaritydata/rt-polarity.pos", "rt-polaritydata/rt-polarity.neg"]:
        lines = t.extractfile(member).read().decode("latin-1").splitlines()
        movie_texts.extend([line.strip() for line in lines if line.strip()])

print(f"loaded -> Restaurants: {len(rest_texts)}, Books: {len(book_sentences)}, Movies: {len(movie_texts)}")

# sample about 1000 sentences from each category to create a balanced training set

n = len(rest_texts)

train_df = pd.concat([
    pd.DataFrame({"text": rest_texts, "topic": "restaurant"}),
    pd.DataFrame({"text": book_sentences, "topic": "book"}).sample(n=n, random_state=random_state),
    pd.DataFrame({"text": movie_texts, "topic": "movie"}).sample(n=n, random_state=random_state),  
],ignore_index=True).sample(frac=1, random_state=random_state)

# model pipeline

model = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), max_features=10000, stop_words="english")),
    ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
])

model.fit(train_df["text"], train_df["topic"])

# loading the testset and optaining all data, then printing the classification report and confusion matrix. Finally, we will save all missclassified sentences to a csv file.

test_df = pd.read_csv("sentiment-topic-test-2026 (1).tsv", sep="\t")

preds = model.predict(test_df["text"])
labels = ["book", "movie", "restaurant"]

print("\nClassification Report")
print(classification_report(test_df["topic"], preds, labels=labels, digits=3))

print("Confusion Matrix (rows = true, cols = predicted)")
print(pd.DataFrame(confusion_matrix(test_df["topic"], preds, labels=labels), index=labels, columns=labels))

test_df["predicted_topic"] = preds
errors = test_df[test_df["topic"] != test_df["predicted_topic"]]
errors.to_csv("topic-errors.csv", index=False)
print(f"Saved {len(errors)} missclassified sentences to topic_errors.csv")