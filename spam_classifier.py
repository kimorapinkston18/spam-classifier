"""Naive Bayes spam classifier built from scratch."""
import math
import re
from collections import defaultdict


def tokenize(text):
    return re.findall(r"[a-z']+", text.lower())


class NaiveBayesClassifier:
    def __init__(self, smoothing=1.0):
        self.smoothing = smoothing
        self.class_counts = defaultdict(int)
        self.word_counts = defaultdict(lambda: defaultdict(int))
        self.vocab = set()
        self.total_docs = 0

    def train(self, samples):
        for text, label in samples:
            self.class_counts[label] += 1
            self.total_docs += 1
            for word in tokenize(text):
                self.word_counts[label][word] += 1
                self.vocab.add(word)

    def predict(self, text):
        words = tokenize(text)
        scores = {}
        for label, count in self.class_counts.items():
            log_prob = math.log(count / self.total_docs)
            total_words = sum(self.word_counts[label].values())
            denom = total_words + self.smoothing * len(self.vocab)
            for word in words:
                wc = self.word_counts[label][word]
                log_prob += math.log((wc + self.smoothing) / denom)
            scores[label] = log_prob

        best_label = max(scores, key=scores.get)
        max_score = max(scores.values())
        exps = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exps.values())
        probs = {k: v / total for k, v in exps.items()}
        return best_label, probs


TRAINING_DATA = [
    ("Win a free iPhone now, click here!", "spam"),
    ("Congratulations! You've won a $1000 gift card.", "spam"),
    ("URGENT: Your account has been compromised, verify now.", "spam"),
    ("Cheap meds available, order online today.", "spam"),
    ("Lose 20 pounds in one week with this miracle pill.", "spam"),
    ("Make $5000 from home, no experience required.", "spam"),
    ("Limited offer! Click link to claim your prize.", "spam"),
    ("Hot singles in your area waiting to meet you.", "spam"),
    ("You are pre-approved for a $10,000 loan.", "spam"),
    ("Free vacation to the Bahamas, claim now!", "spam"),

    ("Hey, are we still on for lunch tomorrow?", "ham"),
    ("The meeting has been moved to 3pm.", "ham"),
    ("Can you send me the report by Friday?", "ham"),
    ("Happy birthday! Hope you have a great day.", "ham"),
    ("Just landed at the airport, will call you soon.", "ham"),
    ("Thanks for the help with the project yesterday.", "ham"),
    ("Are you free this weekend for a movie?", "ham"),
    ("Don't forget to pick up milk on your way home.", "ham"),
    ("The package arrived in good condition.", "ham"),
    ("Reminder: dentist appointment next Tuesday at 10am.", "ham"),
]


def main():
    clf = NaiveBayesClassifier()
    clf.train(TRAINING_DATA)

    test_messages = [
        "Congratulations, you won a free prize!",
        "Hey want to grab coffee tomorrow?",
        "URGENT verify your account now",
        "Reminder about the meeting at 4pm",
        "Click here to claim your $500 gift card",
    ]

    print(f"Trained on {clf.total_docs} samples, vocab size {len(clf.vocab)}\n")
    for msg in test_messages:
        label, probs = clf.predict(msg)
        print(f"[{label.upper():>4}] (spam={probs.get('spam', 0):.2%}) {msg}")


if __name__ == "__main__":
    main()
