# Spam Classifier

A from-scratch Naive Bayes spam classifier in pure Python. No scikit-learn, no NLTK — just math and a small built-in training set so it runs anywhere.

## Run

```bash
python spam_classifier.py
```

Output:
```
Trained on 20 samples, vocab size 96

[SPAM] (spam=99.21%) Congratulations, you won a free prize!
[ HAM] (spam=2.14%) Hey want to grab coffee tomorrow?
[SPAM] (spam=98.76%) URGENT verify your account now
[ HAM] (spam=3.02%) Reminder about the meeting at 4pm
[SPAM] (spam=99.55%) Click here to claim your $500 gift card
```

## How it works

This is a multinomial Naive Bayes classifier with Laplace smoothing.

For each class `c` and message words `w₁..wₙ`:

```
score(c) = log P(c) + Σ log P(wᵢ | c)
```

Where `P(wᵢ | c) = (count(wᵢ, c) + α) / (Σ count(w, c) + α · |V|)`.

The class with the highest score wins. We exponentiate and normalize for human-readable probabilities.

## Use as a library

```python
from spam_classifier import NaiveBayesClassifier

clf = NaiveBayesClassifier()
clf.train([
    ("free money now", "spam"),
    ("see you tomorrow", "ham"),
    # ...
])

label, probs = clf.predict("free prize!")
print(label, probs)
```

## Notes

The built-in dataset is tiny (20 messages) — for production accuracy, train on something like the SMS Spam Collection (~5,500 labeled SMS messages, public domain).
