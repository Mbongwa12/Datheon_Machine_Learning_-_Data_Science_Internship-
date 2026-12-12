# Sentiment Classification of Customer Reviews

An NLP pipeline that cleans and tokenises review text, converts it to TF-IDF
features, and classifies sentiment as positive or negative with Multinomial
Naive Bayes and Logistic Regression.

**Headline results**

| Corpus | Model | Test accuracy | ROC-AUC |
|---|---|---|---|
| Product reviews (short sentences) | Multinomial NB | 79.8% | 0.862 |
| Product reviews (short sentences) | Logistic Regression | 78.7% | 0.860 |
| Movie reviews (long documents) | Multinomial NB | 81.5% | 0.912 |
| Movie reviews (long documents) | Logistic Regression | **87.3%** | **0.946** |

---

## Contents

| File | What it is |
|---|---|
| `Sentiment_NLP_Classifier.ipynb` | The pipeline. Already executed — all charts and tables are embedded, so it can be read without running anything. |
| `sentiment_reviews.csv` | The supplied 10-review starter file, used as an external test set. |
| `requirements.txt` | Python packages needed to re-run it. |
| `README.md` | This file. |

## How to run it

```bash
pip install -r requirements.txt
jupyter notebook Sentiment_NLP_Classifier.ipynb
```

Then **Kernel → Restart & Run All**. Runtime is about 90 seconds.

The notebook downloads its corpora from NLTK on first run (roughly 60 MB:
`product_reviews_1`, `product_reviews_2`, `movie_reviews`, `sentence_polarity`,
`stopwords`, `wordnet`). It checks what is already on disk first, so later runs
need no network.

---

## About the starter file

`sentiment_reviews.csv` holds **10 rows**. That is a specimen of the input
format, not a training set — an 80/20 split would leave 8 training rows and 2
test rows, and the vocabulary would be about 90 distinct words. Any accuracy
computed from it would be noise.

So the notebook trains and benchmarks on two properly sized corpora that ship
with NLTK, and uses the 10 supplied reviews as an **external smoke test** —
unseen data from a different domain, which is a harder and more honest check
than a random split of the training data.

| Corpus | Size | Style | Why it was chosen |
|---|---|---|---|
| Hu & Liu *Customer Review Data* | 3,630 labelled sentences | short, one-line **product** reviews | same domain and length as the starter file |
| Pang & Lee `movie_reviews` | 2,000 documents | long **movie** reviews | second benchmark; shows the pipeline on long text |

---

## The pipeline

1. **Strip HTML** — scraped reviews carry `<br />` and similar.
2. **Lowercase.**
3. **Remove punctuation and digits**, keeping the apostrophe so `doesn't`
   survives as one token.
4. **Remove stopwords**, except negations (see below).
5. **Lemmatise** with WordNet — *works / working / worked* collapse to *work*.
   Preferred to stemming because it returns real words, which keeps the
   feature-importance chart readable.
6. **TF-IDF**, `max_features=5000`, with `ngram_range=(1,2)`, `min_df=2` and
   `sublinear_tf=True`.
7. **Classify** with `MultinomialNB(alpha=0.3)` and
   `LogisticRegression(class_weight="balanced")`.

### The negation decision

NLTK's English stopword list contains `not`, `no`, `never`, `n't`. Removing them
turns *"not worth the money"* into *"worth money"* — the opposite sentiment. The
notebook keeps negations and runs an ablation to measure what that is worth:

| Corpus | Model | Negations removed | Negations kept | Gain |
|---|---|---|---|---|
| Product | Logistic Regression | 0.759 | 0.787 | **+2.8 pts** |
| Product | Multinomial NB | 0.787 | 0.798 | **+1.1 pts** |
| Movie | Logistic Regression | 0.873 | 0.873 | 0.0 |
| Movie | Multinomial NB | 0.823 | 0.815 | −0.8 pts |

Worth 1–3 accuracy points on short reviews, irrelevant on long ones — in a
700-word review there is plenty of other sentiment to go on, but in a one-line
review the negation may be the entire signal.

---

## Why the two models swap places

Naive Bayes wins (narrowly) on short product sentences; Logistic Regression wins
clearly on long movie reviews.

Naive Bayes assumes words are independent given the class. In a one-line review
there are few words and little chance for that assumption to hurt, and its
strong smoothing copes well with sparse evidence. In a 700-word review the
assumption compounds across hundreds of correlated terms, while Logistic
Regression weighs them jointly and discounts redundancy. Neither model is better
in the abstract — the length of the text decides.

---

## `predict_sentiment()`

```python
predict_sentiment("Absolutely brilliant, the battery lasts for days.")
# {'review': ...,
#  'sentiment': 'positive',
#  'confidence_band': 'positive',
#  'p_positive': 0.829}
```

Accepts a string or a list. A binary classifier always returns positive or
negative however undecided it is, so the helper also reports a **confidence
band**: probabilities between 0.40 and 0.60 come back as `uncertain`. That is
the practical equivalent of the `neutral` class in the starter file, and the
natural place to route a review to a human.

`interactive_demo()` reads typed reviews from the keyboard until you enter
`quit`. It is defined but deliberately not called, so "Run All" never blocks.

## Result on the supplied file

**7 of the 9** binary-labelled rows correct (the `neutral` row is scored but
excluded). Nine rows cannot rank models — one review moves that figure by 11
percentage points — so this is a smoke test, not a benchmark. The benchmarks are
the table at the top, on held-out sets of 726 and 400 reviews.

The two misses are the interesting part:

- *"Customer support helped resolve my setup question within ten minutes."* —
  a **service** compliment. The training corpus annotates product features
  (camera, battery, screen) and barely mentions support, so the model does not
  know that resolving something in ten minutes is praise. It scored 0.42, inside
  the uncertain band, so it did flag its own doubt.
- *"Not worth the money, plenty of better alternatives available."* — scored
  0.71 positive. Every individual word leans positive (*worth*, *plenty*,
  *better*) and the negation only reaches the first clause. The bigram *not
  worth* is a feature but is outvoted. This is the known ceiling of
  bag-of-words: it sees words in pairs at best, never the scope of a negation.

Two of the three hardest reviews landed in the `uncertain` band rather than
being asserted confidently, which is the band doing its job.

---

## In plain terms

The pipeline reads a review, strips it down to meaningful words, turns those
into numbers, and calls the sentiment correctly about 8 times in 10 on short
product reviews and about 9 times in 10 on long movie reviews. Keeping negation
words matters as much as the choice of classifier. Where it fails, the cause is
missing vocabulary from a different domain rather than a weak model — the fix is
more reviews from the channel it will actually serve, not a bigger algorithm.

## Limitations

- Bag-of-words cannot represent the scope of a negation beyond two adjacent
  words.
- The product corpus is annotated for product features, so delivery, pricing and
  support language is under-represented.
- Binary only. The `neutral` class is approximated by the confidence band rather
  than modelled directly; a three-class model would need labelled neutral data.
