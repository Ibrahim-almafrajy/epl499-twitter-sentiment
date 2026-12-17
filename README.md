# Twitter Sentiment Classification

Binary sentiment classification (positive vs. negative) for tweets, built for EPL499 (Group 11).

## Overview

`EPL499_FinalNotebook.ipynb` implements the full pipeline:

- Tweet tokenization (`TweetTokenizer`) and bias scrubbing for entity-skewed terms
- Structural tweet features (mentions, hashtags, URLs, emojis, punctuation, negations, profanity, capitalization, length)
- Sentiment & semantic features (TextBlob, VADER, AFINN-111 lexicon, GloVe Twitter 100d embeddings, TF-IDF)
- Feature selection and model training (Logistic Regression, LightGBM, and a soft Voting Ensemble)

## Results

| Model | Accuracy | F1-Score |
| --- | --- | --- |
| Voting Ensemble | 89.08% | 0.8494 |
| Logistic Regression | 88.91% | 0.8468 |
| LightGBM | 88.72% | 0.8451 |

## Files

- `EPL499_FinalNotebook.ipynb` – complete preprocessing, feature engineering, training, and evaluation notebook
- `twitter_sentiment_train.csv` / `twitter_sentiment_test.csv` – training and test datasets
- `AFINN-111.txt` – AFINN sentiment lexicon

## Setup & Usage

1. Install dependencies:
   ```bash
   pip install pandas numpy scikit-learn lightgbm optuna nltk spacy urlextract better_profanity gensim textblob vaderSentiment
   python -m spacy download en_core_web_sm
   ```
2. Download `glove.twitter.27B.100d.txt` (from [Stanford GloVe](https://nlp.stanford.edu/projects/glove/)) and place it in the project root.
3. Open and run `EPL499_FinalNotebook.ipynb` in Jupyter.
