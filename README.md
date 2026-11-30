# What do people tweet about brands and games? Entity-level sentiment classification

> I built models that read a tweet and say how it talks about one specific brand or game: Positive, Negative,
> Neutral or Irrelevant. The best one, TF-IDF + logistic regression, is right on about 58% of tweets it has never
> seen, almost twice as often as always guessing the most common label.

**Notebook:** [`tweet_sentiment.ipynb`](./tweet_sentiment.ipynb) (runs on a normal CPU) · **Data:** [how to get it](./data/README.md)

Individual project, made for the CAIR SDU selection competition on Kaggle (admission to SDU CAIRLAB).

## 1. Question
Companies want to know what people say about *them*, not only whether a tweet is happy or sad.
"The new Xbox is great, PlayStation is a mess" is positive for one brand and negative for the other.
So my question was: **given a tweet and a brand or game, can a model tell the sentiment towards that entity?**
And which classic model does it best: linear models or decision-tree models?

## 2. Data
- **Source:** the training file of the CAIR SDU selection competition. It is a part of the public
  [Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
  dataset on Kaggle (CC0 license), so anyone can rerun the notebook with the public file.
- **One row is:** one tweet + the entity it is about (32 brands and games, e.g. Borderlands, Nvidia, Google) + the label.
- **Size:** 68,682 rows and 4 columns (tweet id, entity, label, text); 68,047 rows after removing 635 empty tweets.
- **Labels:** Negative 31%, Positive 28%, Neutral 24%, Irrelevant 17%.
- **Catch:** each tweet id appears up to 6 times: the original tweet and automatic rewrites of it, with the same label.

## 3. Method
- **Text cleaning:** remove links and user names, lowercase, drop common stop words but **keep negations**
  ("not", "never"), because they flip the meaning, and cut words to their stem ("playing" → "play").
- **Features:** TF-IDF of words and word pairs, the entity (one-hot), and a flag "is the entity name written in the tweet".
- **Honest validation:** I split by **tweet id** (80% / 20%), so all versions of one tweet are on the same side.
  I tuned the regularization strength C with 5-fold cross-validation inside the training part, also grouped by id.
- **Models:** logistic regression and linear SVM (linear models, strong for text), Random Forest and
  Gradient Boosting (decision trees, which can find combinations like "this word *and* this brand").
- **Metrics:** accuracy, and macro-F1, so that the smallest label (Irrelevant) counts as much as the others.

## 4. Main result

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **Logistic regression** | **57.5%** | **0.560** |
| Linear SVM | 55.9% | 0.538 |
| Random Forest | 55.4% | 0.516 |
| Gradient Boosting | 54.9% | 0.512 |
| Always guess the most common label | 31.8% | |

Logistic regression is the best model. The tree models are not better than the linear ones here, probably because
with tens of thousands of word features a linear model uses all words at once, while each tree looks at only a few.
The hardest label is **Irrelevant** (F1 0.44): a tweet can be clearly positive or negative but not about this entity.
Negative tweets are the easiest (F1 0.67).

![Model comparison](./figures/model_comparison.png)

## 5. What I learned
The most important thing was how to check the model. Because every tweet has rewrites, a normal random split puts
almost the same tweet into training and validation, and the score looks much better than it really is
(see `figures/leakage.png`). Now I always look at how the data was made *before* I choose how to validate.
I also learned that a simple linear model can beat more complex tree models on text.

## How to run
1. Download `twitter_training.csv` (see [data/README.md](./data/README.md)) into the `data/` folder.
2. `pip install -r requirements.txt`
3. Open `tweet_sentiment.ipynb` and run all cells. No GPU needed; Gradient Boosting is the slowest part.
