# What do people tweet about brands and games? Entity-level sentiment classification

> I built models that read a tweet and say how it talks about one specific brand or game: Positive, Negative,
> Neutral or Irrelevant. The best one, TF-IDF + logistic regression, is right on 57.5% of tweets it has never
> seen, almost twice as often as always guessing the most common label (31.8%).

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-TF--IDF-6f42c1)

**Notebook:** [`tweet_sentiment.ipynb`](./tweet_sentiment.ipynb) (saved with all outputs; runs on a normal CPU) · **Data:** [how to get it](./data/README.md)

## 1. Question

Companies want to know what people say about *them*, not only whether a tweet is happy or sad.
"The new Xbox is great, PlayStation is a mess" is positive for one brand and negative for the other.
So my question was: **given a tweet and a brand or game, can a model tell the sentiment towards that entity?**
And which classic model does it best: linear models or decision-tree models?

## 2. Data

- **Source:** the public [Twitter Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis) dataset on Kaggle, licensed **CC0: Public Domain**. The competition used data from this dataset. The competition's own files are not in this repository; anyone can rerun the notebook with the public file.
- **One row is:** one tweet + the entity it is about (32 brands and games, e.g. Borderlands, Nvidia, Google) + the label.
- **Size (the copy I worked with):** 68,682 rows and 4 columns (tweet id, entity, label, text); 68,047 rows after removing 635 empty tweets; 11,447 unique tweet ids.
- **Labels:** Negative 30.5%, Positive 27.9%, Neutral 24.1%, Irrelevant 17.4%.
- **Catch:** each tweet id appears up to 6 times: the original tweet and automatic rewrites of it, always with the same entity and label (11,145 of the 11,447 ids have 6 rows).

![Share of each label](./figures/label_shares.png)
*Share of each sentiment label. No label is rare, so accuracy is meaningful; macro-F1 makes the smallest label (Irrelevant) count equally.*

## 3. Method

- **Text cleaning:** remove links and user names, lowercase, drop common stop words but **keep negations**
  ("not", "never"), because they flip the meaning, and cut words to their stem ("playing" → "play").
- **Features:** TF-IDF (term frequency–inverse document frequency: a word scores high if it is common in this tweet but rare in other tweets) of words and word pairs, the entity (one-hot), and a flag "is the entity name written in the tweet".
- **Honest validation:** I split by **tweet id** (80% / 20%), so all versions of one tweet are on the same side
  (see [The leakage I found](#the-leakage-i-found-and-why-the-honest-number-is-lower)).
- **Tuning:** I compared the regularization strength C = 0.3, 1 and 3 with 5-fold cross-validation inside the training part, also grouped by id.
  C = 0.3 scored slightly higher (macro-F1 0.549 vs 0.545 for C = 1), but the gap is about the size of the spread between folds (SD 0.004–0.006), so I kept the default C = 1.
- **Models:** logistic regression and linear SVM (support vector machine) (linear models, strong for text), Random Forest and
  Gradient Boosting (decision trees, which can find combinations like "this word *and* this brand").
- **Metrics:** accuracy, and macro-F1 (the F1 score, which balances precision and recall, averaged over the 4 labels), so that the smallest label (Irrelevant) counts as much as the others.

## 4. Main result

The best model, logistic regression, labels **57.5%** of tweets it has never seen correctly, almost twice as often as always guessing the most common label (31.8%). The tree models (Random Forest, Gradient Boosting) were not better than the linear ones. The hardest label is Irrelevant.

| Model | Accuracy | Macro-F1 |
|---|---|---|
| **Logistic regression** | **57.5%** | **0.559** |
| Linear SVM | 55.9% | 0.538 |
| Random Forest | 54.9% | 0.516 |
| Gradient Boosting | 54.9% | 0.512 |
| Always guess the most common label | 31.8% | |

Validation set: 13,621 tweets (20% of tweet ids), which no model saw during training.

**Competition result:** public leaderboard accuracy **0.57993** with a linear model, in the CAIR SDU Selection competition on Kaggle (individual entry).

![Model comparison](./figures/key_plot.png)
*Accuracy and macro-F1 of the four models on 13,621 tweets they never saw. The dashed line is the always-guess-the-most-common-label baseline.*

### Results per label

Logistic regression is the best model. The tree models are not better than the linear ones here, probably because
with tens of thousands of word features a linear model uses all words at once, while each tree looks at only a few.

| Label (logistic regression) | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.676 | 0.657 | **0.666** (easiest) |
| Positive | 0.587 | 0.578 | 0.582 |
| Neutral | 0.553 | 0.549 | 0.551 |
| Irrelevant | 0.419 | 0.454 | **0.436** (hardest) |

The hardest label is **Irrelevant**: a tweet can be clearly positive or negative but not about this entity.

![Confusion matrix](./figures/confusion_matrix.png)
*Where logistic regression makes mistakes. Each row is 100% of the tweets with that true label.*

## 5. What I learned

The most important thing was how to check the model. Because every tweet has rewrites, a normal random split puts
almost the same tweet into training and validation, and the score looks much better than it really is
(86.5% instead of 57.5%). Now I always look at how the data was made *before* I choose how to validate.
I also learned that a simple linear model can beat more complex tree models on text.

## The leakage I found, and why the honest number is lower

**What leaked.** Most tweets in this data appear six times: the original and five automatic rewrites with small word changes, all with the same label. With an ordinary random split by row, one version of a tweet lands in training and its near-copy lands in validation. The model can then score well by recognising tweets it has already seen, not by understanding sentiment.

**How I found it.** Before choosing a validation method, I counted rows per tweet id: almost every id (11,145 of 11,447) had exactly 6 rows, and no id ever had more than one label. Reading the rows of one id showed they were rewrites of the same tweet.

**The effect.** I trained the same model twice:

| How the data was split | Validation accuracy |
|---|---|
| Random split by row (rewrites leak into validation) | 86.5% |
| **Split by tweet id (honest check)** | **57.5%** |

![Leakage](./figures/leakage.png)
*Same model, two ways to check it. The 29-point gap is the leakage.*

**Why the honest number is lower.** 86.5% measures how well the model remembers tweets it has seen in a slightly different form. 57.5% measures how well it does on tweets it has never seen, which is what matters in real use. All results in this README use the honest split.

## Limitations

- **One validation split.** The model comparison uses a single 80/20 split by tweet id. With about 13,600 validation tweets the ranking is clear, but the small gaps (for example Random Forest vs Gradient Boosting) could change with another split.
- **Results come from the competition's copy of the data.** Running the notebook on the public file may give slightly different numbers.
- **Small run-to-run differences.** The numbers here come from a full re-run with the versions in `requirements.txt`. My original run reported Random Forest 55.4% and logistic regression macro-F1 0.560; the small differences are most likely due to library versions.
- **Classic models only.** I didn't try transformer models (e.g. BERT), which might do better on tweets.
- **Irrelevant is ambiguous even for people.** Its low F1 partly reflects how hard the label itself is to define.

## How to run

Tested by running the whole notebook from start to finish (about 18 minutes on a laptop CPU, Python 3.14, versions pinned in `requirements.txt`).

1. Download `twitter_training.csv` (see [data/README.md](./data/README.md)) into the `data/` folder.
2. `pip install -r requirements.txt jupyterlab`
3. Open `tweet_sentiment.ipynb` and run all cells. No GPU needed; Gradient Boosting is the slowest part.

Figures are saved to `figures/`.

## Author

Individual project by Feruza Shamshimetova for the **CAIR SDU Selection competition** on Kaggle (ended October 2026). All code and analysis are my own.

## AI use

Claude was used to help plan the approach and to write and debug code. I ran the experiments, made the modelling decisions and checked the results.

## License

The code is released under the [MIT License](LICENSE). The data is not part of this repository; the public dataset is CC0 on Kaggle.
