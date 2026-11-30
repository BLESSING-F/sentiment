# Data

The data file is not stored in this repository because it is not mine.

1. Download **Twitter Entity Sentiment Analysis** from Kaggle:
   https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis (license: CC0, public domain)
2. Put `twitter_training.csv` into this `data/` folder.

The file has no header. Columns: tweet id, entity (brand or game), sentiment label, tweet text.

My results in the README were computed on the CAIR SDU competition file `CAIRLAB.csv`, which looks like the same data
without 1,000 tweet ids (6,000 rows) that the competition kept for its hidden test set. With the full public file, the numbers
are very close but not exactly the same. The notebook uses `CAIRLAB.csv` if it is in this folder, otherwise `twitter_training.csv`.
