# Data

The data file is not stored in this repository because it is not mine.

1. Download **Twitter Sentiment Analysis** from Kaggle:
   https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis (license: CC0: Public Domain)
2. Put `twitter_training.csv` into this `data/` folder.

The file has no header. Columns: tweet id, entity (brand or game), sentiment label, tweet text.

The results in the main README were computed on the CAIR SDU competition's copy of this data, which is not
published here. With the public file the numbers may differ slightly. The notebook uses `CAIRLAB.csv` if it is in
this folder, otherwise `twitter_training.csv`. All `.csv` files in this folder are ignored by git.
