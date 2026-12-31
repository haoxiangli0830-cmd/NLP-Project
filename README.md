# NLP methods for sentiment analysis in Reddit comments about stock markets

Group 17 project for TI3160TU Natural Language Processing (TU Delft), by Max den Hartog and Haoxiang Li Zhang.

We use named entity recognition and sentiment classification to find which companies are discussed most on r/stocks and how users feel about them.

## Research questions and key findings

**RQ1: Which companies and financial assets are most frequently discussed on r/stocks?**
Tesla, followed by Apple, Google, Amazon and Microsoft. Tesla is mentioned more than twice as often as any other company.

**RQ2: What is the sentiment towards these five?**
Tesla is the only one with more negative than positive comments. Microsoft has the most positive sentiment.

## Repository structure

```
NLP-Project/
├── README.md
├── notebook/
│   ├── RQ1_final.ipynb    # cleaning, spaCy and GLiNER, evaluation, ranking
│   └── RQ2_final.ipynb    # labelling sample, sentiment models, sentiment per company
└── Report/
    └── NLP_project.pdf    # full report
```

The full method, results and discussion are in the [report](Report/NLP_project.pdf).

## Data

| Data | Size | In this repository |
|---|---|---|
| r/stocks from Pushshift, June to December 2022 | 689,865 comments and 20,419 posts | No |
| RQ1 gold set: hand-labelled company mentions | 151 documents after cleaning | No |
| RQ2 labelled set: hand-labelled sentiment | 500 comments, 100 per company | No |
| [WSBS](https://github.com/moonscape95/WSBS): public r/wallstreetbets sentiment data | 2,893 comments after cleaning | No, downloaded by the RQ2 notebook |

Cleaning removes URLs, extra spaces, `[deleted]` and `[removed]` texts and texts shorter than 15 characters, and replaces stock tickers with company names (`TSLA` becomes `Tesla`). This leaves 600,576 comments and posts.

## Method

**RQ1.** We compare spaCy (`en_core_web_sm`) with GLiNER (`urchade/gliner_small-v2.1`) on the gold set. The better model, GLiNER, then ranks companies on the first 50,000 cleaned documents. Each company counts at most once per document.

**RQ2.** A classifier receives a comment and a company name and predicts negative, neutral or positive. We compare DistilBERT with Twitter-RoBERTa (`cardiffnlp/twitter-roberta-base-2022-154m`), each frozen (with logistic regression on top) and fine-tuned. The 500 labelled comments are split into 400 for training and 100 for testing. The best model labels the comments from the RQ1 sample that mention exactly one of the five companies.

## Results

### Top five companies (GLiNER)

| Rank | Company | Documents |
|---|---|---|
| 1 | Tesla | 1,952 |
| 2 | Apple | 904 |
| 3 | Google | 834 |
| 4 | Amazon | 619 |
| 5 | Microsoft | 581 |

GLiNER scores an F1 of 0.62 on the gold set, against 0.53 for spaCy.

### Sentiment models

Macro F1 on the test set, trained on WSBS and our own comments:

| Method | DistilBERT | Twitter-RoBERTa |
|---|---|---|
| Frozen | 0.55 | 0.62 |
| Fine-tuned | 0.51 | **0.62** |

Always predicting neutral scores 0.20.

### Sentiment per company

Predicted by the fine-tuned Twitter-RoBERTa on 3,396 comments:

| Company | Negative | Neutral | Positive | Positive − negative | Comments |
|---|---|---|---|---|---|
| Microsoft | 23.9% | 31.9% | 44.2% | +20.4 | 226 |
| Apple | 24.7% | 39.4% | 35.9% | +11.2 | 538 |
| Google | 19.4% | 50.1% | 30.5% | +11.1 | 423 |
| Amazon | 32.2% | 29.6% | 38.1% | +5.9 | 388 |
| Tesla | 45.7% | 24.5% | 29.8% | −15.9 | 1,821 |

## How to run

The notebooks use Python 3.13. A GPU is recommended for RQ2.

```bash
pip install pandas numpy scikit-learn openpyxl tqdm matplotlib spacy gliner torch transformers datasets accelerate
python -m spacy download en_core_web_sm
```

Run RQ1 first, because RQ2 uses its GLiNER output.

### 1. RQ1

Place these files in the folder the notebook runs from:

- `stocks_comments.ndjson`
- `stocks_submissions.ndjson`
- `labeled_data_gold.xlsx` (columns `text` and `label`)

Add `import json` to the first cell before running.

The notebook writes `labeled_gliner.xlsx`, `ranking_gliner.xlsx`, `labeled_spacy.xlsx` and `ranking_spacy.xlsx`.

### 2. RQ2

Rename `labeled_gliner.xlsx` to `labled_gliner.xlsx`, the spelling RQ2 expects. Then change the Kaggle (`/kaggle/input/...`) and Colab (`/content/...`) paths to your own. The notebook needs:

- `labled_gliner.xlsx`
- `top5_500_labelled.xlsx` (columns `text`, `company`, `sentiment`)
- the two `.ndjson` files, only for the sampling cells

The sampling cell lists S&P 500 and Meta instead of Amazon and Microsoft, so it does not recreate the labelled set. Use the labelled file directly.

## Limitations

- Entity recognition ran on the first 50,000 documents, not a random sample or the full dataset.
- The test set has only 100 comments, so small differences between models can be chance.
- Each model was trained with one random seed and without hyperparameter tuning.
- RQ2 only covers comments that mention exactly one of the five companies.
- The fixed list of names and tickers misses some spellings and nicknames.
