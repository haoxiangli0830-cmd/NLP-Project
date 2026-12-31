# NLP methods for sentiment analysis in Reddit comments about stock markets

Group 17 project for TI3160TU Natural Language Processing (TU Delft), by Max den Hartog and Haoxiang Li Zhang.

We study which companies are discussed most on r/stocks and what users feel about them:

- **RQ1:** Which companies and financial assets are most frequently discussed on r/stocks?
- **RQ2:** What is the sentiment towards the top five?

Tesla is mentioned more than twice as often as any other company, and is also the only one of the top five with more negative than positive comments.

## Repository layout

| Path | Content |
|---|---|
| `notebook/RQ1_final.ipynb` | Cleaning, named entity recognition with spaCy and GLiNER, evaluation and ranking |
| `notebook/RQ2_final.ipynb` | Sampling for labelling, DistilBERT and Twitter-RoBERTa classifiers, and sentiment per company |
| `Report/NLP_project.pdf` | The project report |

The data files are not in the repository (see [Data](#data)).

## Data

| Data | Description |
|---|---|
| r/stocks (Pushshift) | 689,865 comments and 20,419 posts, June to December 2022 |
| RQ1 gold set | Hand-labelled company mentions, 151 documents after cleaning |
| RQ2 labelled set | 500 hand-labelled comments, 100 per company (136 negative, 213 neutral, 151 positive) |
| [WSBS](https://github.com/moonscape95/WSBS) | Public r/wallstreetbets sentiment data, 2,893 comments after cleaning |

Cleaning removes URLs, extra spaces, `[deleted]` and `[removed]` texts and texts shorter than 15 characters, and replaces stock tickers with company names (`TSLA` becomes `Tesla`). This leaves 600,576 documents.

## Method and results

### RQ1: most mentioned companies

spaCy (`en_core_web_sm`, `ORG` and `PRODUCT` entities) is compared with GLiNER (`urchade/gliner_small-v2.1`, threshold 0.4). Extracted names are normalised, and each company counts at most once per document.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| spaCy | 0.57 | 0.50 | 0.53 |
| GLiNER | 0.55 | 0.71 | 0.62 |

The ranking uses GLiNER on the first 50,000 cleaned documents:

| Rank | Company | Documents |
|---|---|---|
| 1 | Tesla | 1,952 |
| 2 | Apple | 904 |
| 3 | Google | 834 |
| 4 | Amazon | 619 |
| 5 | Microsoft | 581 |

### RQ2: sentiment per company

A classifier receives the comment and the company name and predicts negative, neutral or positive. The 500 labelled comments are split into 400 for training and 100 for testing (stratified, seed 42).

| Macro F1 on the test set | Trained on | DistilBERT | Twitter-RoBERTa |
|---|---|---|---|
| Frozen + logistic regression | r/stocks | 0.43 | 0.51 |
| Frozen + logistic regression | WSBS | 0.49 | 0.54 |
| Frozen + logistic regression | both | 0.55 | 0.62 |
| Fine-tuned | WSBS | 0.46 | 0.58 |
| Fine-tuned | both | 0.51 | **0.62** |

Always predicting neutral scores 0.20.

The fine-tuned Twitter-RoBERTa (`cardiffnlp/twitter-roberta-base-2022-154m`) then labels 3,396 comments from the RQ1 sample that mention exactly one of the five companies:

| Company | Negative | Neutral | Positive | Positive − negative | Comments |
|---|---|---|---|---|---|
| Microsoft | 23.9% | 31.9% | 44.2% | +20.4 | 226 |
| Apple | 24.7% | 39.4% | 35.9% | +11.2 | 538 |
| Google | 19.4% | 50.1% | 30.5% | +11.1 | 423 |
| Amazon | 32.2% | 29.6% | 38.1% | +5.9 | 388 |
| Tesla | 45.7% | 24.5% | 29.8% | −15.9 | 1,821 |

## Running the notebooks

The notebooks use Python 3.13. A GPU is recommended for RQ2.

```bash
pip install pandas numpy scikit-learn openpyxl tqdm matplotlib spacy gliner torch transformers datasets accelerate
python -m spacy download en_core_web_sm
```

### RQ1

Place these files in the folder the notebook runs from:

- `stocks_comments.ndjson`
- `stocks_submissions.ndjson`
- `labeled_data_gold.xlsx` (columns `text` and `label`)

Add `import json` to the first cell; the committed notebook uses `json` without importing it.

The notebook writes `labeled_gliner.xlsx`, `ranking_gliner.xlsx`, `labeled_spacy.xlsx` and `ranking_spacy.xlsx`.

### RQ2

The file paths point to Kaggle (`/kaggle/input/...`) and Colab (`/content/...`), so change them to your own. The notebook needs:

- the two `.ndjson` files (only for the sampling cells);
- `top5_500_labelled.xlsx` (columns `text`, `company`, `sentiment`);
- `labled_gliner.xlsx`, the GLiNER output of RQ1. RQ2 expects this spelling, so rename `labeled_gliner.xlsx`.

WSBS is downloaded automatically.

The sampling cell still lists S&P 500 and Meta instead of Amazon and Microsoft, so it does not recreate the labelled set. Use the labelled file directly.

## Limitations

- Entity recognition ran on 50,000 documents, not the full dataset, and these are the first 50,000 rather than a random sample.
- The test set has only 100 comments, so small differences between models can be chance.
- Each model was trained with one random seed and without hyperparameter tuning.
- RQ2 only covers comments that mention exactly one of the five companies.
- The fixed list of names and tickers misses some spellings and nicknames.
