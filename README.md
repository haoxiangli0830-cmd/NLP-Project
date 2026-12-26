# NLP-Project

### Clean data
Basic cleaning taking out the url, removing comments like "[deleted]" and "[removed]", removing comments from bots and any other possible suggestions ... 



### RQ1: Which companies and financial assets are the most frequently discussed by Reddit users in investment-related communities?


Analysing discussion frequency can provide insights into investors' interests and reveal which companies and assets dominate investment-related conversations.

we can use 2 different models the Spacy as the baseline and GliNER as an better model, in order to select the ranking we can use a hand labelled dataset of 1500 to measure the performance of each model measuring, recall, precision and f1 score. Then based on the scores we choose the best model.

Suppose the best model is GliNER then we use GliNER to perform NER on the whole cleaned dataset this way we can get a relatively good approximation of the real ranking, this way we can get the select a top 5 to perform analysis on research question 2

In order to measure the performace we will have a labelled dataset of 1500 comments with a comment column and a label column, 
- e.g. "where are the kids buying this dip all together with META, PLTR, AMZN and INTC?" ----	META|PLTR|AMZN|INTC

The output of the spacy 

```python
import spacy

# spacy offers many models that do a variety of NLP tasks. For the purposes of this lab we are gonna use the "en_core_web_sm" model which is one of their smaller models
nlp = spacy.load('en_core_web_sm')

example = "Google, headquartered in Mountain View"

doc = nlp(example)

for ent in doc.ents:
    print(ent.text, ent.label_)
```
```python
Google ORG
Mountain View GPE
```
We shall filter out all the rest and only get the ORG and then contruct the table so they are in the same form as the labelled dataset. e.g.
| Comment  | label | 
|-------|-----|
| That’s only if the market is strongly efficient, which I think is not true\n\nLook dude people literally bought ZOOM stock thinking it was ZM and bid it up during the pandemic. ZOOM became more valuable literally only because people mistook it for ZM. That’s not a very efficient market.  | ZOOM,ZM  | 
| ... | ...  | 
| ...  |...  | 

The same goes for the GliNER



### RQ2: What is the overall sentiment towards the most frequently discussed companies and financial assets?

This question aims to investigate whether discussions surrounding the most frequently mentioned entities are predominantly positive, negative or neutral.

To answer it, we create a new labelled dataset in which every company or asset mentioned in a comment receives its own sentiment label. A purely random sample is not efficient for this purpose, because most comments do not mention any of the entities we are interested in. In our random sample of 1,500 comments, 1,095 (73%) mention no company or asset at all, and only 160 (11%) mention at least one of the five entities: Tesla (56 comments), the S&P 500 (39), Apple (38), Meta (32) and Google (19).

This causes two problems. First, there are few examples to train on, so the model may memorise the training comments instead of learning general patterns. Second, the evaluation per entity is unreliable: with 20% of the data held out for testing, only about four comments about Google remain, so a single mistake changes its accuracy by 25 percentage points. Solving this with random sampling alone would require roughly 7,900 labelled comments to obtain 100 comments about Google, which is not feasible for a project of this size.

We therefore combine random sampling with targeted sampling. We keep the 1,500 random comments and add randomly selected comments that mention one of the five entities, until each entity has about 100 comments. The comments are selected by entity and never by sentiment, so the selection does not directly favour positive or negative comments. The additional comments are used only for RQ2 and not for the ranking in RQ1, since they would inflate the counts of the selected entities.