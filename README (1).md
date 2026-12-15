# Intelligent Customer Feedback Analysis and Business Insights System

Practical implementation for the group project in **Programming for Artificial Intelligence (55-710266), Sheffield Hallam University, 2026-27**.

## Project overview

The system analyses English-language hotel reviews and turns them into structured customer-feedback insights. A single Jupyter notebook implements and evaluates:

| Area | What the notebook does |
|---|---|
| Natural Language Processing | Text cleaning, contraction expansion, tokenisation, negation-preserving stopword removal, POS-aware lemmatisation, TF-IDF features |
| Sentiment analysis | Classifies review segments as positive, negative or neutral |
| Classification | Multi-label aspect-category classification and aspect-conditioned sentiment classification |
| Clustering | Groups similar feedback with TF-IDF, latent semantic analysis and K-Means |
| Explainable AI | Uses LIME and model coefficients to show which words drive sentiment predictions |
| Aspect-Based Sentiment Analysis (advanced feature) | Extracts aspect and opinion terms, assigns categories, links opinions to aspects, detects implicit aspects and predicts the sentiment of each aspect |
| Application | Interactive review analyser inside the notebook (ipywidgets) |

Everything is trained only on the training split. All hyperparameters, thresholds and pipeline rules are chosen on the validation (dev) split. The test split is used once, for final reporting.

## Repository contents

| File | Purpose |
|---|---|
| `Customer_Feedback_Analysis.ipynb` | The complete implementation, Sections 1 to 10, with outputs |
| `README.md` | This file |
| `requirements.txt` | Python dependencies (minimum versions) |
| `.gitignore` | Keeps the dataset, generated exports and credentials out of the repository |

Trained models are produced by Section 10 of the notebook. They are not stored in the repository by default (see *Saved models* below).

## Dataset

**HAMOS: A Fine-Grained Hotel Aspect-Based Multimodal Opinion and Sentiment Dataset**

- Source: https://data.mendeley.com/datasets/x46f4y4fpr
- **Not redistributed here.** Download the ZIP from Mendeley Data and check its licence terms there before sharing any part of it.

How the notebook uses it:
- **Annotations:** the files read are `annotations/quads.jsonl`, `metadata/reviews.jsonl`, `metadata/segments.jsonl`, `splits/single_image/{train,dev,test}.jsonl` and `taxonomy/hotel_absa_taxonomy.xlsx`.
- **Splits:** the supplied hotel-disjoint `single_image` splits are kept unchanged. The `multi_image` view holds the same segments and is only checked, not used.
- **Language:** only English segments are used, identified from the `language` field in `segments.jsonl`. This gives 7,182 train, 1,542 dev and 1,540 test segments.
- **Implicit annotations:** aspects and opinions without an explicit term (null `aspect_term` or `opinion_term`) are kept and modelled.
- **Images:** text only. Image metadata is ignored and no images are downloaded.

## Running in Google Colab

1. Download the HAMOS ZIP from Mendeley Data.
2. Open `Customer_Feedback_Analysis.ipynb` in Google Colab (File > Upload notebook, or open it from GitHub).
3. Select **Runtime > Run all**.
4. When the file picker appears in Section 1, upload the HAMOS ZIP. If a ZIP is already in `/content`, it is reused and no upload is requested.
5. Wait for the run to finish. It takes about 5 minutes on a standard CPU runtime; no GPU is required.
6. At the end of Section 10, Colab downloads `customer_feedback_analysis.zip`, which contains the trained models, the evaluation results and an exactly pinned `requirements.txt`.

The first cells install any missing packages (normally only `lime`) and download the NLTK resources (`stopwords`, `wordnet`, `omw-1.4` and the averaged perceptron POS tagger). No paid API, cloud service or external model is used.

### Running locally (optional)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter
jupyter notebook Customer_Feedback_Analysis.ipynb
```

The upload cell imports `google.colab`, so outside Colab you need to edit two cells in Section 1:
- In the upload cell, set `zip_name` to the local path of the HAMOS ZIP and remove the `google.colab` import.
- In the extraction cell, change `EXTRACT_DIR` to a local folder.

## Dependencies

| Package | Use |
|---|---|
| numpy, pandas, scipy | Data handling and sparse matrices |
| scikit-learn | TF-IDF, logistic regression, Naive Bayes, K-Means, SVD, metrics |
| nltk | Tokenisation, stopwords, POS tagging, WordNet lemmatisation |
| lime | Local explanations of sentiment predictions |
| matplotlib, seaborn | Visualisations |
| ipywidgets | Interactive application in Section 9 |
| openpyxl | Reading the Excel taxonomy |
| joblib | Saving and reloading models |

`requirements.txt` lists minimum versions. The notebook was tested with pandas 2.2.3, scikit-learn 1.6.1, scipy 1.15.3, nltk 3.10.4 and lime 0.2.0.1. Section 10 writes the exact versions of the environment it runs in.

## Using the application

After the notebook has run (at least up to Section 9):

**Interactive analyser.** In Section 9, type or paste a hotel review into the text box. Tick or untick *Explain overall sentiment with LIME*, then click **Analyse review**. The output shows:
- the overall review sentiment with class probabilities;
- for each sentence: its sentiment, the predicted aspect categories and the feedback cluster it belongs to;
- an aspect-level table listing each aspect term (or `[implicit]`), its type, category, linked opinion terms, sentiment and confidence;
- a summary of sentiments per aspect category;
- optionally, a LIME chart showing the words that pushed the overall prediction up or down.

**From code.** In any later cell:

```python
result = analyse_review("The room was spacious, but the staff were unhelpful and breakfast was excellent.")
display_review_analysis(result, explain=False)
result["aspects"]          # aspect-level DataFrame
analyse_aspects("The pool was dirty but the view was stunning.")   # ABSA for one sentence
```

Section 9 also includes two batch views over the held-out test hotels:
- annotated vs predicted sentiment share per aspect category;
- the most frequently criticised aspects, with their most common opinions.

## Saved models

Section 10 saves the following files into `customer_feedback_analysis/models/`. It then reloads every file and confirms that test predictions are identical.

| File | Contents |
|---|---|
| `preprocessing.joblib` | Segment and category-crossed TF-IDF vectorisers, stopword list, label orders |
| `sentiment_model.joblib` | Segment sentiment classifier |
| `aspect_category_model.joblib` | Multi-label category classifier and its threshold |
| `aspect_conditioned_sentiment_model.joblib` | Segment-category sentiment classifier |
| `clustering.joblib` | LSA pipeline, K-Means model and cluster names |
| `absa_pipeline.joblib` | Aspect and opinion taggers, term-category model, opinion-aware aspect sentiment model, opinion lexicon, pairing settings and implicit-aspect model |

The models depend on the preprocessing functions defined in Section 4 and the ABSA functions in Section 8. To use them outside the notebook, run those sections first. To commit the models (about 5 MB in total), extract the `models/` folder from the export ZIP into the repository.

## Notebook structure

| Section | Content |
|---|---|
| 1. Environment Setup and Dataset Loading | Package installation, imports, upload, extraction, structural checks |
| 2. Data Preparation and Filtering | English filtering, quad expansion, segment-level, aspect-level and segment-category tables, validation |
| 3. Exploratory Data Analysis | Dimensions, sentiment and category distributions, class imbalance |
| 4. NLP Preprocessing and Feature Extraction | Cleaning, tokenisation, stopwords, lemmatisation, TF-IDF fitted on train only |
| 5. Sentiment Analysis and Classification | Segment sentiment, aspect category, aspect-conditioned sentiment, with baselines |
| 6. Customer Feedback Clustering | k selection, internal and external evaluation, seed stability, interpretation |
| 7. Explainable AI | Global coefficients, local LIME explanations, deletion-based faithfulness check |
| 8. Advanced Aspect-Based Sentiment Analysis | Term tagging, term categories, opinion pairing, opinion polarity lexicon, aspect sentiment, implicit aspects, end-to-end evaluation |
| 9. Integrated Application Demonstration | `analyse_review()`, interactive widget, insight views |
| 10. Final Testing, Model Saving and Export | Unseen-review tests, integrity checks, saving, reload verification, requirements |

## Aspect-based sentiment analysis pipeline

1. **Extract terms.** Two token taggers (logistic regression on lexical, POS and context features) mark aspect-term spans and opinion-term spans.
2. **Assign categories.** A classifier assigns a category to each extracted aspect term.
3. **Link opinions to aspects.** Each opinion goes to at most one aspect: the lowest-cost one by token distance, with a penalty for crossing clause boundaries. An aspect may receive several opinions. The strategy and distance limit were chosen on dev.
4. **Predict aspect sentiment.** A logistic regression uses:
   - the words around the aspect;
   - the segment's TF-IDF features;
   - the words of the linked opinions;
   - a polarity score from a lexicon learned from training opinion terms. "Not" or a negating prefix (un-, in-, im-, dis-, ir-, il-) reverses the polarity of a word the lexicon already knows. This is how the unseen word "unhelpful" gets the inverse polarity of the frequent training word "helpful".

   The configuration was chosen on dev, balancing overall macro-F1 with macro-F1 on segments whose aspects differ in polarity.
5. **Detect implicit aspects.** A dedicated one-vs-rest classifier, trained on the implicit annotations, predicts implicit aspect categories. Its threshold and gating rule were chosen on dev.

## Results (test split)

These results come from a full execution of the notebook with the Colab upload step simulated: Python 3.13, pandas 2.2.3, scikit-learn 1.6.1. Two runs with different Python hash seeds gave identical results. A Colab run may differ slightly if its library versions differ.

| Task | Metric | Value |
|---|---|---|
| Segment sentiment (3 classes) | accuracy / macro-F1 | 0.943 / 0.840 |
| Aspect category (6 labels, multi-label) | micro-F1 / macro-F1 | 0.865 / 0.821 |
| Aspect-conditioned (segment-category) sentiment | accuracy / macro-F1 | 0.935 / 0.802 |
| Aspect term extraction (exact span) | F1 (lexicon baseline 0.519) | 0.732 |
| Opinion term extraction (exact span) | F1 (lexicon baseline 0.580) | 0.714 |
| Aspect-opinion pairing (predicted spans) | F1 (previous nearest-opinion rule 0.530) | 0.568 |
| Aspect sentiment with gold aspects | accuracy / macro-F1 | 0.902 / 0.752 |
| Aspect sentiment, segments with mixed polarities | accuracy / macro-F1 (overall-sentiment model 0.566 / 0.387) | 0.665 / 0.588 |
| Aspect term + category + sentiment (end to end) | F1 | 0.640 |
| Category + sentiment, segments with mixed polarities | F1 (overall-sentiment baseline 0.539) | 0.609 |
| Implicit aspect category detection | F1 (previous rule 0.077) | 0.281 |
| Clustering, k = 12 | silhouette / NMI vs primary category | 0.074 / 0.229 |
| Clustering stability across 5 seeds | mean ARI | 0.697 |
| LIME deletion test | mean probability drop, LIME words vs random words | 0.266 vs 0.027 |

Demonstration sentence from the project brief:

| Aspect | Category | Linked opinion | Predicted sentiment |
|---|---|---|---|
| room | FACILITY | spacious | positive |
| staff | SERVICE | unhelpful | negative |
| breakfast | AMENITY | excellent | positive |

## Known limitations

- **Neutral class:** neutral sentiment is about 5% of annotations, so neutral recall stays low.
- **Aspect-level vs overall sentiment:** across all aspects, the aspect sentiment model's accuracy (0.902) is slightly below the overall-sentiment model's (0.919), because most segments carry one polarity. The aspect model is clearly better where aspects disagree.
- **Implicit aspects:** detection is still modest. There are only 159 training and 34 test implicit category annotations.
- **Coverage trade-off:** the earlier rule added segment-level categories whenever no explicit term was found. Most of these were wrong as implicit aspects, but they increased category + sentiment recall. With the more precise implicit model, overall category + sentiment F1 is 0.759, against 0.791 before.
- **Opinion lexicon:** it only knows words seen at least twice in training opinions; other unseen words remain a limitation. Negating prefixes are applied only when the whole word is unknown and its stem is known.
- **Clustering:** silhouette values are low, which is typical for short, overlapping review text, and the silhouette rises slowly with k without a clear peak. k = 12 is the smallest k within 95% of the best training silhouette. One general cluster holds about 24% of training segments.

## Academic integrity and AI assistance

This implementation was developed with the help of an AI assistant. The team must:
- review, run and understand the code;
- check the results in their own Colab run;
- declare the AI assistance according to the module's AI Transparency Scale.

This README does not make that declaration on the team's behalf.
