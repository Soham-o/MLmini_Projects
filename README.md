# ML Mini Projects

Two small, complete scikit-learn projects. Both datasets are included.

| Project | Notebook | Model | Test result |
| :--- | :--- | :--- | :--- |
| House price prediction | `hpd.ipynb` | Linear regression | RMSE $70,059, R² 0.625 |
| Spam email detection | `smd.ipynb` | Multinomial naive Bayes | 98.1% accuracy |

## House price prediction

Predicts median house values in California from 20,640 districts. One `ColumnTransformer` pipeline handles both kinds of column: numbers get median imputation and scaling, and `ocean_proximity` is one-hot encoded.

An R² of 0.625 is a baseline. A linear model can't capture how location and income interact, so tree-based models are the natural next step.

## Spam email detection

Classifies 33,716 emails. Subject and body are combined, cleaned, stripped of stopwords and stemmed, then vectorised with TF-IDF.

| | Predicted ham | Predicted spam |
| :--- | :---: | :---: |
| **Actual ham** | 3,182 | 127 |
| **Actual spam** | 0 | 3,435 |

It caught every spam email in the test set, but flagged 127 real ones (3.8%). In a real inbox that is the costlier mistake, so raising the decision threshold is the first thing to improve.

## Run it

```bash
git clone https://github.com/Soham-o/MLmini_Projects.git
cd MLmini_Projects
pip install -r requirements.txt
jupyter notebook
```

The spam notebook downloads NLTK's stopword list on first run.
