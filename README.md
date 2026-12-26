# DataAnalytics_L2_Task2_WineQualityPrediction.
Wine quality classification (low / medium / high) using Random Forest, SGD and SVC on the UCI Wine Quality dataset, with class imbalance handling and feature importance analysis. Oasis Infobyte Data Analytics Internship, Level 2 Task 2.
# Wine Quality Prediction

**Internship:** Oasis Infobyte (OIBSIP) | **Track:** Data Analytics | **Level 2, Task 2**
**Author:** Sneha R

## Objective
Train and compare multiple classification models that predict wine quality from
physicochemical properties such as acidity, density and alcohol content.

## Dataset
- **Name:** Wine Quality (red wine), UCI Machine Learning Repository
- **Link:** https://archive.ics.uci.edu/dataset/186/wine+quality
- **Citation:** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009).
  Wine Quality [Dataset]. UCI Machine Learning Repository.
  https://doi.org/10.24432/C56S3T
- **License:** CC BY 4.0
- **Content:** 1,599 red wines with 11 chemical features and a quality score (3 to 8).
  The notebook downloads the data from UCI automatically.

## Tech Stack
Python, pandas, numpy, scikit-learn (Random Forest, SGD, SVC), matplotlib, seaborn,
Jupyter Notebook (Google Colab)

## Approach
1. **Inspection:** no missing values; 240 duplicate rows removed (identical rows could
   appear in both train and test), leaving 1,359 wines.
2. **EDA:** distribution plots for all 11 features and a correlation heatmap.
3. **Class imbalance:** scores 5 and 6 make up 82% of wines, while scores 3 and 8 have
   only 10 and 17 wines.
4. **Feature engineering:** quality binned into 3 groups: low (3-5, 47.1%),
   medium (6, 39.4%), high (7-8, 13.5%). This keeps the order of the scores and gives
   every class enough examples.
5. **Split:** stratified 80/20 (1,087 train / 272 test).
6. **Models:** Random Forest, SGD Classifier and SVC (RBF), all with
   `class_weight="balanced"`; SGD and SVC use standardised features.
7. **Evaluation:** accuracy, classification report, confusion matrix, 5-fold
   cross-validated macro F1.

## Results

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | CV Macro F1 |
|---|---|---|---|---|---|---|
| **Random Forest** | **0.629** | **0.672** | 0.570 | **0.596** | **0.627** | **0.582** |
| SGD Classifier | 0.518 | 0.489 | 0.546 | 0.472 | 0.500 | 0.498 |
| SVC (RBF) | 0.592 | 0.565 | **0.610** | 0.580 | 0.590 | 0.578 |

Recall on the hardest class (high quality): Random Forest 0.378 (precision 0.778),
SGD 0.703 (precision 0.306), SVC 0.703 (precision 0.491).

## Key Findings
- Alcohol has the strongest positive correlation with quality (+0.48), followed by
  sulphates (+0.25) and citric acid (+0.23). Volatile acidity is the strongest negative
  (-0.40), then density (-0.18) and total sulfur dioxide (-0.18).
- Random Forest feature importance: alcohol (0.177), sulphates (0.128),
  volatile acidity (0.102), density (0.088), total sulfur dioxide (0.087).
- Random Forest performed best overall; SVC was close and found more high-quality
  wines but with lower precision; SGD was weakest.
- All models find the high-quality group hardest because it is the smallest class.

## Conclusion
Random Forest is the most suitable model for deployment: it scores best overall,
is stable across folds, needs no scaling and provides feature importances. SVC is a
reasonable alternative if catching premium wines matters more than precision.
Predictions for high-quality wines should be treated as a screening tool.

## Limitations
- Small dataset (1,359 wines, 272 test samples), so scores vary between splits and the
  difference between Random Forest and SVC is small.
- Quality is a subjective taster score, and the minority "high" group is hard to predict.
- No hyperparameter tuning was performed.

## Files
- `DataAnalytics_L2_Task2_WineQualityPrediction.ipynb`: full notebook

## How to Run
1. Open the notebook in Google Colab or Jupyter
2. Run all cells in order (the data downloads automatically; internet required)
