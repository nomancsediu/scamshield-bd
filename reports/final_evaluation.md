# Final model evaluation

## Tuning: before vs after (validation set)

Before: `reports/model_comparison.csv` (baseline, 5-fold CV).
After: RandomizedSearchCV er pore best model (3-fold CV tuning).

### Before

| model | f1_macro | scam_recall | roc_auc_macro |
|---|---|---|---|
| Logistic Regression | 0.9291 | 0.9268 | 0.9907 |
| Linear SVM | 0.9315 | 0.9217 | 0.9893 |
| LightGBM | 0.9231 | 0.9217 | 0.9898 |

### After tuning

| model | f1_macro | scam_recall | roc_auc_macro |
|---|---|---|---|
| Logistic Regression | 0.9263 | 0.9192 | 0.9908 |
| Linear SVM | 0.9264 | 0.9343 | 0.9895 |
| LightGBM | 0.9281 | 0.9293 | 0.9898 |

### Best params

- **Logistic Regression**: `{'alpha': 0.5611516415334505, 'class_weight': None}`
- **Linear SVM**: `{'C': 0.17123447990096038, 'class_weight': 'balanced'}`
- **LightGBM**: `{'colsample_bytree': 0.749816047538945, 'learning_rate': 0.14507143064099162, 'max_depth': 7, 'min_child_samples': 17, 'n_estimators': 70, 'num_leaves': 53}`

## Final model choice

**Chosen: Linear SVM**

- Validation macro F1: 0.9264
- Validation scam recall: 0.9343
- Explainability: Linear SVM word coefficient diye explain kora jay: kon word kon class er dike beshi weight pacche dekha jay. Probability er jonno CalibratedClassifierCV wrap kora hoise.

## BTTC test set (ekbar evaluate kora hoise)

- Precision (macro): 0.9365
- Recall (macro): 0.9350
- F1 (macro): 0.9357
- ROC-AUC (macro): 0.9923
- Scam recall: 0.9242

## BanglaBarta external test (ekbar evaluate kora hoise)

- Precision (macro): 0.6635
- Recall (macro): 0.6535
- F1 (macro): 0.6575
- ROC-AUC (macro): 0.8107
- Scam recall: 0.6104

Per-class recall on BanglaBarta:

- Normal: 0.6706 (419 messages)
- Promotional: 0.6793 (184 messages)
- Scam: 0.6104 (444 messages)

## BanglaBarta score komle karon (honest analysis)

- BTTC test theke BanglaBarta te macro F1 0.2782 komeche.
- Sobcheye kharap class: Scam (recall 0.6104).
- BanglaBarta external test e class balance alada: {'Scam': 444, 'Normal': 419, 'Promotional': 184}. BTTC train e class pray balanced chilo.
- BanglaBarta onno source theke asha data (operator SMS), BTTC SMS + Telegram channel theke asha. Word ar template alada hole score komte pare (distribution shift).
- BTTC er sathe mil thaka 46 ta message overlap hishebe bad deya hoyeche, tai ekhane leakage diye score baranor sujog nai.
- Test result dekhe abar tune kora hoy nai. Final model tuning er somoy-i validation dekhe choose kora hoyeche.

Wrong predictions: 467 ta (`reports/wrong_predictions.csv` te ache).
