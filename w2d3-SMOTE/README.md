
## Actual Results

### Class Distribution

| Class | Before SMOTE | After SMOTE |
|---|---:|---:|
| Normal (0) | 757 | 757 |
| Fraud (1) | 43 | 757 |

SMOTE generated 714 synthetic minority-class samples.

### Model Performance

| Metric | Without SMOTE | With SMOTE |
|---|---:|---:|
| Accuracy | 0.9500 | 0.6950 |
| Precision | 1.0000 | 0.1094 |
| Recall | 0.0909 | 0.6364 |
| F1-score | 0.1667 | 0.1867 |

### Analysis

After applying SMOTE, recall increased from 9.09% to 63.64%.

The model detected more minority-class samples, but precision decreased because the number of false-positive predictions increased.

The F1-score improved slightly from 0.1667 to 0.1867.

This experiment demonstrates the trade-off between precision and recall when handling imbalanced classification data.

### Self-Review Checklist

- [x] Created an imbalanced classification dataset.
- [x] Checked the original class distribution.
- [x] Used stratified train-test splitting.
- [x] Applied StandardScaler.
- [x] Applied SMOTE only to training data.
- [x] Verified balanced training classes.
- [x] Trained baseline Logistic Regression.
- [x] Trained Logistic Regression after SMOTE.
- [x] Compared classification metrics.
- [ ] Captured output screenshot.
- [ ] Completed CIA code review.
