# Model Card (Champion: Logistic Regression)
Holdout (t=0.50): Acc 0.6124 | Recall 0.5053 | Precision 0.6052 | ROC-AUC 0.6455
Features: 58 total (OHE + scaled numerics). class_weight=balanced, solver=lbfgs. Split random_state=42.
Threshold policy: start t*=0.50; precision floor 0.55; governance per Phase 6.2.
