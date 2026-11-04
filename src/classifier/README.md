RQ1 classifiers. Run from the repo root, in this order:

1. `make_split.py` → `data/splits/split.json`: 80/20 train/test split by prompt
   (seed 5668), stratified by category. Everyone uses this file.
2. `classify.py` → `results/tables/classifier/`: which model wrote it, and human vs AI,
   from `features.csv`. Produces the midterm report's numbers. The human comparison
   uses the all-dashes column, not the em dash (humans typed " - " or "--"); the em
   dash version is reported as `cv_auc_with_emdash`.
3. `classify_grammar.py` (optional; needs `biber_features.csv` from `extract_biber.py`):
   reruns both analyses with the Biber grammatical features added, using
   `classify.py`'s pipeline and split. Separate so `classify.py` works without them.

Results shift slightly between scikit-learn versions (cross-validation folds);
`requirements.txt` pins the version that reproduces the report.