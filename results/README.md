# Results

Values come from the notebook outputs. Tasks 1 and 2 use the **validation** set; the test set is used only for the final model.

```
results/
  dataset/        class_distribution.png, sample_images.png               (notebook 01)
  baseline/       metrics.csv, confusion_matrix.png, training_curves.png  (notebook 02, validation, seed 42)
  improvements/   comparison.csv, comparison.png, validation_curves.png,
                  per_class_recall.png                                    (notebook 03, mean of seeds 42, 43, 44)
  final/          test_metrics.csv, confusion_matrix.png                  (notebook 04, E6 seed 43, test set)
```

Raw run files from Google Drive (`FER_project/run1`) can be added here: `results.csv` and `histories.json` to `improvements/`.
