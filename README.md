# Optimizing an ML Pipeline in Azure

## Overview

This project is part of the Udacity Machine Learning Engineer with Microsoft Azure Nanodegree. It compares a scikit-learn logistic regression model tuned with Azure ML HyperDrive (SDK v1) against a model selected and optimized by Azure Automated ML (SDK v2).

## Summary

The Bank Marketing dataset contains 32,950 observations, 20 input features and a binary target (`y`) indicating whether a customer subscribed to a term deposit. The aim is to predict subscription outcomes from customer, marketing campaign and economic information.

The best reported result was obtained by AutoML's VotingEnsemble, with five-fold cross-validation accuracy of **91.545%**, compared with **90.561%** for the HyperDrive-tuned logistic regression on a fixed evaluation split. The overall majority-class baseline is 88.795%, so accuracy should be interpreted alongside class-sensitive metrics.

## Scikit-learn Pipeline

The `train.py` script loads the supplied CSV using `TabularDatasetFactory.from_delimited_files`, removes missing rows, encodes categorical variables, maps month and weekday values, and separates the target from the predictors. It splits the cleaned data into 80% training and 20% evaluation data using `random_state=42` and `stratify=y`. The evaluation subset is used for model selection and should therefore be considered a validation set rather than an untouched final test set.

The logistic regression classifier accepts `--C` and `--max_iter` through `argparse`, fits the model, logs accuracy to Azure ML and saves the trained estimator with joblib. The notebook orchestrates the remote runs using a `ScriptRunConfig` and `HyperDriveConfig` on a dedicated CPU cluster created using `ComputeTarget` and `AmlCompute`.

```mermaid
flowchart TD
    A[Original Bank Marketing dataset] --> B[SDK v1: train.py]
    B --> C[Manual cleaning and encoding]
    C --> D[80/20 stratified split]
    D --> E[HyperDrive random sampling and Bandit policy]
    E --> F[Logistic regression]
    F --> G[Best model: 90.561% accuracy]
    A --> H[Recover original CSV via Azure compute]
    H --> I[Register MLTable]
    I --> J[SDK v2 AutoML: 5-fold cross-validation]
    J --> K[Automatic feature engineering and model search]
    K --> L[VotingEnsemble: 91.545% accuracy]
    G --> M[Compare reported results and limitations]
    L --> M
```

### Hyperparameter sampling

The random sampler explores the following search space:

| Parameter | Candidate values | Best observed value |
|---|---|---:|
| `C` | 0.01, 0.1, 1, 10, 100 | 10 |
| `max_iter` | 100, 250, 500 | 250 |

Random sampling was chosen to explore a subset of the 15 possible combinations without paying for an exhaustive grid search. HyperDrive was configured for up to six trials, one concurrent run and a 45-minute duration limit. `C` controls inverse regularization strength; `max_iter` caps the number of solver iterations. The best observed combination is not necessarily the global optimum.

### Early stopping policy

`BanditPolicy(slack_factor=0.1, evaluation_interval=1, delay_evaluation=1)` was configured to terminate trials that perform sufficiently poorly relative to the best trial, potentially saving time and compute. In this experiment, logistic regression logs accuracy only after fitting, so the practical benefit of early termination is limited. An iterative training workflow that logs intermediate validation metrics would make this policy more useful.

### HyperDrive result

- Best child run: `HD_181fa9aa-2b2a-40d9-b75b-ef602d5abbb4_3`
- Best accuracy: 0.9056145675265553
- Best hyperparameters: `C=10`, `max_iter=250`
- Exported estimator: `best_hyperdrive_model.joblib`

The best child run was retrieved using `get_best_run_by_primary_metric()`. The notebook includes `RunDetails(hyperdrive_run).show()`, but the legacy widget did not render in local JupyterLab; Azure ML Studio was used to monitor the experiment instead.

## AutoML

The original SDK v1 AutoML configuration specified classification, accuracy, a 30-minute experiment timeout, the supplied tabular dataset, target column `y`, and five-fold cross-validation. The job was accepted but failed during its image build (`ImageBuildFailure`); the referenced build log was unavailable. The exact underlying dependency failure could not be established.

To complete the experiment using the same data, the original CSV was exported by an Azure compute job and registered in the workspace as the MLTable asset `udacity-bankmarketing:1`. The AutoML experiment was then submitted using SDK v2 in a separate notebook, with accuracy as the primary metric, five-fold cross-validation, a 30-minute overall timeout, a 10-minute trial timeout, up to six trials, one concurrent trial and early termination enabled. Training completed in approximately 18 minutes 44 seconds.

The best model was a `PreFittedSoftVotingClassifier` comprising a LightGBM classifier and two XGBoost classifiers. It combines their class probabilities with weights of 0.2, 0.6 and 0.2, respectively. The generated code identifies seven numeric input columns and thirteen columns treated as categorical, with mean imputation for numeric values, string casting and binary count-vector encoding for one group, and categorical imputation and label encoding for another group.

### Winning ensemble configuration

The following values were recovered from Azure AutoML's generated `script.py`, rather than the empty MLflow parameter dictionary. Learning rates and regularization values are rounded where appropriate.

| Parameter | LightGBM | XGBoost 1 | XGBoost 2 |
|---|---:|---:|---:|
| Voting weight | 0.2 | 0.6 | 0.2 |
| Preprocessor | MaxAbsScaler | L2 Normalizer | MaxAbsScaler |
| `n_estimators` | 100 | 10 | 100 |
| `learning_rate` | 0.1 | 0.01 | 0.3 |
| `max_depth` | -1 (no limit) | 7 | 6 |
| `reg_alpha` | 0 | 2.1875 | 0 |
| `reg_lambda` | 0 | 1.04167 | 1 |
| `colsample_bytree` | 1.0 | 0.7 | 1.0 |

The best child run was `tender_beard_24kvnxs556_4`. Its model artifacts were retrieved through MLflow after the named-output download method in the local SDK returned an internal TypeError. The downloaded artifacts include the serialized model, MLflow model configuration, dependency specifications and generated Python code.

### AutoML performance

| Metric | VotingEnsemble |
|---|---:|
| Accuracy | 0.91544765 |
| AUC macro | 0.94904002 |
| Balanced accuracy | 0.75243258 |
| F1 macro | 0.77132143 |
| F1 weighted | 0.91218092 |
| Precision macro | 0.79494056 |
| Recall macro | 0.75243258 |
| Average precision macro | 0.82708154 |
| Log loss | 0.40033712 |
| Matthews correlation coefficient | 0.54569490 |

## Pipeline comparison

| Model | Reported accuracy |
|---|---:|
| AutoML VotingEnsemble | 91.545% |
| AutoML StackEnsemble | 91.514% |
| AutoML LightGBM + MaxAbsScaler | 91.511% |
| HyperDrive logistic regression | 90.561% |
| Overall majority-class baseline | 88.795% |

AutoML achieved a reported accuracy approximately 0.98 percentage points higher than the HyperDrive model. The tree-based learners can capture nonlinear relationships and interactions that a standard logistic regression model does not directly represent, while ensembling and automatic preprocessing may further improve performance. These are plausible explanations, not experimentally isolated causal effects. The standalone LightGBM result was only about 0.034 percentage points below the ensemble, making it a potentially attractive simpler alternative.

The comparison is not strictly like-for-like: HyperDrive used a fixed stratified evaluation split, whereas AutoML used five-fold cross-validation and a different preprocessing pipeline. Both models should be assessed on an identical independent test set before concluding that one generalizes better. Furthermore, the dataset contains approximately 88.8% non-subscribers and 11.2% subscribers; the ensemble's balanced accuracy of 75.24% is substantially lower than its overall accuracy, highlighting the importance of minority-class performance.

## Future work

1. Reserve an untouched, stratified test set before either hyperparameter search, and use the same cross-validation folds within the remaining training data for both approaches. This would enable a fairer evaluation and reduce model-selection bias.
2. Evaluate positive-class precision, recall, F1, precision-recall AUC and confusion matrices. Test class weighting and decision-threshold optimization on validation data to improve identification of subscribers while managing false positives.
3. For a pre-contact marketing prediction use case, remove call duration (`duration`), which would not be known before a call. This reduces the risk of using information unavailable at prediction time. Compare performance with and without this feature.
4. Improve the logistic regression pipeline by fitting preprocessing only within training folds, using appropriate scaling and preserving categorical distinctions. Explore more values of `C` and check solver convergence. This may improve performance, reproducibility and numerical stability.
5. Compare the ensemble with standalone LightGBM on the common test set, considering inference cost, interpretability, probability calibration and operational complexity in addition to accuracy.

## Implementation and compatibility notes

The project retains the SDK v1 training script, HyperDrive configuration, compute creation and original AutoML configuration for the rubric. SDK v2 was used to complete AutoML after the SDK v1 image build failure. Acceptance of this substitution under the original Udacity rubric has not been confirmed. The legacy `RunDetails` visualization also remains a known limitation.

## Experimental evidence

### HyperDrive

The overview confirms successful completion, random sampling and the search space. The policy screenshot confirms the Bandit settings. The trials view shows six completed runs, including the best configuration (`C=10`, `max_iter=250`). The default configuration (`C=1`, `max_iter=100`) achieved 90.516% accuracy, so the improvement from tuning was approximately 0.045 percentage points. All six displayed trials completed; no early termination was observed.

![HyperDrive overview and parameter sampling](screenshots/hyperdrive_overview.png)

![HyperDrive Bandit early termination policy](screenshots/hyperdrive_policy.png)

![HyperDrive completed trials and accuracy](screenshots/hyperdrive_trials.png)

The parent run's Metrics view did not render a numerical chart for `best_child_by_primary_metric`; the Trials view is provided instead, alongside the `RunDetails` call in the notebook.

### AutoML

![Completed SDK v2 AutoML experiment](screenshots/automl_overview.png)

![AutoML model leaderboard](screenshots/automl_models.png)

![Winning AutoML model performance metrics](screenshots/automl_metrics.png)

![Winning AutoML model confusion matrix](screenshots/automl_confusion_matrix.png)

The displayed confusion matrix contains 28,162 true negatives, 1,096 false positives, 1,690 false negatives and 2,002 true positives (positive class: subscription). From these counts, positive-class recall is 54.23% and precision is 64.62%. Thus, despite the high overall accuracy, the classifier misses approximately 45.77% of actual subscribers. This supports evaluating class-sensitive metrics and decision thresholds in future work.

## Proof of cluster clean up

The dedicated cluster `udacity-project-cpu` was provisioned with zero minimum nodes and one maximum node to limit idle compute consumption. The screenshot below shows the cluster selected for deletion in Azure ML Studio, with zero nodes and zero active jobs. The existing `sigar14-cpu-computecluster` was not selected. This is the screenshot-based evidence option specified in the rubric.

![Dedicated project compute cluster selected for deletion](screenshots/cluster_cleanup.png)

**Final deletion status: pending verification.** The confirmation dialog documents selection for deletion, not successful completion of the deletion operation.
