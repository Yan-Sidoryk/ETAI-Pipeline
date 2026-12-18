"""
Entry point: `python main.py [config file]` (default `config.yaml`).

load config -> load and clean data -> drop duplicate rows (training only) -> features/target
-> lock the test set -> cross-validate the pipeline (preprocessing, anomaly score and feature
selection if enabled, model) on the development set (several metrics, and the no-model floor on the same folds)
-> [if tuning is enabled: nested CV of the tuning procedure, then tuning on all development rows]
-> out-of-fold reports -> refit on all development rows -> scoreboard
-> [if explain is enabled: global explanations + chosen development rows explained] -> full report
-> the refit pipeline saved to disk, for `predict.py`
"""
import os
import shutil
import sys
import tempfile
from datetime import datetime

import joblib
import optuna
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data import load_data
from src.preprocessing import clean_dataset, drop_duplicate_rows, split_features_target, split_dev_test
from src.model import build_pipeline
from src.evaluate import cross_validate_pipeline, cv_report, oof_classification_report, fairness_report
from src.tuning import tune_pipeline, nested_cross_validate, tuning_report
from src.explain import explain_global, explain_rows
from src.results import save_run, save_scores
from src.predict import predict_new


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    config = load_config(config_path)
    run = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_type = config["model"]["type"]

    df_raw = load_data(config["data"]["path"])
    df_clean = clean_dataset(df_raw, config["diagnostics"])
    df_clean = drop_duplicate_rows(df_clean, config["diagnostics"].get("id_column"))

    mnar_sources = config["preprocessing"].get("mnar_indicator_sources", [])
    X, y, extras = split_features_target(df_clean, config["data"], mnar_sources,
                                         config["preprocessing"].get("feature_engineering", "none"))

    # From here on, every decision uses the development set only; the test set stays locked.
    X_dev, X_test, y_dev, y_test, extras_dev, extras_test = split_dev_test(
        X, y, extras,
        test_size=config["test_set"]["size"],
        random_state=config["test_set"]["random_state"],
    )

    cv_config = config["cv"]
    shuffle = cv_config.get("shuffle", True)
    cv = StratifiedKFold(n_splits=cv_config["n_splits"], shuffle=shuffle,
                         random_state=cv_config.get("random_state") if shuffle else None)
    selection_metric = cv_config["selection_metric"]
    metrics = cv_config.get("metrics", [])
    n_jobs = cv_config.get("n_jobs", 1)
    selection_config = config.get("feature_selection") or {}
    selection_enabled = selection_config.get("enabled", False)
    imputer = config["preprocessing"].get("imputation", {}).get("numeric_strategy", "median")
    anomaly_config = config.get("anomaly") or {}
    anomaly_method = anomaly_config.get("method", "none")
    print(f"Model: {model_type}   |   selection metric: {selection_metric}   |   "
          f"{cv_config['n_splits']}-fold CV   |   feature selection: "
          f"{'min_votes ' + str(selection_config.get('min_votes', 2)) if selection_enabled else 'off'}   |   "
          f"numeric imputer: {imputer}   |   anomaly score: {anomaly_method}")
    print(f"Data:  {len(X_dev)} development rows   |   {len(X_test)} test rows locked away (not used)")

    cache_dir = tempfile.mkdtemp(prefix="pipeline_cache_")       # deleted at the end of the run
    pipeline = build_pipeline(config["preprocessing"], config["model"], selection_config, memory=cache_dir,
                              anomaly_config=anomaly_config)
    floor_pipeline = build_pipeline(config["preprocessing"], {"type": "dummy"})
    floor_scores, _ = cross_validate_pipeline(floor_pipeline, X_dev, y_dev, cv, selection_metric, n_jobs=n_jobs)
    fold_scores, oof_proba = cross_validate_pipeline(pipeline, X_dev, y_dev, cv, selection_metric, metrics,
                                                     n_jobs=n_jobs)
    floor, untuned = floor_scores["validation"].mean(), fold_scores["validation"].mean()

    print(f"\nDefault hyperparameters ({config_path})")
    print(f"  {selection_metric}: {untuned:.3f} ± {fold_scores['validation'].std(ddof=1):.3f}   "
          f"train-validation gap: {fold_scores['gap'].mean():+.3f}   no-model floor: {floor:.3f}")
    report = (f"Hyperparameters from {config_path}: {config['model'].get('params')}\n\n"
              + cv_report(fold_scores, selection_metric)
              + f"\n\nNo-model floor (dummy, same folds): {selection_metric} = {floor:.3f}")
    final_scores = fold_scores

    tuning_config = config.get("tuning", {})
    tuning_enabled = tuning_config.get("enabled", False)
    if tuning_enabled:
        search_spaces = tuning_config.get("search_spaces") or {}
        if model_type not in search_spaces:
            raise ValueError(f"tuning is enabled but {config_path} has no tuning.search_spaces for "
                             f"'{model_type}'. Add one, or set tuning.enabled: false.")
        search_space = dict(search_spaces[model_type])
        if selection_enabled:
            search_space.update(selection_config.get("search_space") or {})
        n_trials = tuning_config["n_trials"]
        tuning_seed = tuning_config["random_state"]
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        inner_cv = StratifiedKFold(n_splits=tuning_config["n_splits"], shuffle=True, random_state=tuning_seed)

        # Honest estimate on the same outer folds; its out-of-fold probabilities feed the reports.
        print(f"\nTuning ({n_trials} trials, nested CV) ... this takes a while", flush=True)
        final_scores, oof_proba = nested_cross_validate(
            pipeline, X_dev, y_dev, cv, inner_cv, selection_metric, search_space, n_trials, tuning_seed, metrics,
            n_jobs=n_jobs
        )
        print(f"  {selection_metric}: {final_scores['validation'].mean():.3f} ± "
              f"{final_scores['validation'].std(ddof=1):.3f}   (honest estimate of the tuned model)")
        report += "\n\n" + cv_report(final_scores, selection_metric,
                                     "Nested cross-validation (the tuning procedure, estimated honestly)")

        # The hyperparameters that are kept: the same procedure, once, on all development rows.
        pipeline, study = tune_pipeline(
            pipeline, X_dev, y_dev, inner_cv, selection_metric, search_space, n_trials, tuning_seed, n_jobs=n_jobs
        )
        print("  Chosen hyperparameters:")
        for name, value in study.best_params.items():
            shown = f"{value:.4g}" if isinstance(value, float) else value
            print(f"    {name.replace('model__', ''):<20s} {shown}")
        report += "\n\n" + tuning_report(study, final_scores, selection_metric)

    print(f"\nAll metrics ({'tuned model' if tuning_enabled else 'default hyperparameters'}, validation mean ± std)")
    for name in [c[len("val_"):] for c in final_scores.columns if c.startswith("val_")]:
        print(f"  {name:<18s} {final_scores[f'val_{name}'].mean():.3f} ± {final_scores[f'val_{name}'].std(ddof=1):.3f}")
    report += "\n\n" + oof_classification_report(y_dev, oof_proba)
    report += "\n" + fairness_report(y_dev, oof_proba, extras_dev, sensitive_attr=config["data"]["sensitive_attr"])

    pipeline.fit(X_dev, y_dev)
    refit = f"Final model: {model_type} refit on all {len(X_dev)} development rows."
    if tuning_enabled:
        refit += f" Tuned hyperparameters: {study.best_params}"
    if selection_enabled:
        all_features = pipeline.named_steps["prep"].get_feature_names_out()
        if "anomaly" in pipeline.named_steps:
            all_features = pipeline.named_steps["anomaly"].get_feature_names_out(all_features)
        kept = pipeline.named_steps["select"].get_feature_names_out(all_features)
        refit += f"\nFeatures kept: {len(kept)} of {len(all_features)}: {', '.join(kept)}"
    report += "\n" + refit + "\n"

    # Unlabeled rows to predict (e.g. adult_new.csv): same cleaning, refit pipeline, every row kept.
    if config["data"].get("predict_path"):
        predictions_path = predict_new(pipeline, config)
        print(f"Predictions for {config['data']['predict_path']}: {predictions_path}")
        report += f"\nPredictions saved: {predictions_path}\n"

    # Scoreboard: one row per run, so runs on the same data and folds can be compared fold by fold.
    row = {"run": run, "data": config["data"]["path"], "model": model_type, "tuned": tuning_enabled,
           "encoder": config["preprocessing"]["encoder"], "scaler": config["preprocessing"]["scaler"],
           "imputer": imputer, "anomaly": anomaly_method,
           "feature_selection": (f"min_votes {pipeline.named_steps['select'].min_votes}" if selection_enabled else "off"),
           "params": str(config["model"].get("params")),
           "tuned_params": str(study.best_params) if tuning_enabled else "",
           "metric": selection_metric, "mean": final_scores["validation"].mean(),
           "std": final_scores["validation"].std(ddof=1), "untuned": untuned, "floor": floor,
           **{f"fold_{i}": score for i, score in enumerate(final_scores["validation"], start=1)}}
    output = config.get("output", {})
    runs = save_scores(output.get("scoreboard", "results/runs.csv"), row)
    same = runs[(runs["data"] == row["data"]) & (runs["metric"] == selection_metric)]
    board = (same.sort_values("mean", ascending=False)
             [["run", "model", "tuned", "imputer", "anomaly", "feature_selection", "mean", "std", "untuned", "floor"]]
             .rename(columns={"mean": selection_metric})
             .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nScoreboard (runs on the same data and metric, best first)\n{board}")
    report += f"\nScoreboard:\n{board}\n"

    explain_config = config.get("explain") or {}
    if explain_config.get("enabled", False):
        print("\nExplaining the final model ... (permutation importance refits it on each fold)", flush=True)
        explain_dir = os.path.join(output.get("results_dir", "results"), f"explain_{run}")
        explanations = explain_global(pipeline, X_dev, y_dev, cv, config, explain_dir)
        ids = df_clean.loc[X_dev.index, config["diagnostics"]["id_column"]]
        rows = X_dev[ids.isin(explain_config.get("ids") or []).to_numpy()]
        rows.index = ids[rows.index]
        explanations += explain_rows(pipeline, X_dev, rows, config, explain_dir)
        print(explanations)
        report += explanations

    shutil.rmtree(cache_dir, ignore_errors=True)
    path = save_run(output.get("results_dir", "results"), run, config, report)

    # The final fitted pipeline: what predict.py loads to predict new data without retraining.
    model_path = output.get("model_path", "models/model.joblib")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    pipeline.set_params(memory=None)                # the cache folder was deleted; the saved model doesn't need it
    joblib.dump(pipeline, model_path)
    print(f"\n{refit}\nFull report (per-fold tables, tuning, confusion matrix, fairness): {path}"
          f"\nModel saved for predict.py: {model_path}")


if __name__ == "__main__":
    main()
