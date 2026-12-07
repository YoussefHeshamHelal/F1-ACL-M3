"""Load the saved Milestone 1 podium model and score one feature row (brief section 4.b).

Nothing is fitted here. The random forest, its feature order, the frozen threshold, the training
medians, the LIME background and the leakage-safe feature table were all written by the export section
of the Milestone 1 notebook (section 10) into models/podium/.

* Probability: rf.predict_proba(row)[:, 1]; the class uses the Milestone 1 threshold (0.3366).
* SHAP: shap.TreeExplainer(rf), explainer(X)[:, :, 1] - contributions in probability points that add up
  exactly to the prediction (Milestone 1 section 7.3). Missing values go in as NaN, as in training.
* LIME: LimeTabularExplainer on the 2015-19 training rows (NaN filled with the training medians),
  discretize_continuous=True, random_state=42, num_features=10, num_samples=5000 (Milestone 1 section
  7.4). A new explainer is made for every row, so the same row always gets the same explanation.
"""

import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from prediction.feature_info import FEATURES as INFO, apply_derived

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "podium")


@dataclass
class Prediction:
    probability: float
    podium: bool
    threshold: float
    record: dict
    missing: list = field(default_factory=list)            # features left empty ("no history")
    outside_training_range: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


class PodiumModel:
    def __init__(self, model_dir=MODEL_DIR):
        import joblib
        self.dir = model_dir
        with open(os.path.join(model_dir, "meta.json"), encoding="utf-8") as handle:
            self.meta = json.load(handle)
        self.model = joblib.load(os.path.join(model_dir, "rf_model.joblib"))
        self.features = self.meta["features"]
        self.threshold = float(self.meta["threshold"])
        self.medians = pd.Series(self.meta["train_median"])[self.features]
        self.lime_background = np.load(os.path.join(model_dir, "lime_background.npy"))
        self.table = pd.read_parquet(os.path.join(model_dir, "feature_table.parquet"))
        self.nullable = set(self.meta["nullable_in_training"])
        self._shap = None
        assert list(self.model.feature_names_in_) == self.features, "feature order differs from training"

    # ------------------------------------------------------------------ records
    def row_for(self, race_id, driver_id):
        """The Milestone 1 pre-race features of one driver in one race, or None if not in the table."""
        r = self.table[(self.table["raceId"] == race_id) & (self.table["driverId"] == driver_id)]
        if len(r) != 1:
            return None
        return {f: (None if pd.isna(v) else float(v)) for f, v in r.iloc[0][self.features].items()}

    def defaults(self):
        """Training medians (used as gray defaults when the race is not in the data)."""
        rec = {}
        for f in self.features:
            v = float(self.medians[f])
            rec[f] = round(v) if INFO[f]["kind"] in ("int", "bool") else round(v, 3)
        return apply_derived(rec)

    def frame(self, record):
        return pd.DataFrame([{f: (np.nan if record.get(f) is None else float(record[f])) for f in self.features}],
                            columns=self.features).astype(float)

    # ------------------------------------------------------------------ validation (brief section 4.a)
    def valid_range(self, f):
        return float(self.meta["data_min"][f]), float(self.meta["data_max"][f])

    def validate(self, record, no_history=()):
        """Error messages; an empty list means the record can be scored.

        A value is refused when it is missing (unless the feature is one of the 18 that may legitimately
        have no history and its "no history" box is ticked), not a number, not a whole number where one is
        expected, or outside the smallest-to-largest value of that feature in the 1950-2024 data.
        """
        errors = []
        record = apply_derived(record)
        for f in self.features:
            info, v = INFO[f], record.get(f)
            if f in no_history:
                if f not in self.nullable:
                    errors.append(f"{info['label']}: this value always exists, so 'no history' is not allowed.")
                continue
            if v is None or (isinstance(v, str) and not v.strip()):
                hint = " Tick 'no history' if there is none." if f in self.nullable else ""
                errors.append(f"{info['label']}: a value is required.{hint}")
                continue
            try:
                x = float(v)
            except (TypeError, ValueError):
                errors.append(f"{info['label']}: '{v}' is not a number.")
                continue
            if not np.isfinite(x):
                errors.append(f"{info['label']}: '{v}' is not a valid number.")
                continue
            if info["kind"] in ("int", "bool") and not float(x).is_integer():
                errors.append(f"{info['label']}: must be a whole number.")
                continue
            lo, hi = self.valid_range(f)
            if not lo <= x <= hi:
                errors.append(f"{info['label']}: {x:g} is outside the valid range {lo:g} to {hi:g} "
                              f"(smallest and largest value in the 1950-2024 data).")
        return errors

    # ------------------------------------------------------------------ prediction (brief section 4.b)
    def predict(self, record, no_history=()):
        record = apply_derived(record)
        errors = self.validate(record, no_history)
        if errors:
            raise ValueError("\n".join(errors))
        rec = {f: (None if f in no_history else float(record[f])) for f in self.features}
        X = self.frame(rec)
        p = float(self.model.predict_proba(X)[0, 1])
        outside = [f for f in self.features if rec[f] is not None and
                   not self.meta["train_min"][f] <= rec[f] <= self.meta["train_max"][f]]
        warnings = []
        if outside:
            warnings.append("Outside the range seen in the training seasons (1950-2019): "
                            + ", ".join(INFO[f]["label"] for f in outside)
                            + ". The forest treats such values like the nearest training value; Milestone 1 (section 7.3) found "
                            "this effect negligible for the season and the team's earlier races.")
        return Prediction(probability=p, podium=p >= self.threshold, threshold=self.threshold, record=rec,
                          missing=[f for f in self.features if rec[f] is None],
                          outside_training_range=outside, warnings=warnings)

    # ------------------------------------------------------------------ explanations
    @property
    def shap_explainer(self):
        if self._shap is None:
            import shap
            self._shap = shap.TreeExplainer(self.model)
        return self._shap

    def shap_values(self, record):
        """SHAP explanation of one row (shap.Explanation for the podium class)."""
        X = self.frame(record)
        return self.shap_explainer(X)[:, :, 1][0]

    def contributions(self, record, top=None):
        """[(feature, value, contribution)] sorted by |contribution|, plus the base value."""
        exp = self.shap_values(record)
        items = sorted(zip(self.features, [record.get(f) for f in self.features], exp.values),
                       key=lambda t: -abs(t[2]))
        return float(exp.base_values), (items[:top] if top else items)

    def lime(self, record):
        """LIME explanation of one row with the Milestone 1 setup: [(rule, weight)], fit score, local pred."""
        import lime.lime_tabular
        lime_cfg = self.meta["lime"]
        explainer = lime.lime_tabular.LimeTabularExplainer(
            self.lime_background, feature_names=self.features, class_names=lime_cfg["class_names"],
            mode="classification", discretize_continuous=lime_cfg["discretize_continuous"],
            random_state=lime_cfg["random_state"])
        row = self.frame(record).iloc[0].fillna(self.medians).values
        predict = lambda A: self.model.predict_proba(pd.DataFrame(A, columns=self.features))
        exp = explainer.explain_instance(row, predict, num_features=lime_cfg["num_features"],
                                         num_samples=lime_cfg["num_samples"])
        return {"weights": [(rule, float(w)) for rule, w in exp.as_list(label=1)],
                "features": [(self.features[i], float(w)) for i, w in exp.as_map()[1]],
                "score": float(exp.score), "local_prediction": float(np.ravel(exp.local_pred)[0]),
                "explanation": exp}

    # ------------------------------------------------------------------ plots
    def shap_figure(self, record, title=None, max_display=12):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        exp = self.shap_values(record)
        exp.feature_names = [INFO[f]["label"] for f in self.features]
        plt.figure()
        shap.plots.waterfall(exp, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.set_size_inches(10, 6.5)
        if title:
            plt.title(title)
        plt.tight_layout()
        return fig

    def lime_figure(self, lime_result, title=None):
        fig = lime_result["explanation"].as_pyplot_figure(label=1)
        fig.set_size_inches(10, 5)
        if title:
            fig.axes[0].set_title(title)
        fig.tight_layout()
        return fig
