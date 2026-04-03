import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_squared_error

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

from sklearn.linear_model import Ridge


# ============================================================
# Utility helpers
# ============================================================

def iv_to_total_variance(iv_percent: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Convert IV in percent to total variance w = sigma^2 * tau."""
    sigma = np.asarray(iv_percent, dtype=float) / 100.0
    tau = np.asarray(tau, dtype=float)
    return np.maximum((sigma ** 2) * tau, 1e-12)


def total_variance_to_iv_percent(w: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Convert total variance back to IV in percent."""
    tau = np.asarray(tau, dtype=float)
    w = np.maximum(np.asarray(w, dtype=float), 1e-12)
    sigma = np.sqrt(w / np.maximum(tau, 1e-12))
    return 100.0 * sigma


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def safe_log(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.maximum(np.asarray(x, dtype=float), eps))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


# ============================================================
# Data preparation
# ============================================================

def load_data(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(data_dir / "train.csv", parse_dates=["date"])
    test = pd.read_csv(data_dir / "test.csv", parse_dates=["date"])
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    return train, test, sample


def basic_assertions(train: pd.DataFrame, test: pd.DataFrame, sample: pd.DataFrame) -> None:
    required_cols = [
        "row_id", "date", "spot", "strike", "moneyness", "option_type",
        "maturity_label", "maturity_days", "tau", "iv_observed"
    ]
    for df_name, df in [("train", train), ("test", test)]:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"{df_name} missing columns: {missing}")

    test_missing = test[test["iv_observed"].isna()].copy()
    if len(sample) != len(test_missing):
        raise ValueError(
            f"sample_submission has {len(sample)} rows but test missing has {len(test_missing)} rows"
        )

    if sample["row_id"].tolist() != test_missing["row_id"].tolist():
        raise ValueError(
            "sample_submission row_id order does not exactly match test rows with missing iv_observed"
        )


@dataclass
class DateSummary:
    atm_iv: float
    term_slope: float
    skew_proxy: float
    iv_std: float
    mean_iv: float
    anchor_count: int


# ============================================================
# Local prior based on same-date anchors
# ============================================================

def _date_level_summary(anchors: pd.DataFrame) -> DateSummary:
    if anchors.empty:
        return DateSummary(np.nan, np.nan, np.nan, np.nan, np.nan, 0)

    tmp = anchors.copy()
    tmp["abs_atm_dist"] = np.abs(tmp["moneyness"] - 1.0)
    atm_rows = tmp.nsmallest(min(8, len(tmp)), "abs_atm_dist")
    atm_iv = float(atm_rows["iv_observed"].median()) if not atm_rows.empty else float(tmp["iv_observed"].median())

    def maturity_atm_iv(mat: str) -> float:
        sub = tmp[tmp["maturity_label"] == mat].copy()
        if sub.empty:
            return np.nan
        sub["abs_atm_dist"] = np.abs(sub["moneyness"] - 1.0)
        return float(sub.nsmallest(min(4, len(sub)), "abs_atm_dist")["iv_observed"].median())

    iv_1m = maturity_atm_iv("1M")
    iv_6m = maturity_atm_iv("6M")
    term_slope = iv_6m - iv_1m if np.isfinite(iv_1m) and np.isfinite(iv_6m) else np.nan

    left = tmp[tmp["moneyness"] < 0.97]["iv_observed"]
    skew_proxy = float(left.median() - atm_iv) if len(left) > 0 else np.nan

    return DateSummary(
        atm_iv=atm_iv,
        term_slope=term_slope,
        skew_proxy=skew_proxy,
        iv_std=float(tmp["iv_observed"].std(ddof=0)) if len(tmp) > 1 else 0.0,
        mean_iv=float(tmp["iv_observed"].mean()),
        anchor_count=int(len(tmp)),
    )


def _idw_total_variance_prior_for_date(
    full_date_df: pd.DataFrame,
    observed_mask: pd.Series,
    exclude_self_for_observed: bool = False,
    k_neighbors: int = 12,
    distance_power: float = 2.0,
) -> pd.DataFrame:
    """
    Build local prior for all rows on a single date using same-date observed anchors.
    Prior is computed in total-variance space via inverse-distance weighting.
    """
    date_df = full_date_df.copy()
    anchors = date_df.loc[observed_mask].copy()

    if anchors.empty:
        # no anchors at all on this date
        date_df["prior_iv"] = np.nan
        date_df["prior_anchor_count"] = 0
        date_df["prior_nearest_iv"] = np.nan
        date_df["prior_nearest_dist"] = np.nan
        date_df["counterpart_known_iv"] = np.nan
        summary = _date_level_summary(anchors)
        for field in ["atm_iv", "term_slope", "skew_proxy", "iv_std", "mean_iv", "anchor_count"]:
            date_df[f"date_{field}"] = getattr(summary, field)
        return date_df

    anchors = anchors.copy()
    anchors["log_m"] = safe_log(anchors["moneyness"].values)
    anchors["tau_sqrt"] = np.sqrt(anchors["tau"].values)
    anchors["w_observed"] = iv_to_total_variance(anchors["iv_observed"].values, anchors["tau"].values)

    date_df["log_m"] = safe_log(date_df["moneyness"].values)
    date_df["tau_sqrt"] = np.sqrt(date_df["tau"].values)

    # Counterpart known IV feature: same date, strike, maturity, opposite option_type.
    counterpart_map = {
        (r["strike"], r["maturity_label"], r["option_type"]): r["iv_observed"]
        for _, r in anchors.iterrows()
    }

    prior_iv = np.full(len(date_df), np.nan)
    nearest_iv = np.full(len(date_df), np.nan)
    nearest_dist = np.full(len(date_df), np.nan)
    prior_anchor_count = np.full(len(date_df), len(anchors), dtype=float)
    counterpart_known_iv = np.full(len(date_df), np.nan)

    anchor_xy = anchors[["log_m", "tau_sqrt"]].values
    anchor_w = anchors["w_observed"].values
    anchor_iv = anchors["iv_observed"].values
    anchor_idx = anchors.index.to_numpy()

    for pos, (idx, row) in enumerate(date_df.iterrows()):
        row_xy = np.array([[row["log_m"], row["tau_sqrt"]]], dtype=float)
        dists = cdist(row_xy, anchor_xy, metric="euclidean").ravel()

        if exclude_self_for_observed and observed_mask.loc[idx]:
            same_spot = np.where(anchor_idx == idx)[0]
            if len(same_spot) > 0:
                dists[same_spot[0]] = np.inf

        finite_mask = np.isfinite(dists)
        if finite_mask.sum() == 0:
            continue

        # exact match from a different row or almost exact local anchor
        min_dist = dists[finite_mask].min()
        nearest_dist[pos] = min_dist
        nearest_iv[pos] = anchor_iv[np.argmin(dists)]

        order = np.argsort(dists)
        order = order[np.isfinite(dists[order])][:k_neighbors]
        sel_dists = dists[order]
        sel_w = anchor_w[order]

        if len(order) == 0:
            continue

        if sel_dists[0] < 1e-10:
            w_pred = sel_w[0]
        else:
            weights = 1.0 / np.maximum(sel_dists, 1e-6) ** distance_power
            weights = weights / weights.sum()
            w_pred = np.sum(weights * sel_w)

        prior_iv[pos] = total_variance_to_iv_percent(np.array([w_pred]), np.array([row["tau"]]))[0]

        opp_type = "put" if row["option_type"] == "call" else "call"
        counterpart_known_iv[pos] = counterpart_map.get((row["strike"], row["maturity_label"], opp_type), np.nan)

    date_df["prior_iv"] = prior_iv
    date_df["prior_anchor_count"] = prior_anchor_count
    date_df["prior_nearest_iv"] = nearest_iv
    date_df["prior_nearest_dist"] = nearest_dist
    date_df["counterpart_known_iv"] = counterpart_known_iv

    summary = _date_level_summary(anchors)
    for field in ["atm_iv", "term_slope", "skew_proxy", "iv_std", "mean_iv", "anchor_count"]:
        date_df[f"date_{field}"] = getattr(summary, field)

    return date_df


def add_local_prior_features(
    df: pd.DataFrame,
    observed_col: str = "iv_observed",
    exclude_self_for_observed: bool = False,
) -> pd.DataFrame:
    pieces = []
    for _, date_df in df.groupby("date", sort=True):
        observed_mask = date_df[observed_col].notna()
        pieces.append(
            _idw_total_variance_prior_for_date(
                date_df,
                observed_mask=observed_mask,
                exclude_self_for_observed=exclude_self_for_observed,
            )
        )
    out = pd.concat(pieces, axis=0).sort_index()
    return out


# ============================================================
# Historical and regime features
# ============================================================

def build_date_feature_table(df_all: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for date, date_df in df_all.groupby("date", sort=True):
        anchors = date_df[date_df["iv_observed"].notna()].copy()
        summary = _date_level_summary(anchors)
        rows.append({
            "date": date,
            "date_obs_atm_iv": summary.atm_iv,
            "date_obs_term_slope": summary.term_slope,
            "date_obs_skew_proxy": summary.skew_proxy,
            "date_obs_iv_std": summary.iv_std,
            "date_obs_mean_iv": summary.mean_iv,
            "date_obs_anchor_count": summary.anchor_count,
            "spot": float(date_df["spot"].iloc[0]),
        })

    date_tbl = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    date_tbl["spot_return_1d"] = date_tbl["spot"].pct_change()
    date_tbl["spot_vol_5d"] = date_tbl["spot_return_1d"].rolling(5, min_periods=2).std()
    date_tbl["atm_iv_lag1"] = date_tbl["date_obs_atm_iv"].shift(1)
    date_tbl["atm_iv_ma3"] = date_tbl["date_obs_atm_iv"].rolling(3, min_periods=1).mean().shift(1)
    date_tbl["term_slope_lag1"] = date_tbl["date_obs_term_slope"].shift(1)
    date_tbl["iv_std_lag1"] = date_tbl["date_obs_iv_std"].shift(1)

    # Simple continuous turbulence score from observed-only date summaries.
    for col in ["date_obs_atm_iv", "date_obs_term_slope", "date_obs_skew_proxy", "date_obs_iv_std"]:
        mu = date_tbl[col].mean(skipna=True)
        sd = date_tbl[col].std(skipna=True)
        sd = sd if np.isfinite(sd) and sd > 0 else 1.0
        date_tbl[f"z_{col}"] = (date_tbl[col] - mu) / sd

    date_tbl["regime_score"] = (
        0.55 * date_tbl["z_date_obs_atm_iv"].fillna(0.0)
        + 0.20 * date_tbl["z_date_obs_iv_std"].fillna(0.0)
        + 0.15 * (-date_tbl["z_date_obs_term_slope"].fillna(0.0))
        + 0.10 * date_tbl["z_date_obs_skew_proxy"].fillna(0.0)
    )

    # Hard 3-bucket regime label, but only as a coarse feature.
    valid = date_tbl["regime_score"].dropna()
    if len(valid) >= 3:
        q1, q2 = valid.quantile([1 / 3, 2 / 3]).values
    else:
        q1, q2 = -0.5, 0.5

    regime_label = np.where(
        date_tbl["regime_score"] <= q1,
        0,
        np.where(date_tbl["regime_score"] <= q2, 1, 2),
    )
    date_tbl["regime_label"] = regime_label.astype(int)

    return date_tbl


def merge_date_features(df: pd.DataFrame, date_tbl: pd.DataFrame) -> pd.DataFrame:
    out = df.merge(date_tbl.drop(columns=["spot"]), on="date", how="left")
    return out


# ============================================================
# Feature engineering for ML model
# ============================================================

def build_model_matrix(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["log_moneyness"] = safe_log(out["moneyness"].values)
    out["log_moneyness_sq"] = out["log_moneyness"] ** 2
    out["abs_log_moneyness"] = np.abs(out["log_moneyness"])
    out["sqrt_tau"] = np.sqrt(out["tau"].values)
    out["log_tau"] = safe_log(out["tau"].values)
    out["one_over_tau"] = 1.0 / np.maximum(out["tau"].values, 1e-6)
    out["is_call"] = (out["option_type"] == "call").astype(int)
    out["moneyness_centered"] = out["moneyness"] - 1.0
    out["m_tau_interaction"] = out["log_moneyness"] * out["log_tau"]
    out["call_m_interaction"] = out["is_call"] * out["log_moneyness"]
    out["dow"] = out["date"].dt.dayofweek.astype(int)
    out["month"] = out["date"].dt.month.astype(int)
    out["dow_sin"] = np.sin(2 * np.pi * out["dow"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["dow"] / 7.0)

    # Categorical encodings for maturity_label.
    maturity_map = {"1M": 0, "2M": 1, "3M": 2, "6M": 3}
    out["maturity_code"] = out["maturity_label"].map(maturity_map).astype(int)

    # NaN-safe fallbacks.
    if "prior_nearest_dist" in out.columns:
        out["prior_nearest_dist"] = out["prior_nearest_dist"].fillna(out["prior_nearest_dist"].median())
    if "counterpart_known_iv" in out.columns:
        out["counterpart_known_iv_missing"] = out["counterpart_known_iv"].isna().astype(int)
        out["counterpart_known_iv"] = out["counterpart_known_iv"].fillna(out["prior_iv"])

    # Fill date-level NaNs with expanding information-free medians.
    for col in [
        "date_atm_iv", "date_term_slope", "date_skew_proxy", "date_iv_std", "date_mean_iv",
        "date_anchor_count", "date_obs_atm_iv", "date_obs_term_slope", "date_obs_skew_proxy",
        "date_obs_iv_std", "date_obs_mean_iv", "date_obs_anchor_count", "atm_iv_lag1",
        "atm_iv_ma3", "term_slope_lag1", "iv_std_lag1", "spot_return_1d", "spot_vol_5d",
        "regime_score",
    ]:
        if col in out.columns:
            out[col] = out[col].fillna(out[col].median())

    return out


MODEL_FEATURES = [
    "spot", "strike", "moneyness", "tau", "maturity_days", "maturity_code", "is_call",
    "log_moneyness", "log_moneyness_sq", "abs_log_moneyness", "sqrt_tau", "log_tau",
    "one_over_tau", "moneyness_centered", "m_tau_interaction", "call_m_interaction",
    "prior_iv", "prior_anchor_count", "prior_nearest_iv", "prior_nearest_dist",
    "counterpart_known_iv", "counterpart_known_iv_missing",
    "date_atm_iv", "date_term_slope", "date_skew_proxy", "date_iv_std", "date_mean_iv",
    "date_anchor_count", "date_obs_atm_iv", "date_obs_term_slope", "date_obs_skew_proxy",
    "date_obs_iv_std", "date_obs_mean_iv", "date_obs_anchor_count",
    "atm_iv_lag1", "atm_iv_ma3", "term_slope_lag1", "iv_std_lag1", "spot_return_1d",
    "spot_vol_5d", "regime_score", "regime_label", "dow_sin", "dow_cos", "month",
]


# ============================================================
# Model training / prediction
# ============================================================

def fit_residual_model(X: pd.DataFrame, y: np.ndarray):
    """
    Train a robust residual model.
    A ridge model is used here for maximum portability and reproducibility.
    The local prior does most of the heavy lifting; Ridge learns stable residual corrections.
    """
    model = Ridge(alpha=0.01, random_state=SEED)
    model.fit(X, y)
    return model, "ridge"


def predict_with_model(model, X: pd.DataFrame) -> np.ndarray:
    return np.asarray(model.predict(X), dtype=float)


# ============================================================
# Post-processing
# ============================================================

def enforce_calendar_monotonicity(
    full_test_pred: pd.DataFrame,
    pred_col: str = "iv_predicted",
) -> pd.DataFrame:
    """
    Enforce non-decreasing total variance across maturity for each (date, strike, option_type)
    on predicted rows only, while respecting known anchors where possible.
    """
    out = full_test_pred.copy()
    maturity_order = {"1M": 0, "2M": 1, "3M": 2, "6M": 3}
    out["maturity_order"] = out["maturity_label"].map(maturity_order)

    corrected_values = {}

    for _, grp in out.groupby(["date", "strike", "option_type"], sort=False):
        grp = grp.sort_values("maturity_order")
        if len(grp) <= 1:
            continue

        w_vals = []
        weights = []
        idxs = []
        taus = []
        for idx, row in grp.iterrows():
            if pd.notna(row["iv_observed"]):
                iv_val = float(row["iv_observed"])
                wt = 5.0  # keep anchors influential
            else:
                iv_val = float(row[pred_col])
                wt = 1.0
            w_vals.append(iv_to_total_variance(np.array([iv_val]), np.array([row["tau"]]))[0])
            weights.append(wt)
            idxs.append(idx)
            taus.append(float(row["tau"]))

        x = np.arange(len(w_vals), dtype=float)
        iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
        w_iso = iso.fit_transform(x, np.array(w_vals), sample_weight=np.array(weights))

        for i, idx in enumerate(idxs):
            if pd.isna(out.at[idx, "iv_observed"]):
                corrected_values[idx] = total_variance_to_iv_percent(np.array([w_iso[i]]), np.array([taus[i]]))[0]

    if corrected_values:
        out.loc[list(corrected_values.keys()), pred_col] = [corrected_values[i] for i in corrected_values.keys()]

    out.drop(columns=["maturity_order"], inplace=True)
    return out


def soft_reconcile_jointly_unknown_call_put_pairs(
    full_test_pred: pd.DataFrame,
    pred_col: str = "iv_predicted",
    alpha: float = 0.8,
) -> pd.DataFrame:
    """
    Softly reconcile call/put predictions only when both sides are unknown and both are predicted.
    alpha close to 1 means small adjustment toward the midpoint.
    """
    out = full_test_pred.copy()
    key_cols = ["date", "strike", "maturity_label"]

    pairs = []
    for _, grp in out.groupby(key_cols, sort=False):
        if len(grp) != 2:
            continue
        if set(grp["option_type"]) != {"call", "put"}:
            continue
        if grp["iv_observed"].notna().any():
            continue
        pairs.append(grp)

    for grp in pairs:
        call_idx = grp.index[grp["option_type"] == "call"][0]
        put_idx = grp.index[grp["option_type"] == "put"][0]
        c = float(out.at[call_idx, pred_col])
        p = float(out.at[put_idx, pred_col])
        mid = 0.5 * (c + p)
        out.at[call_idx, pred_col] = alpha * c + (1 - alpha) * mid
        out.at[put_idx, pred_col] = alpha * p + (1 - alpha) * mid

    return out


# ============================================================
# Build final training / prediction pipeline
# ============================================================

def prepare_training_frame(train: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # Same-date local priors from observed anchors, excluding the row itself for observed rows.
    train_feat = add_local_prior_features(train, observed_col="iv_observed", exclude_self_for_observed=True)

    # Historical date features from observed-only data.
    date_tbl = build_date_feature_table(train_feat)
    train_feat = merge_date_features(train_feat, date_tbl)
    train_feat = build_model_matrix(train_feat)

    labeled = train_feat[train_feat["iv_observed"].notna()].copy()

    # Fallback prior if any unlabeled or unanchored date produced NaNs.
    global_iv_median = float(labeled["iv_observed"].median())
    labeled["prior_iv"] = labeled["prior_iv"].fillna(global_iv_median)
    labeled["prior_nearest_iv"] = labeled["prior_nearest_iv"].fillna(global_iv_median)

    return train_feat, labeled


def prepare_test_frame(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    # Local priors for test come from same-date observed anchors in test.
    test_feat = add_local_prior_features(test, observed_col="iv_observed", exclude_self_for_observed=False)

    # Historical date features are built on combined chronology, using only observed rows.
    combined = pd.concat([train.copy(), test.copy()], axis=0, ignore_index=True)
    combined = add_local_prior_features(combined, observed_col="iv_observed", exclude_self_for_observed=False)
    date_tbl = build_date_feature_table(combined)
    test_feat = merge_date_features(test_feat, date_tbl)
    test_feat = build_model_matrix(test_feat)

    # Global fallback from train if a date has no local prior.
    global_iv_median = float(train["iv_observed"].dropna().median())
    test_feat["prior_iv"] = test_feat["prior_iv"].fillna(global_iv_median)
    test_feat["prior_nearest_iv"] = test_feat["prior_nearest_iv"].fillna(global_iv_median)

    return test_feat


def train_final_model(train: pd.DataFrame):
    _, labeled = prepare_training_frame(train)
    X = labeled[MODEL_FEATURES].copy()
    y = labeled["iv_observed"].values - labeled["prior_iv"].values
    model, model_name = fit_residual_model(X, y)
    return model, model_name, labeled


def generate_submission(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame,
    output_path: Path,
) -> pd.DataFrame:
    model, model_name, labeled = train_final_model(train)
    print(f"Using residual model: {model_name}")
    print(f"Training labeled rows: {len(labeled):,}")

    test_feat = prepare_test_frame(train, test)
    unknown = test_feat[test_feat["iv_observed"].isna()].copy()

    X_test = unknown[MODEL_FEATURES].copy()
    residual_pred = predict_with_model(model, X_test)
    unknown["iv_predicted"] = unknown["prior_iv"].values + residual_pred

    # Merge predicted rows back into the full test frame for post-processing.
    full_test_pred = test.copy()
    full_test_pred = full_test_pred.merge(
        unknown[["row_id", "iv_predicted"]], on="row_id", how="left"
    )

    full_test_pred = enforce_calendar_monotonicity(full_test_pred, pred_col="iv_predicted")
    full_test_pred = soft_reconcile_jointly_unknown_call_put_pairs(full_test_pred, pred_col="iv_predicted", alpha=0.8)
    full_test_pred["iv_predicted"] = np.maximum(full_test_pred["iv_predicted"], 5.0)

    submission = full_test_pred.loc[full_test_pred["iv_observed"].isna(), ["row_id", "iv_predicted"]].copy()
    submission = sample[["row_id"]].merge(submission, on="row_id", how="left")

    if submission["iv_predicted"].isna().any():
        raise ValueError("Submission contains NaN predictions after merge.")

    if submission["row_id"].tolist() != sample["row_id"].tolist():
        raise ValueError("Final submission row_id ordering mismatch.")

    submission.to_csv(output_path, index=False)
    print(f"Submission written to: {output_path}")
    print(submission["iv_predicted"].describe())
    return submission


# ============================================================
# Offline validation utility
# ============================================================

def create_pseudo_test_mask(
    valid_df: pd.DataFrame,
    real_test: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Create a pseudo missing mask on validation dates that roughly matches real test
    missingness by (maturity_label, option_type).
    """
    real_unknown = real_test[real_test["iv_observed"].isna()].copy()
    grp_rate = (
        real_unknown.groupby(["maturity_label", "option_type"]).size()
        / real_test.groupby(["maturity_label", "option_type"]).size()
    ).to_dict()

    mask = pd.Series(False, index=valid_df.index)
    observed_valid = valid_df[valid_df["iv_observed"].notna()].copy()
    for key, grp in observed_valid.groupby(["maturity_label", "option_type"]):
        rate = float(grp_rate.get(key, real_test["iv_observed"].isna().mean()))
        n_mask = int(round(rate * len(grp)))
        if n_mask <= 0:
            continue
        chosen = rng.choice(grp.index.to_numpy(), size=min(n_mask, len(grp)), replace=False)
        mask.loc[chosen] = True
    return mask


def run_validation(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
    n_holdout_dates: int = 12,
) -> pd.DataFrame:
    ensure_dir(output_dir)
    all_dates = sorted(train["date"].unique())
    if len(all_dates) <= n_holdout_dates + 10:
        raise ValueError("Not enough train dates to run validation safely.")

    holdout_dates = all_dates[-n_holdout_dates:]
    dev = train[~train["date"].isin(holdout_dates)].copy()
    valid_full = train[train["date"].isin(holdout_dates)].copy()

    rng = np.random.default_rng(SEED)
    pseudo_mask = create_pseudo_test_mask(valid_full, test, rng)
    valid_pseudo = valid_full.copy()
    valid_pseudo.loc[pseudo_mask, "iv_observed"] = np.nan

    model, model_name, _ = train_final_model(dev)
    print(f"Validation residual model: {model_name}")

    valid_feat = prepare_test_frame(dev, valid_pseudo)
    unknown = valid_feat[valid_feat["iv_observed"].isna()].copy()
    X_valid = unknown[MODEL_FEATURES].copy()
    residual_pred = predict_with_model(model, X_valid)
    unknown["iv_predicted"] = np.maximum(unknown["prior_iv"].values + residual_pred, 5.0)

    full_valid_pred = valid_pseudo.copy().merge(
        unknown[["row_id", "iv_predicted"]], on="row_id", how="left"
    )
    full_valid_pred = enforce_calendar_monotonicity(full_valid_pred, pred_col="iv_predicted")
    full_valid_pred = soft_reconcile_jointly_unknown_call_put_pairs(full_valid_pred, pred_col="iv_predicted", alpha=0.8)
    full_valid_pred["iv_predicted"] = np.maximum(full_valid_pred["iv_predicted"], 5.0)

    masked_row_ids = valid_pseudo.loc[pseudo_mask, "row_id"].tolist()
    scored = full_valid_pred[full_valid_pred["row_id"].isin(masked_row_ids)][[
        "row_id", "date", "maturity_label", "option_type", "moneyness", "iv_predicted"
    ]].merge(
        valid_full[["row_id", "iv_observed"]], on="row_id", how="left"
    )

    overall = rmse(scored["iv_observed"].values, scored["iv_predicted"].values)

    metrics = [{"slice": "overall", "rmse": overall, "count": len(scored)}]
    for mat, grp in scored.groupby("maturity_label"):
        metrics.append({"slice": f"maturity={mat}", "rmse": rmse(grp["iv_observed"], grp["iv_predicted"]), "count": len(grp)})
    for opt, grp in scored.groupby("option_type"):
        metrics.append({"slice": f"option_type={opt}", "rmse": rmse(grp["iv_observed"], grp["iv_predicted"]), "count": len(grp)})

    scored["m_bucket"] = pd.cut(scored["moneyness"], bins=[0.0, 0.9, 0.97, 1.03, 1.1, 10.0], include_lowest=True)
    for bucket, grp in scored.groupby("m_bucket", observed=False):
        if len(grp) > 0:
            metrics.append({"slice": f"moneyness={bucket}", "rmse": rmse(grp["iv_observed"], grp["iv_predicted"]), "count": len(grp)})

    metrics_df = pd.DataFrame(metrics)
    metrics_df.to_csv(output_dir / "validation_metrics.csv", index=False)
    scored.to_csv(output_dir / "validation_scored_rows.csv", index=False)

    print("\nValidation metrics:")
    print(metrics_df.to_string(index=False))
    return metrics_df


# ============================================================
# Main
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NQFO 2026 solution pipeline")
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing train.csv, test.csv, sample_submission.csv")
    parser.add_argument("--output", type=str, default="submission.csv", help="Output submission CSV path")
    parser.add_argument("--validate", action="store_true", help="Run offline pseudo-test validation on train data")
    parser.add_argument("--validation-dir", type=str, default="validation_outputs", help="Directory for validation outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_path = Path(args.output)

    train, test, sample = load_data(data_dir)
    basic_assertions(train, test, sample)

    if args.validate:
        run_validation(train, test, Path(args.validation_dir))

    generate_submission(train, test, sample, output_path)


if __name__ == "__main__":
    main()
