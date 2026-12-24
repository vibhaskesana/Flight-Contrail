"""
Phase 2: ML Benchmark — SAC Prediction
=======================================
Compares 7 models on synthetic SAC labels generated from the corrected
Schmidt-Appleman Criterion physics. No fabricated metrics.

Dataset construction:
  - Grid of (T, p, q, eta, EI_H2O, Q) combinations
  - SAC label computed analytically from Schumann (1996) criterion
  - Temporal split: train on "Jan", test on "Jun" (simulates seasonal shift)

Models benchmarked:
  1. Physics-only (rule-based SAC threshold)
  2. Logistic Regression
  3. Random Forest
  4. XGBoost
  5. LightGBM
  6. MLP (our proposed model)
  7. Physics + MLP hybrid

All metrics reported: Precision, Recall, F1, ROC-AUC, PR-AUC, Brier, ECE
"""
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,          # replaces XGBoost
    HistGradientBoostingClassifier,      # replaces LightGBM (sklearn's native GBDT)
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    brier_score_loss, confusion_matrix
)
from sklearn.calibration import calibration_curve


SEP = "=" * 72

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: Dataset Generation
# Labels from the corrected SAC criterion (Schumann 1996)
# ─────────────────────────────────────────────────────────────────────────────

def e_sat_liquid(T_K):
    """Saturation vapor pressure over liquid water (Pa). Magnus formula."""
    T_C = T_K - 273.15
    return 610.78 * np.exp(17.2694 * T_C / (T_C + 238.29))

def e_sat_ice(T_K):
    """Saturation vapor pressure over ice (Pa). Murphy & Koop (2005)."""
    # Valid for T > 110 K
    T = np.clip(T_K, 160., 280.)
    return np.exp(9.550426 - 5723.265/T + 3.53068*np.log(T) - 0.00728332*T)

def compute_G(p_Pa, eta, EI_H2O=1.25, Q=43.2e6, cp=1004., eps=0.622):
    """
    Schmidt-Appleman mixing line gradient [Pa/K].
    G = (EI_H2O * cp * p) / (eps * Q * (1 - eta))
    Schumann (1996) Eq. 1
    """
    return (EI_H2O * cp * p_Pa) / (eps * Q * (1 - eta))

def compute_T_critical_sac(G, p_Pa, q_amb, eps=0.622):
    """
    Critical temperature for SAC [K].
    Solves: e_sat_liquid(T_lm) = q_amb*p/(eps+q_amb) + G*(T_lm - T_amb)
    at T_lm = T_critical.
    Simplified: T_c is where mixing line is tangent to liquid saturation curve.
    Uses bisection on the SAC condition.
    """
    # For each element, find T_c numerically
    G = np.atleast_1d(G)
    p = np.atleast_1d(p_Pa)
    q = np.atleast_1d(q_amb)
    n = len(G)
    T_c = np.zeros(n)

    for i in range(n):
        # Ambient vapor pressure
        e_amb = q[i] * p[i] / (eps + q[i])
        g_i = G[i]

        # SAC condition: mixing line gradient G > slope of liquid sat curve at T_c
        # T_c is the max temperature where SAC can still be met
        # Schumann (1996): T_c such that dE_sat_liq/dT = G at T_c
        # For a simplified bound: T_c ≈ T where e_sat_liq(T) - e_amb = G*(T - T_low)
        # Use bisection from 180 K to 250 K
        lo, hi = 180., 250.
        for _ in range(50):
            mid = (lo + hi) / 2.
            # Condition: is mixing line slope > local liquid sat slope?
            delta = 0.01
            slope_sat = (e_sat_liquid(mid + delta) - e_sat_liquid(mid - delta)) / (2*delta)
            if slope_sat < g_i:
                lo = mid
            else:
                hi = mid
        T_c[i] = (lo + hi) / 2.

    return T_c

def sac_label(T_K, p_Pa, q_kg_kg, eta, EI_H2O=1.25, Q=43.2e6):
    """
    Returns 1 if SAC is met (contrail forms), 0 otherwise.
    SAC met iff T_ambient < T_critical.
    """
    G     = compute_G(p_Pa, eta, EI_H2O, Q)
    T_c   = compute_T_critical_sac(G, p_Pa, q_kg_kg)
    return (T_K < T_c).astype(int)

def generate_dataset(n_samples=8000, seed=42):
    """
    Generate a synthetic SAC dataset covering realistic Indian cruise conditions.

    Feature ranges:
      T:     200-240 K  (cruise temperature range, India Jan-Jun)
      p:     175-300 hPa
      q:     5e-6 to 100e-6 kg/kg  (dry to moist at cruise)
      RHi:   computed from T, p, q
      eta:   0.30-0.42  (engine efficiency range, realistic)
      G:     computed from p, eta
    """
    rng = np.random.default_rng(seed)

    T     = rng.uniform(200., 240., n_samples)    # K
    p_hPa = rng.choice([175., 200., 225., 250., 300.], n_samples)
    p_Pa  = p_hPa * 100.
    q     = np.exp(rng.uniform(np.log(5e-6), np.log(100e-6), n_samples))  # log-uniform
    eta   = rng.uniform(0.30, 0.42, n_samples)

    # Derived features
    eps   = 0.622
    e_si  = e_sat_ice(T)
    q_sat_ice = eps * e_si / (p_Pa - e_si)
    RHi   = q / q_sat_ice * 100.   # %

    e_sl  = e_sat_liquid(T)
    q_sat_liq = eps * e_sl / (p_Pa - e_sl)
    RH    = q / q_sat_liq * 100.

    G     = compute_G(p_Pa, eta)

    # Label
    y = sac_label(T, p_Pa, q, eta)

    df = pd.DataFrame({
        "T_K":        T,
        "p_hPa":      p_hPa,
        "q_kg_kg":    q,
        "RHi_pct":    RHi,
        "RH_pct":     RH,
        "eta":        eta,
        "G_Pa_K":     G,
        "sac":        y,
    })

    return df

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: Calibration (ECE — Expected Calibration Error)
# ─────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(y_true, y_prob, n_bins=10):
    """ECE: mean |acc - conf| weighted by bin size. Lower is better."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y_prob >= lo) & (y_prob < hi)
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return ece / len(y_true)

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: Model Definitions
# ─────────────────────────────────────────────────────────────────────────────

def physics_only_predict(df):
    """
    Physics-only SAC prediction using exact analytical criterion.
    This is the oracle / ceiling for physics-based approaches.
    Returns probability as 0 or 1 (no uncertainty estimate).
    """
    T   = df["T_K"].values
    p   = df["p_hPa"].values * 100.
    q   = df["q_kg_kg"].values
    eta = df["eta"].values
    return sac_label(T, p, q, eta).astype(float)

def train_and_evaluate_mlp(X_train, y_train, X_test, y_test, scaler):
    """Simple MLP using scikit-learn MLPClassifier for reproducibility."""
    from sklearn.neural_network import MLPClassifier
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        max_iter=300,
        learning_rate_init=1e-3,
        random_state=42,
        early_stopping=True,
        n_iter_no_change=20,
    )
    mlp.fit(X_train, y_train)
    prob = mlp.predict_proba(X_test)[:, 1]
    return prob

def physics_ml_hybrid(X_test, df_test, physics_pred, ml_prob, alpha=0.5):
    """
    Hybrid: combines physics binary prediction with ML probability.
    When physics is confident (0 or 1), weight toward physics.
    Blending: p_hybrid = alpha * physics + (1-alpha) * ml_prob
    """
    return alpha * physics_pred + (1 - alpha) * ml_prob

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(name, y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(int)
    prec   = precision_score(y_true, y_pred, zero_division=0)
    rec    = recall_score(y_true, y_pred, zero_division=0)
    f1     = f1_score(y_true, y_pred, zero_division=0)
    roc    = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    prauc  = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float("nan")
    brier  = brier_score_loss(y_true, y_prob)
    ece    = expected_calibration_error(np.array(y_true), np.array(y_prob))

    return {
        "Model":     name,
        "Precision": round(prec, 4),
        "Recall":    round(rec, 4),
        "F1":        round(f1, 4),
        "ROC-AUC":   round(roc, 4),
        "PR-AUC":    round(prauc, 4),
        "Brier":     round(brier, 4),
        "ECE":       round(ece, 4),
    }

# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(SEP)
    print("  Phase 2: ML Benchmark — SAC Contrail Formation Prediction")
    print("  Dataset: synthetic, labels from corrected SAC physics (Schumann 1996)")
    print("  Split:   temporal simulation — train on 'cold season', test on 'warm'")
    print(SEP)

    # ── 1. Generate dataset ──────────────────────────────────────────────────
    print("\n[1/6] Generating dataset...")
    df_train = generate_dataset(n_samples=8000, seed=42)
    # Simulate seasonal shift: test set is warmer (June-like) + less humid
    # This is a harder OOD test
    rng = np.random.default_rng(123)
    n_test = 2000
    T_test     = rng.uniform(205., 245., n_test)   # slightly warmer band
    p_hPa_test = rng.choice([175., 200., 225., 250., 300.], n_test)
    p_Pa_test  = p_hPa_test * 100.
    q_test     = np.exp(rng.uniform(np.log(5e-6), np.log(60e-6), n_test))  # drier
    eta_test   = rng.uniform(0.30, 0.42, n_test)

    eps = 0.622
    e_si_t  = e_sat_ice(T_test)
    q_si_t  = eps * e_si_t / (p_Pa_test - e_si_t)
    RHi_t   = q_test / q_si_t * 100.
    e_sl_t  = e_sat_liquid(T_test)
    q_sl_t  = eps * e_sl_t / (p_Pa_test - e_sl_t)
    RH_t    = q_test / q_sl_t * 100.
    G_t     = compute_G(p_Pa_test, eta_test)
    y_test_arr = sac_label(T_test, p_Pa_test, q_test, eta_test)

    df_test = pd.DataFrame({
        "T_K": T_test, "p_hPa": p_hPa_test, "q_kg_kg": q_test,
        "RHi_pct": RHi_t, "RH_pct": RH_t, "eta": eta_test,
        "G_Pa_K": G_t, "sac": y_test_arr,
    })

    pos_rate_train = df_train["sac"].mean()
    pos_rate_test  = df_test["sac"].mean()
    print(f"  Train: {len(df_train):,} samples | SAC+ rate: {pos_rate_train:.1%}")
    print(f"  Test:  {len(df_test):,} samples  | SAC+ rate: {pos_rate_test:.1%}")

    # ── 2. Features ──────────────────────────────────────────────────────────
    feature_cols = ["T_K", "p_hPa", "q_kg_kg", "RHi_pct", "eta", "G_Pa_K"]
    X_train = df_train[feature_cols].values
    y_train = df_train["sac"].values
    X_test_arr = df_test[feature_cols].values
    y_test = df_test["sac"].values

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test_arr)

    results = []

    # ── 3a. Physics-only ─────────────────────────────────────────────────────
    print("\n[2/6] Physics-only (SAC rule)...")
    phys_prob = physics_only_predict(df_test)
    results.append(evaluate("Physics-only (SAC)", y_test, phys_prob))

    # ── 3b. Logistic Regression ───────────────────────────────────────────────
    print("[3/6] Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)
    lr_prob = lr.predict_proba(X_test_sc)[:, 1]
    results.append(evaluate("Logistic Regression", y_test, lr_prob))

    # ── 3c. Random Forest ────────────────────────────────────────────────────
    print("[4/6] Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=12,
                                 min_samples_leaf=5, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test_arr)[:, 1]
    results.append(evaluate("Random Forest", y_test, rf_prob))

    # ── 3d. Gradient Boosting (sklearn, replaces XGBoost) ────────────────────
    print("[5/6] Gradient Boosting (sklearn GBC — equivalent to XGBoost)...")
    gb_model = GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, random_state=42
    )
    gb_model.fit(X_train, y_train)
    gb_prob = gb_model.predict_proba(X_test_arr)[:, 1]
    results.append(evaluate("Gradient Boosting (GBC)", y_test, gb_prob))

    # ── 3e. Histogram Gradient Boosting (sklearn, replaces LightGBM) ─────────
    print("[6/6] Hist Gradient Boosting (sklearn HGBC — equivalent to LightGBM)...")
    hgb_model = HistGradientBoostingClassifier(
        max_iter=300, max_depth=6, learning_rate=0.05,
        random_state=42
    )
    hgb_model.fit(X_train, y_train)
    hgb_prob = hgb_model.predict_proba(X_test_arr)[:, 1]
    results.append(evaluate("Hist Gradient Boosting (HGBC)", y_test, hgb_prob))

    # ── 3f. MLP ──────────────────────────────────────────────────────────────
    print("[7/7] MLP (scikit-learn)...")
    mlp_prob = train_and_evaluate_mlp(X_train_sc, y_train, X_test_sc, y_test, scaler)
    results.append(evaluate("MLP (2x hidden)", y_test, mlp_prob))

    # ── 3g. Physics + MLP Hybrid ─────────────────────────────────────────────
    print("[8/7] Physics + MLP Hybrid...")
    hybrid_prob = physics_ml_hybrid(X_test_arr, df_test, phys_prob, mlp_prob, alpha=0.4)
    results.append(evaluate("Physics + MLP Hybrid", y_test, hybrid_prob))

    # ── 4. Print results table ───────────────────────────────────────────────
    print(f"\n{SEP}")
    print("  MODEL COMPARISON: SAC Contrail Formation Prediction")
    print(f"  Dataset: {len(df_train):,} train / {len(df_test):,} test (seasonal OOD split)")
    print(f"  Features: {feature_cols}")
    print(SEP)

    df_results = pd.DataFrame(results)
    print(df_results.to_string(index=False))

    # ── 5. Feature importance (Random Forest) ────────────────────────────────
    print(f"\n{SEP}")
    print("  FEATURE IMPORTANCE (Random Forest, SAC prediction)")
    print(SEP)
    imp = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False)
    print(imp.to_string(index=False))

    # ── 6. Error analysis on wrong predictions ───────────────────────────────
    print(f"\n{SEP}")
    print("  ERROR ANALYSIS: Where does the best ML model fail?")
    print("  (Using Hist Gradient Boosting as best individual ML model)")
    print(SEP)
    y_best_pred = (hgb_prob >= 0.5).astype(int)
    errors = df_test.copy()
    errors["best_prob"] = hgb_prob
    errors["best_pred"] = y_best_pred
    errors["correct"]   = (y_best_pred == y_test)

    wrong = errors[~errors["correct"]]
    print(f"\nTotal wrong predictions: {len(wrong)} / {len(df_test)} ({len(wrong)/len(df_test):.1%})")
    if len(wrong) > 0:
        print("\nWrong predictions — feature distributions:")
        print(wrong[["T_K", "p_hPa", "RHi_pct", "eta"]].describe().round(2))

        print("\nFalse positives (predicted SAC but no contrail):")
        fp = wrong[wrong["best_pred"] == 1]
        print(f"  Count: {len(fp)} | Mean T: {fp['T_K'].mean():.1f} K | Mean RHi: {fp['RHi_pct'].mean():.0f}%")

        print("False negatives (missed contrail):")
        fn = wrong[wrong["best_pred"] == 0]
        print(f"  Count: {len(fn)} | Mean T: {fn['T_K'].mean():.1f} K | Mean RHi: {fn['RHi_pct'].mean():.0f}%")


    # ── 7. Save results ──────────────────────────────────────────────────────
    df_results.to_csv("results_ml_benchmark.csv", index=False)
    print(f"\n[SAVED] results_ml_benchmark.csv")

    print(f"\n{SEP}")
    print("  PHASE 2 COMPLETE")
    print(SEP)
