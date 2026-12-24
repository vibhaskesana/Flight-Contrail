"""
Generate Publication-Quality Figures (300 DPI) for Journal Manuscript
=====================================================================
Reads audited CSVs directly and outputs 4 multi-panel figures to paper/figures/.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs("paper/figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def make_fig1_nwp_profiles():
    df = pd.read_csv("results_real_nwp_profiles.csv")
    era = df[df["source"] == "ERA5_Monsoon_2026-08-01"].sort_values("pressure_hPa")
    gfs = df[df["source"] == "GFS_Winter_2026-01-15"].sort_values("pressure_hPa")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)

    # Panel (a): Temperature vs Pressure
    ax = axes[0]
    ax.plot(era["T_isa_K"], era["pressure_hPa"], "k--", lw=1.8, marker="s", ms=5, label="ICAO Doc 7488 ISA")
    ax.plot(era["T_sac_crit_K"], era["pressure_hPa"], "g:", lw=1.8, label="SAC Threshold ($T_c$, $\\eta=0.36$)")
    ax.plot(gfs["T_mean_K"], gfs["pressure_hPa"], "b-o", lw=2.0, ms=5.5, label="Real GFS Winter (2026-01-15)")
    ax.fill_betweenx(gfs["pressure_hPa"], gfs["T_min_K"], gfs["T_max_K"], color="b", alpha=0.12)
    ax.plot(era["T_mean_K"], era["pressure_hPa"], "r-^", lw=2.0, ms=6, label="Real ERA5 Monsoon (2026-08-01)")
    ax.fill_betweenx(era["pressure_hPa"], era["T_min_K"], era["T_max_K"], color="r", alpha=0.12)
    ax.invert_yaxis()
    ax.set_yticks([300, 250, 225, 200, 175])
    ax.set_ylabel("Pressure Level (hPa)")
    ax.set_xlabel("Temperature (K)")
    ax.set_title("(a) Upper-Tropospheric Temperature")
    ax.legend(loc="lower left", framealpha=0.92)

    # Panel (b): RHi and PCZ area
    ax = axes[1]
    ax.plot(era["RHi_mean_pct"], era["pressure_hPa"], "r-^", lw=2.0, label="ERA5 Mean $\\mathrm{RH}_i$ (%)")
    ax.plot(era["RHi_max_pct"], era["pressure_hPa"], "r--", lw=1.3, alpha=0.7, label="ERA5 Max $\\mathrm{RH}_i$ (%)")
    ax.plot(gfs["RHi_mean_pct"], gfs["pressure_hPa"], "b-o", lw=2.0, label="GFS Mean $\\mathrm{RH}_i$ (%)")
    ax.plot(era["pcz_adj097_pct"], era["pressure_hPa"], "m-D", lw=1.8, ms=5, label="ERA5 PCZ Area (%, $r_{\\mathrm{adj}}=0.97$)")
    ax.axvline(100.0, color="gray", ls=":", lw=1.2, label="Ice Saturation (100%)")
    ax.set_xlabel("Relative Humidity over Ice / PCZ Area (%)")
    ax.set_title("(b) Moisture & Persistent Contrail Zones")
    ax.legend(loc="lower right", framealpha=0.92)

    # Panel (c): Wind Speed
    ax = axes[2]
    ax.plot(era["wind_mean_m_s"], era["pressure_hPa"], "r-^", lw=2.0, label="ERA5 Monsoon Mean Wind")
    ax.plot(era["wind_max_m_s"], era["pressure_hPa"], "r--", lw=1.3, alpha=0.7, label="ERA5 Monsoon Max Wind")
    ax.plot(gfs["wind_mean_m_s"], gfs["pressure_hPa"], "b-o", lw=2.0, label="GFS Winter Jet Mean Wind")
    ax.plot(gfs["wind_max_m_s"], gfs["pressure_hPa"], "b--", lw=1.3, alpha=0.7, label="GFS Winter Jet Max Wind")
    ax.set_xlabel("Horizontal Wind Speed (m s$^{-1}$)")
    ax.set_title("(c) Subtropical Jet vs. Monsoon Flow")
    ax.legend(loc="lower right", framealpha=0.92)

    fig.suptitle("Delhi–Mumbai Corridor (15.0–29.5°N, 68.0–78.0°E): Real NWP vs. ICAO ISA Profiles", fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig("paper/figures/fig1_nwp_profiles.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[SAVED] paper/figures/fig1_nwp_profiles.png")


def make_fig2_era5_and_diurnal():
    df_era = pd.read_csv("results_real_era5_cocip.csv")
    df_diu = pd.read_csv("results_diurnal_corridors.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    # Panel (a): Real ERA5 Monsoon FL410 EF across Departure Hours & Regimes
    ax = axes[0]
    sub_diu = df_era[df_era["experiment"] == "diurnal_altitude"]
    fl410 = sub_diu[sub_diu["FL"] == "FL410"].copy()
    x = np.arange(len(fl410))
    ist_labels = ["06:00 IST\n(00:30Z)", "08:30 IST\n(03:00Z)", "11:30 IST\n(06:00Z)",
                  "14:30 IST\n(09:00Z)", "17:30 IST\n(12:00Z)", "19:00 IST\n(13:30Z)"]
    bars = ax.bar(x, fl410["ef_J"] / 1e12, width=0.55, color="#1f77b4", edgecolor="black", linewidth=0.7,
                  label="FL410 Clear-Sky ($r_{\\mathrm{adj}}=0.97$)")
    for i, val in enumerate(fl410["ef_J"] / 1e12):
        ax.text(i, val + 0.12, f"{val:.2f}", ha="center", va="bottom", fontsize=8)

    # Overlay monsoon OLR=180 & rhi_adj=0.90 markers at 03:00Z (idx 1) and 13:30Z (idx 5)
    olr = df_era[(df_era["experiment"] == "monsoon_olr_sens") & (df_era["FL"] == "FL410")]
    for _, r in olr.iterrows():
        idx = 1 if r["dep_utc"] == "03:00" else 5
        ax.scatter(idx, r["ef_J"] / 1e12, color="green", s=80, zorder=5, marker="D",
                   label="Monsoon Cloud OLR=180 W/m²" if idx == 1 else "")
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(ist_labels)
    ax.set_ylabel("Energy Forcing EF ($10^{12}$ J)")
    ax.set_title("(a) Real ERA5 Monsoon (2026-08-01) FL410 Diurnal EF\n[FL310–FL400 EF = 0 across all hours]")
    ax.set_ylim(-1.1, 5.4)
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (b): Multi-Corridor Diurnal Switch (Moist 1.5x, A320)
    ax = axes[1]
    moist = df_diu[(df_diu["corridor"] == "Delhi-Mumbai") & (df_diu["rhi_label"] == "Moist_1.5x")]
    tod_order = ["Dawn_0630IST", "Noon_1130IST", "Dusk_1730IST", "Night_2130IST"]
    tod_labels = ["Dawn (06:30 IST)", "Noon (11:30 IST)", "Dusk (17:30 IST)", "Night (21:30 IST)"]
    colors = ["#2ca02c", "#ff7f0e", "#d62728", "#4b0082"]
    markers = ["o", "s", "^", "D"]
    for tod, lbl, c, m in zip(tod_order, tod_labels, colors, markers):
        s = moist[moist["time_of_day"] == tod].sort_values("alt_ft")
        ax.plot(s["alt_ft"] / 100.0, s["ef_J"] / 1e14, color=c, marker=m, lw=2.0, ms=5.5, label=lbl)
    ax.axhline(0, color="black", lw=1.0, ls="--")
    ax.set_xticks([290, 310, 330, 350, 370, 390, 410])
    ax.set_xticklabels([f"FL{f}" for f in [290, 310, 330, 350, 370, 390, 410]])
    ax.set_xlabel("Flight Level")
    ax.set_ylabel("Energy Forcing EF ($10^{14}$ J)")
    ax.set_title("(b) Diurnal SW/LW Switching across Flight Levels\n(Delhi–Mumbai, Moist 1.5×, Astronomic TOA Rad)")
    ax.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    fig.savefig("paper/figures/fig2_era5_diurnal_sensitivity.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[SAVED] paper/figures/fig2_era5_diurnal_sensitivity.png")


def make_fig3_corridor_pareto():
    df_c = pd.read_csv("results_C_seasonal.csv")
    df_diu = pd.read_csv("results_diurnal_corridors.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.5))

    # Panel (a): Seasonal EF at FL350 across 3 Corridors
    ax = axes[0]
    fl350 = df_c[df_c["alt_ft"] == 35000].copy()
    seasons = ["January (Winter-Dry)", "March (Pre-Monsoon)", "June (Monsoon)", "October (Post-Monsoon)"]
    short_s = ["Jan\n(1.0×)", "Mar\n(1.5×)", "Jun\n(2.5×)", "Oct\n(2.0×)"]
    corridors = ["Delhi-Mumbai", "Bengaluru-Delhi", "Chennai-Kolkata"]
    c_colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    width = 0.25
    x = np.arange(len(seasons))
    for i, (corr, col) in enumerate(zip(corridors, c_colors)):
        vals = []
        for s in seasons:
            r = fl350[(fl350["corridor"] == corr) & (fl350["season"] == s)]
            vals.append(float(r["ef_J"].iloc[0]) / 1e14 if len(r) else 0.0)
        ax.bar(x + (i - 1) * width, vals, width=width, color=col, edgecolor="black", lw=0.6, label=corr)
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(short_s)
    ax.set_ylabel("Energy Forcing at FL350 ($10^{14}$ J)")
    ax.set_title("(a) Seasonal & Corridor Asymmetry at FL350 (A320)")
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (b): CO2 vs Mean EF Trade-off across FLs (Diurnal Mean across 4 times, Moist 1.5x)
    ax = axes[1]
    moist = df_diu[df_diu["rhi_label"] == "Moist_1.5x"]
    for corr, col, mk in zip(corridors, c_colors, ["o", "s", "^"]):
        sub = moist[moist["corridor"] == corr].groupby("alt_ft").agg(
            co2_kg=("co2_kg", "mean"),
            ef_J=("ef_J", "mean"),
        ).reset_index().sort_values("co2_kg")
        ax.plot(sub["co2_kg"], sub["ef_J"] / 1e14, color=col, marker=mk, lw=1.8, ms=6, label=corr)
        for _, row in sub.iterrows():
            if row["alt_ft"] in [29000, 35000, 37000, 41000] and corr == "Delhi-Mumbai":
                ax.annotate(f"FL{int(row['alt_ft']//100)}", (row["co2_kg"], row["ef_J"] / 1e14),
                            textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    ax.axhline(0, color="black", lw=1.0, ls="--")
    ax.set_xlabel("Mean Fuel-Burn $\\mathrm{CO}_2$ per Flight (kg)")
    ax.set_ylabel("Diurnal-Mean Contrail EF ($10^{14}$ J)")
    ax.set_title("(b) $\\mathrm{CO}_2$ vs. Diurnal-Mean Contrail EF Trade-Off")
    ax.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    fig.savefig("paper/figures/fig3_corridor_pareto_seasonal.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[SAVED] paper/figures/fig3_corridor_pareto_seasonal.png")


def make_fig4_ml_benchmarks():
    df_pcz = pd.read_csv("results_ml_real_era5_pcz.csv")
    df_reg = pd.read_csv("results_ml_ef_surrogate_reg.csv")
    df_imp = pd.read_csv("results_ml_ef_surrogate_importance.csv").head(8)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))

    # Panel (a): 6h-Ahead Real ERA5 PCZ Forecasting
    ax = axes[0]
    pcz = df_pcz[df_pcz["Task"] == "PCZ_6h_ahead"].copy()
    short_names = ["Persist.", "LogReg", "RF", "GBC", "HGBC", "MLP", "Hybrid\n(HGBC+MLP)"]
    x = np.arange(len(pcz))
    w = 0.27
    ax.bar(x - w, pcz["ROC_AUC"], width=w, label="ROC-AUC", color="#1f77b4", edgecolor="black", lw=0.5)
    ax.bar(x, pcz["PR_AUC"], width=w, label="PR-AUC", color="#ff7f0e", edgecolor="black", lw=0.5)
    ax.bar(x + w, pcz["F1"], width=w, label="F1 Score", color="#2ca02c", edgecolor="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (Held-Out 12Z→18Z)")
    ax.set_title("(a) 6h-Ahead Real ERA5 Persistent Contrail Forecasting")
    ax.legend(loc="upper left", framealpha=0.92)

    # Panel (b): CoCiP EF Surrogate R² and MAE
    ax = axes[1]
    reg_short = ["Ridge", "RF", "GBR", "HGBR", "MLP", "Physics\nHybrid"]
    x2 = np.arange(len(df_reg))
    bars = ax.bar(x2, df_reg["R2"], width=0.52, color="#4c72b0", edgecolor="black", lw=0.6, label="$R^2$ (5-Fold OOF)")
    for i, (r2_val, mae_val) in enumerate(zip(df_reg["R2"], df_reg["MAE_1e14_J"])):
        ax.text(i, max(r2_val, 0) + 0.02, f"$R^2$={r2_val:.2f}\nMAE={mae_val:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x2)
    ax.set_xticklabels(reg_short)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Out-of-Fold $R^2$ (EF in $10^{14}$ J)")
    ax.set_title("(b) Fast CoCiP Energy Forcing Surrogate Performance ($n=418$)")

    plt.tight_layout()
    fig.savefig("paper/figures/fig4_ml_benchmarks.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("[SAVED] paper/figures/fig4_ml_benchmarks.png")


if __name__ == "__main__":
    make_fig1_nwp_profiles()
    make_fig2_era5_and_diurnal()
    make_fig3_corridor_pareto()
    make_fig4_ml_benchmarks()
    print("[DONE] All 4 figures generated.")
