"""
physics/thermo.py
=================
Pure, unit-tested thermodynamic and contrail-formation calculations.

All functions enforce explicit SI/meteorological units:
  - Temperature: Kelvin (K)
  - Pressure: hPa (1 hPa = 100 Pa)
  - Specific humidity: kg / kg
  - Relative humidity (liquid or ice): percent (%)
"""
from __future__ import annotations

import numpy as np

# Physical constants
G_ACCEL = 9.80665        # m s^-2
R_DRY_AIR = 287.05287    # J kg^-1 K^-1
LAPSE_RATE = 0.0065      # K m^-1
T_SEA_LEVEL = 288.15     # K
P_SEA_LEVEL_HPA = 1013.25
P_TROPOPAUSE_HPA = 226.32
T_TROPOPAUSE_K = 216.65
EPSILON_H2O = 0.62198    # M_H2O / M_dry_air


def isa_temperature_K(pressure_hPa: np.ndarray | float) -> np.ndarray:
    """Analytical ICAO Doc 7488 Standard Atmosphere temperature (K)."""
    p = np.asarray(pressure_hPa, dtype=np.float64)
    exponent = R_DRY_AIR * LAPSE_RATE / G_ACCEL
    t = np.where(
        p >= P_TROPOPAUSE_HPA,
        T_SEA_LEVEL * (p / P_SEA_LEVEL_HPA) ** exponent,
        T_TROPOPAUSE_K,
    )
    return t.astype(np.float64)


def saturation_vapor_pressure_ice_Pa(T_K: np.ndarray | float) -> np.ndarray:
    """Saturation vapor pressure over hexagonal ice (Pa), Murphy & Koop (2005)."""
    t = np.clip(np.asarray(T_K, dtype=np.float64), 110.0, 273.16)
    return np.exp(
        9.550426 - 5723.265 / t + 3.53068 * np.log(t) - 0.00728332 * t
    )


def saturation_vapor_pressure_water_Pa(T_K: np.ndarray | float) -> np.ndarray:
    """Saturation vapor pressure over supercooled liquid water (Pa), Murphy & Koop (2005)."""
    t = np.clip(np.asarray(T_K, dtype=np.float64), 123.0, 332.0)
    ln_p = (
        54.842763
        - 6763.22 / t
        - 4.210 * np.log(t)
        + 0.000367 * t
        + np.tanh(0.0415 * (t - 218.8))
        * (53.878 - 1331.22 / t - 9.44523 * np.log(t) + 0.014025 * t)
    )
    return np.exp(ln_p)


def rh_water_to_rhi_pct(
    rh_water_pct: np.ndarray | float,
    T_K: np.ndarray | float,
) -> np.ndarray:
    """Convert relative humidity w.r.t. liquid water (%) to RHi w.r.t. ice (%)."""
    rh_w = np.asarray(rh_water_pct, dtype=np.float64)
    t = np.asarray(T_K, dtype=np.float64)
    e_sw = saturation_vapor_pressure_water_Pa(t)
    e_si = saturation_vapor_pressure_ice_Pa(t)
    return rh_w * (e_sw / e_si)


def rhi_pct_to_specific_humidity(
    rhi_pct: np.ndarray | float,
    T_K: np.ndarray | float,
    pressure_hPa: np.ndarray | float,
) -> np.ndarray:
    """Convert RHi (%) to specific humidity q (kg/kg)."""
    rhi = np.asarray(rhi_pct, dtype=np.float64)
    t = np.asarray(T_K, dtype=np.float64)
    p_pa = np.asarray(pressure_hPa, dtype=np.float64) * 100.0
    e_si = saturation_vapor_pressure_ice_Pa(t)
    e = (rhi / 100.0) * e_si
    denom = np.maximum(p_pa - (1.0 - EPSILON_H2O) * e, 1.0)
    return EPSILON_H2O * e / denom


def specific_humidity_to_rhi_pct(
    q_kg_kg: np.ndarray | float,
    T_K: np.ndarray | float,
    pressure_hPa: np.ndarray | float,
) -> np.ndarray:
    """Convert specific humidity q (kg/kg) to RHi (%) via Murphy & Koop (2005)."""
    q = np.asarray(q_kg_kg, dtype=np.float64)
    t = np.asarray(T_K, dtype=np.float64)
    p_pa = np.asarray(pressure_hPa, dtype=np.float64) * 100.0
    e_si = saturation_vapor_pressure_ice_Pa(t)
    e = q * p_pa / (EPSILON_H2O + (1.0 - EPSILON_H2O) * q)
    return 100.0 * e / e_si


def schumann_sac_T_crit_K(
    pressure_hPa: float,
    eta: float = 0.36,
    ei_h2o: float = 1.25,
    q_fuel: float = 43.2e6,
) -> float:
    """Compute Schumann (1996) Schmidt-Appleman critical threshold temperature (K).

    Returns the threshold temperature at liquid saturation (RH_w = 0% dry limit);
    below this temperature contrails can form even in dry air, and higher ambient
    RH slightly raises the effective threshold.
    """
    p_pa = float(pressure_hPa) * 100.0
    cp = 1004.0
    g_slope = (ei_h2o * cp * p_pa) / (EPSILON_H2O * q_fuel * (1.0 - eta))

    lo, hi = 170.0, 270.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        de_dt = (
            saturation_vapor_pressure_water_Pa(mid + 0.01)
            - saturation_vapor_pressure_water_Pa(mid - 0.01)
        ) / 0.02
        if de_dt < g_slope:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def sac_formed(
    T_K: float,
    rhi_pct: float,
    pressure_hPa: float,
    eta: float = 0.36,
    ei_h2o: float = 1.25,
    q_fuel: float = 43.2e6,
) -> bool:
    """Evaluate exact Schmidt-Appleman Criterion (Schumann 1996) including ambient humidity."""
    return bool(
        classify_contrail_condition(
            T_K=T_K,
            rhi_pct=rhi_pct,
            pressure_hPa=pressure_hPa,
            eta=eta,
            ei_h2o=ei_h2o,
            q_fuel=q_fuel,
        )["sac_satisfied"]
    )


def classify_contrail_condition(
    T_K: float,
    rhi_pct: float,
    pressure_hPa: float,
    eta: float = 0.36,
    ei_h2o: float = 1.25,
    q_fuel: float = 43.2e6,
) -> dict[str, object]:
    """Classify atmospheric conditions into SAC / ISSR contrail categories."""
    if np.isnan(T_K) or np.isnan(rhi_pct) or np.isnan(pressure_hPa):
        return {
            "sac_satisfied": False,
            "issr_satisfied": False,
            "persistent_contrail": False,
            "category": "Missing Weather Data",
            "t_sac_crit_K": np.nan,
        }

    t_crit_dry = schumann_sac_T_crit_K(pressure_hPa, eta=eta, ei_h2o=ei_h2o, q_fuel=q_fuel)
    p_pa = float(pressure_hPa) * 100.0
    g_slope = (ei_h2o * 1004.0 * p_pa) / (EPSILON_H2O * q_fuel * (1.0 - eta))
    e_amb = (rhi_pct / 100.0) * float(saturation_vapor_pressure_ice_Pa(T_K))
    # Mixing line crosses liquid saturation if e_mix(T) >= e_sw(T) anywhere on [T_K, t_crit_dry]
    if T_K >= t_crit_dry:
        sac = False
    else:
        t_grid = np.linspace(T_K, t_crit_dry, 50)
        e_mix = e_amb + g_slope * (t_grid - T_K)
        e_sw = saturation_vapor_pressure_water_Pa(t_grid)
        sac = bool(np.any(e_mix >= e_sw))

    issr = bool(rhi_pct >= 100.0)
    persistent = bool(sac and issr)
    if persistent:
        cat = "Persistent Contrail Conditions (SAC + ISSR)"
    elif sac:
        cat = "Non-Persistent Contrail (SAC only)"
    else:
        cat = "No Contrail"

    return {
        "sac_satisfied": sac,
        "issr_satisfied": issr,
        "persistent_contrail": persistent,
        "category": cat,
        "t_sac_crit_K": round(t_crit_dry, 2),
    }


def pressure_to_isa_altitude_ft(pressure_hPa: np.ndarray | float) -> np.ndarray:
    """Convert pressure (hPa) to standard ICAO barometric altitude (ft)."""
    p = np.asarray(pressure_hPa, dtype=np.float64)
    exponent = R_DRY_AIR * LAPSE_RATE / G_ACCEL
    alt_trop_m = (T_SEA_LEVEL / LAPSE_RATE) * (1.0 - (p / P_SEA_LEVEL_HPA) ** exponent)
    # Above tropopause (p < 226.32 hPa), isothermal stratosphere starting at 11,000 m
    h_trop_m = 11000.0
    alt_strat_m = h_trop_m + (R_DRY_AIR * T_TROPOPAUSE_K / G_ACCEL) * np.log(P_TROPOPAUSE_HPA / p)
    alt_m = np.where(p >= P_TROPOPAUSE_HPA, alt_trop_m, alt_strat_m)
    return alt_m / 0.3048
