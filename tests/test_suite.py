"""
tests/test_suite.py
===================
Unit and integration tests for IndiaContrail thermodynamic conversions,
vertical/spatiotemporal flight-weather matching (>40,000 ft), CoCiP domain
bounds, and FastAPI endpoints.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config import CORRIDORS, PRESSURE_LEVELS_HPA
from physics.thermo import (
    classify_contrail_condition,
    isa_temperature_K,
    pressure_to_isa_altitude_ft,
    rh_water_to_rhi_pct,
    rhi_pct_to_specific_humidity,
    saturation_vapor_pressure_ice_Pa,
    saturation_vapor_pressure_water_Pa,
    schumann_sac_T_crit_K,
    specific_humidity_to_rhi_pct,
)
from physics.data_matching import match_flights_to_weather_grid
from physics.cocip_runner import build_flight_from_trajectory, estimate_fuel_and_co2
from physics.met_builder import build_synthetic_met, build_synthetic_rad
from physics.route_advisor import advise_route


class TestThermodynamics(unittest.TestCase):
    def test_pressure_levels_cover_fl290_to_fl430(self):
        self.assertGreaterEqual(max(PRESSURE_LEVELS_HPA), 350)
        self.assertLessEqual(min(PRESSURE_LEVELS_HPA), 150)

    def test_isa_temperature_icao_reference(self):
        t_300 = float(isa_temperature_K(300.0))
        t_200 = float(isa_temperature_K(200.0))
        t_150 = float(isa_temperature_K(150.0))
        self.assertAlmostEqual(t_300, 228.58, delta=0.1)
        self.assertAlmostEqual(t_200, 216.65, delta=0.05)
        self.assertAlmostEqual(t_150, 216.65, delta=0.05)

    def test_murphy_koop_ice_lt_water_below_freezing(self):
        for tk in [200.0, 220.0, 240.0, 260.0]:
            self.assertLess(
                float(saturation_vapor_pressure_ice_Pa(tk)),
                float(saturation_vapor_pressure_water_Pa(tk)),
            )

    def test_rhi_specific_humidity_round_trip(self):
        for p in [300.0, 200.0, 150.0]:
            for tk in [210.0, 225.0]:
                rhi_in = 108.5
                q = rhi_pct_to_specific_humidity(rhi_in, tk, p)
                rhi_out = float(specific_humidity_to_rhi_pct(q, tk, p))
                self.assertAlmostEqual(rhi_out, rhi_in, places=5)

    def test_rh_water_to_rhi_exceeds_rh_water(self):
        # At -55 C (218.15 K), RH_w=70% corresponds to ice supersaturation (RHi > 100%)
        rhi = float(rh_water_to_rhi_pct(70.0, 218.15))
        self.assertGreater(rhi, 100.0)

    def test_sac_and_issr_classification(self):
        # Cold and ice-supersaturated -> persistent contrail
        res_pers = classify_contrail_condition(215.0, 115.0, 200.0)
        self.assertTrue(res_pers["sac_satisfied"])
        self.assertTrue(res_pers["issr_satisfied"])
        self.assertTrue(res_pers["persistent_contrail"])

        # Warm troposphere -> no contrail
        res_warm = classify_contrail_condition(250.0, 110.0, 300.0)
        self.assertFalse(res_warm["sac_satisfied"])
        self.assertFalse(res_warm["persistent_contrail"])

        # Missing input -> never replaced with zero
        res_nan = classify_contrail_condition(np.nan, 110.0, 200.0)
        self.assertEqual(res_nan["category"], "Missing Weather Data")
        self.assertFalse(res_nan["sac_satisfied"])

        # Critical temperature should decrease with altitude (higher at higher p)
        self.assertGreater(schumann_sac_T_crit_K(300.0), schumann_sac_T_crit_K(150.0))


class TestFlightWeatherMatching(unittest.TestCase):
    def _build_analytical_grid(self) -> xr.Dataset:
        levels = np.array([350.0, 300.0, 250.0, 200.0, 150.0])
        lats = np.array([15.0, 22.0, 30.0])
        lons = np.array([68.0, 73.0, 78.0])
        times = pd.date_range("2026-12-23 06:00:00", periods=2, freq="1h")
        coords = {"level": levels, "latitude": lats, "longitude": lons, "time": times}
        dims = ["level", "latitude", "longitude", "time"]

        gh_1d = pressure_to_isa_altitude_ft(levels) * 0.3048
        t_1d = isa_temperature_K(levels)
        rhi_1d = np.array([40.0, 60.0, 85.0, 110.0, 120.0])

        gh = xr.DataArray(gh_1d, coords={"level": levels}, dims=["level"]).broadcast_like(
            xr.DataArray(np.zeros((len(levels), len(lats), len(lons), len(times))), coords=coords, dims=dims)
        )
        tk = xr.DataArray(t_1d, coords={"level": levels}, dims=["level"]).broadcast_like(gh)
        rhi = xr.DataArray(rhi_1d, coords={"level": levels}, dims=["level"]).broadcast_like(gh)

        return xr.Dataset(
            {
                "air_temperature": tk,
                "rhi_pct": rhi,
                "geopotential_height_m": gh,
            }
        )

    def test_matching_above_40000_ft_and_nan_bounds(self):
        ds = self._build_analytical_grid()
        flights = pd.DataFrame(
            {
                "callsign": ["TEST420", "OUT_OF_DOMAIN", "TOO_HIGH"],
                "latitude": [22.0, 45.0, 22.0],
                "longitude": [73.0, 73.0, 73.0],
                "altitude_ft": [42000.0, 35000.0, 55000.0],
                "time": ["2026-12-23 06:30:00", "2026-12-23 06:30:00", "2026-12-23 06:30:00"],
            }
        )
        matched = match_flights_to_weather_grid(flights, ds)

        # Row 0: 42,000 ft sits between 200 hPa (~38.7k ft) and 150 hPa (~44.7k ft)
        self.assertTrue(bool(matched.loc[0, "in_weather_domain"]))
        self.assertAlmostEqual(float(matched.loc[0, "matched_T_K"]), 216.65, delta=0.1)
        self.assertGreater(float(matched.loc[0, "matched_RHi_pct"]), 110.0)
        self.assertTrue(bool(matched.loc[0, "persistent_contrail"]))

        # Out-of-domain and above-150hPa rows stay NaN (not 0)
        self.assertFalse(bool(matched.loc[1, "in_weather_domain"]))
        self.assertTrue(pd.isna(matched.loc[1, "matched_T_K"]))
        self.assertEqual(matched.loc[2, "contrail_category"], "Outside Vertical Grid")
        self.assertTrue(pd.isna(matched.loc[2, "matched_RHi_pct"]))


class TestPhysicsAndMetBounds(unittest.TestCase):
    def test_synthetic_met_covers_fl290_to_fl430(self):
        c = CORRIDORS[0]
        met = build_synthetic_met(c.bbox, "2026-12-23 00:00", "2026-12-23 12:00")
        rad = build_synthetic_rad(c.bbox, "2026-12-23 00:00", "2026-12-23 12:00")
        self.assertIn(350.0, met.data["level"].values)
        self.assertIn(150.0, met.data["level"].values)
        self.assertIn("top_net_solar_radiation", rad.data.data_vars)

    def test_openap_co2_positive_for_a320(self):
        df = pd.DataFrame(
            {
                "longitude": np.linspace(77.1, 72.9, 10),
                "latitude": np.linspace(28.5, 19.1, 10),
                "altitude_ft": np.full(10, 41000.0),
                "time": pd.date_range("2026-12-23 06:00", periods=10, freq="5min"),
            }
        )
        fl = build_flight_from_trajectory(df, "TEST-A320", "A320")
        fl = estimate_fuel_and_co2(fl, "A320")
        self.assertGreater(float(fl["co2_kg"].sum()), 5000.0)

    def test_route_advisor_evaluates_fl290_to_fl430(self):
        advice = advise_route(
            CORRIDORS[0],
            date_str="2026-12-23",
            aircraft_type="A320",
            n_waypoints=10,
            use_live_weather=False,
        )
        alts = [r["altitude_ft"] for r in advice]
        self.assertIn(29000, alts)
        self.assertIn(41000, alts)
        self.assertIn(43000, alts)
        for r in advice:
            self.assertEqual(r["status"], "ok")


class TestFastAPIEndpoints(unittest.TestCase):
    def test_api_health_corridors_and_estimate(self):
        from fastapi.testclient import TestClient
        from api.main import app

        client = TestClient(app)
        r_health = client.get("/health")
        self.assertEqual(r_health.status_code, 200)
        self.assertEqual(r_health.json()["status"], "ok")

        r_cor = client.get("/corridors")
        self.assertEqual(r_cor.status_code, 200)
        self.assertEqual(len(r_cor.json()), 3)

        payload = {
            "flight_id": "TEST-420",
            "aircraft_type": "A320",
            "use_live_weather": False,
            "waypoints": [
                {"longitude": 77.0, "latitude": 28.0, "altitude_ft": 41000, "time": "2026-12-23T06:00:00"},
                {"longitude": 75.0, "latitude": 24.0, "altitude_ft": 41000, "time": "2026-12-23T06:30:00"},
                {"longitude": 73.0, "latitude": 19.5, "altitude_ft": 41000, "time": "2026-12-23T07:00:00"},
            ],
        }
        r_est = client.post("/estimate", json=payload)
        self.assertEqual(r_est.status_code, 200)
        body = r_est.json()
        self.assertGreater(body["co2_kg"], 0.0)
        self.assertIn("weather_source", body)


if __name__ == "__main__":
    unittest.main()
