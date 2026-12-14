"""Conservative daily water stores and diagnostic climate forcing."""

from dataclasses import dataclass

import numpy as np

DAYS = 365
SECONDS_PER_DAY = 86_400.0
DRY_START_DAY = 195
DRY_END_DAY = 233
STORM_DAY = 245
PARAMETERS = {
    "weather_seed": 0,
    "warmest_day": 202,
    "wet_season_peak_day": 45,
    "wet_season_modulation": 0.37,
    "ordinary_event_daily_probability": 0.31,
    "ordinary_event_gamma_shape": 1.7,
    "snow_all_below_c": -1.0,
    "rain_all_above_c": 2.0,
    "melt_mm_per_c_day": 2.8,
    "sublimation_mm_per_day": 0.06,
    "soil_capacity_mm": 55.0,
    "soil_field_capacity_mm": 9.0,
    "soil_frozen_at_c": -2.0,
    "soil_thawed_at_c": 2.0,
    "warm_infiltration_limit_mm_per_day": 9.0,
    "frozen_infiltration_fraction": 0.15,
    "warm_percolation_fraction_per_day": 0.06,
    "et_offset_mm_per_day": 0.06,
    "et_mm_per_c_day": 0.09,
    "aquifer_capacity_mm": 80.0,
    "aquifer_recession_days": 35.0,
    "aquifer_minimum_drain_mm_per_day": 0.01,
    "surface_recession_days": 1.8,
    "surface_minimum_drain_mm_per_day": 0.02,
    "channel_travel_speed_m_per_s": 1.0,
}
STORES = ("swe", "soil", "groundwater", "surface")
FLUXES = (
    "precipitation",
    "rain",
    "snowfall",
    "sublimation",
    "melt",
    "evapotranspiration",
    "recharge",
    "runoff",
    "baseflow",
    "melt_runoff",
    "melt_evapotranspiration",
)


@dataclass
class WaterYear:
    temperature_c: np.ndarray
    daily_mm: dict[str, np.ndarray]
    stock_mm: dict[str, np.ndarray]
    melt_origin_stock_mm: np.ndarray


@dataclass
class Transit:
    arrival_m3: np.ndarray
    loss_m3: np.ndarray
    stock_m3: np.ndarray


def _precipitation_weights(weather_seed) -> np.ndarray:
    """One deterministic storm sequence with a late-summer dry interval."""
    day = np.arange(DAYS)
    p = PARAMETERS
    rng = np.random.default_rng(weather_seed)
    occurrence = rng.random(DAYS) < p["ordinary_event_daily_probability"]
    phase = (day - p["wet_season_peak_day"]) * (2.0 * np.pi / DAYS)
    wet_season = 1.0 + p["wet_season_modulation"] * np.cos(phase)
    weight = (
        occurrence * wet_season * rng.gamma(p["ordinary_event_gamma_shape"], 1.0, DAYS)
    )
    weight[DRY_START_DAY:DRY_END_DAY] = 0.0
    weight[STORM_DAY - 4 : STORM_DAY + 12] = 0.0
    weight[STORM_DAY : STORM_DAY + 2] = (6.0, 3.0)
    return weight / weight.sum()


def _fraction(part: np.ndarray, total: np.ndarray) -> np.ndarray:
    """Mass fraction in a well-mixed store, zero for an empty store."""
    return np.divide(part, total, out=np.zeros_like(part), where=total > 0.0)


def simulate_water(
    mean_c: np.ndarray,
    swing_c: np.ndarray,
    precipitation_mm: np.ndarray,
    *,
    weather_seed: int = 0,
    years: int = 2,
    melt_factor: float = 1.0,
) -> WaterYear:
    """Run repeated forcing from empty stores. Retain the opening stock of every day."""
    if years < 1:
        raise ValueError("At least one year is required")
    if np.any(precipitation_mm < 0.0) or np.any(swing_c < 0.0):
        raise ValueError(
            "Annual precipitation and seasonal amplitude must be nonnegative"
        )
    if not np.isfinite(melt_factor) or melt_factor < 0.0:
        raise ValueError("Melt factor must be finite and nonnegative")
    day = np.arange(DAYS * years) % DAYS
    phase = (day - PARAMETERS["warmest_day"]) * (2.0 * np.pi / DAYS)
    temp = mean_c[None, :] + 0.5 * swing_c[None, :] * np.cos(phase[:, None])
    precip = _precipitation_weights(weather_seed)[day, None] * precipitation_mm[None, :]
    p = PARAMETERS
    rain_share = np.clip(
        (temp - p["snow_all_below_c"])
        / (p["rain_all_above_c"] - p["snow_all_below_c"]),
        0.0,
        1.0,
    )
    rainfall = precip * rain_share
    snowfall = precip - rainfall
    soil_thaw_range = p["soil_thawed_at_c"] - p["soil_frozen_at_c"]
    liquid_fraction = np.clip(
        (temp - p["soil_frozen_at_c"]) / soil_thaw_range, 0.0, 1.0
    )
    melt_potential = p["melt_mm_per_c_day"] * melt_factor * np.maximum(temp, 0.0)
    et_potential = np.maximum(
        p["et_offset_mm_per_day"] + p["et_mm_per_c_day"] * temp, 0.0
    )
    n_days, n_cells = precip.shape
    stocks = {key: np.zeros((n_days + 1, n_cells)) for key in STORES}
    melt_origin_stock = np.zeros_like(stocks["soil"])
    melt_in_soil = np.zeros(n_cells)
    melt_in_ground = np.zeros(n_cells)
    melt_at_surface = np.zeros(n_cells)
    daily = {key: np.zeros_like(precip) for key in FLUXES}
    daily.update(precipitation=precip, rain=rainfall, snowfall=snowfall)
    surface_coefficient = -np.expm1(-1.0 / p["surface_recession_days"])
    groundwater_coefficient = -np.expm1(-1.0 / p["aquifer_recession_days"])

    for i in range(n_days):
        snow = stocks["swe"][i] + snowfall[i]
        sublimation = np.minimum(snow, p["sublimation_mm_per_day"])
        snow -= sublimation
        melt = np.minimum(snow, melt_potential[i])
        stocks["swe"][i + 1] = snow - melt

        liquid = rainfall[i] + melt
        soil = stocks["soil"][i]
        thawed = liquid_fraction[i]
        frozen_limit = (
            p["warm_infiltration_limit_mm_per_day"] * p["frozen_infiltration_fraction"]
        )
        infiltration_limit = (
            frozen_limit
            + (p["warm_infiltration_limit_mm_per_day"] - frozen_limit) * thawed
        )
        infiltration = np.minimum(
            liquid, np.minimum(infiltration_limit, p["soil_capacity_mm"] - soil)
        )
        melt_infiltrated = infiltration * _fraction(melt, liquid)
        melt_in_soil += melt_infiltrated
        soil = soil + infiltration
        et = np.minimum(soil, et_potential[i])
        melt_fraction_soil = _fraction(melt_in_soil, soil)
        melt_evaporated = et * melt_fraction_soil
        soil -= et
        recharge_offer = (
            p["warm_percolation_fraction_per_day"]
            * thawed
            * np.maximum(
                soil - p["soil_field_capacity_mm"],
                0.0,
            )
        )
        groundwater = stocks["groundwater"][i]
        recharge = np.minimum(recharge_offer, p["aquifer_capacity_mm"] - groundwater)
        stocks["soil"][i + 1] = soil - recharge
        melt_recharged = recharge * melt_fraction_soil
        melt_in_soil = np.clip(
            melt_in_soil - melt_evaporated - melt_recharged, 0.0, stocks["soil"][i + 1]
        )

        groundwater = groundwater + recharge
        melt_in_ground += melt_recharged
        base = np.minimum(
            groundwater,
            groundwater * groundwater_coefficient
            + p["aquifer_minimum_drain_mm_per_day"],
        )
        melt_base = base * _fraction(melt_in_ground, groundwater)
        stocks["groundwater"][i + 1] = groundwater - base
        melt_in_ground = np.clip(
            melt_in_ground - melt_base, 0.0, stocks["groundwater"][i + 1]
        )
        surface = stocks["surface"][i] + (liquid - infiltration)
        melt_at_surface += melt - melt_infiltrated
        fast = np.minimum(
            surface,
            surface * surface_coefficient + p["surface_minimum_drain_mm_per_day"],
        )
        melt_fast = fast * _fraction(melt_at_surface, surface)
        stocks["surface"][i + 1] = surface - fast
        melt_at_surface = np.clip(
            melt_at_surface - melt_fast, 0.0, stocks["surface"][i + 1]
        )
        melt_origin_stock[i + 1] = melt_in_soil + melt_in_ground + melt_at_surface

        daily["sublimation"][i] = sublimation
        daily["melt"][i] = melt
        daily["evapotranspiration"][i] = et
        daily["recharge"][i] = recharge
        daily["baseflow"][i] = base
        daily["runoff"][i] = fast + base
        daily["melt_runoff"][i] = melt_fast + melt_base
        daily["melt_evapotranspiration"][i] = melt_evaporated

    return WaterYear(temp, daily, stocks, melt_origin_stock)


def route_to_outlet(
    runoff_m3: np.ndarray, distance_km: np.ndarray, retention: np.ndarray
) -> Transit:
    """Convolve the retained source volumes with fractional-day travel delays."""
    exported = runoff_m3 * (1.0 - retention)
    retained = runoff_m3 * retention
    travel_days = (
        distance_km
        * 1_000.0
        / (SECONDS_PER_DAY * PARAMETERS["channel_travel_speed_m_per_s"])
    )
    floor_days = travel_days.astype(np.int64)
    late_fraction = travel_days - floor_days
    arrival = np.zeros_like(runoff_m3)
    for col, delay in enumerate(floor_days):
        early_length = len(runoff_m3) - delay
        if early_length > 0:
            arrival[delay:, col] += retained[:early_length, col] * (
                1.0 - late_fraction[col]
            )
        if early_length > 1:
            arrival[delay + 1 :, col] += (
                retained[: early_length - 1, col] * late_fraction[col]
            )
    stock = np.vstack(
        (np.zeros(runoff_m3.shape[1]), np.cumsum(retained - arrival, axis=0))
    )
    np.maximum(stock, 0.0, out=stock)
    return Transit(arrival, exported, stock)


def closed_storage(
    incoming_m3: np.ndarray,
    evaporation_demand_m3: np.ndarray,
    *,
    sill_storage_m3: float | None = None,
    opening_m3: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Route a closed basin. None means it has no surveyed spillway."""
    incoming_m3 = np.asarray(incoming_m3, dtype=np.float64)
    evaporation_demand_m3 = np.asarray(evaporation_demand_m3, dtype=np.float64)
    if incoming_m3.ndim != 1 or incoming_m3.shape != evaporation_demand_m3.shape:
        raise ValueError(
            "Inflow and evaporation demand must span the same daily series"
        )
    for values in (incoming_m3, evaporation_demand_m3):
        if np.any(~np.isfinite(values)) or np.any(values < 0.0):
            raise ValueError("Closed-basin volumes must be finite and nonnegative")
    if not np.isfinite(opening_m3) or opening_m3 < 0.0:
        raise ValueError("Opening closed-basin volume must be finite and nonnegative")
    if sill_storage_m3 is not None and (
        not np.isfinite(sill_storage_m3) or sill_storage_m3 < 0.0
    ):
        raise ValueError("Closed-basin sill volume must be finite and nonnegative")
    stock = np.empty(len(incoming_m3) + 1, dtype=np.float64)
    stock[0] = opening_m3
    spill = np.empty_like(incoming_m3)
    evaporation = np.empty_like(incoming_m3)
    for day, (inflow, demand) in enumerate(
        zip(incoming_m3, evaporation_demand_m3, strict=True)
    ):
        available = stock[day] + inflow
        evaporation[day] = min(available, demand)
        retained = available - evaporation[day]
        spill[day] = (
            max(retained - sill_storage_m3, 0.0) if sill_storage_m3 is not None else 0.0
        )
        stock[day + 1] = retained - spill[day]
    return stock, spill, evaporation
