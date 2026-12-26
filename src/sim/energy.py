"""Deterministic energy simulator for mains, battery, and solar+battery nodes."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

from src.common.models import PowerSource


@dataclass
class EnergyConfig:
    power_source: PowerSource
    battery_capacity_wh: float = 50.0
    initial_battery_wh: float = 40.0
    base_power_w: float = 4.0
    cpu_power_w: float = 10.0           # Additional watts at 100% CPU
    max_solar_w: float = 18.0
    mains_charge_w: float = 25.0
    solar_period_s: float = 300.0       # Simulated diurnal cycle length
    cloud_prob: float = 0.08            # Probability of cloud transient per step
    sudden_loss_prob: float = 0.0       # Probability of sudden power loss per step
    seed: int = 42


class EnergySimulator:
    """Simulates battery level, solar generation, cloud cover, and sudden power loss."""

    def __init__(self, config: EnergyConfig) -> None:
        self.config = config
        self.rng = random.Random(config.seed)
        self.battery_wh = (
            config.battery_capacity_wh
            if config.power_source == PowerSource.MAINS
            else min(config.initial_battery_wh, config.battery_capacity_wh)
        )
        self.cloud_factor = 1.0
        self.cloud_ttl = 0
        self.alive = True
        self.temperature_c = 40.0

    def step(self, sim_time_s: float, dt_s: float, cpu_usage_pct: float) -> dict:
        """Advance energy state by dt_s seconds and return telemetry snapshot."""
        if not self.alive:
            return {
                "alive": False,
                "battery_level_pct": 0.0,
                "battery_energy_wh": 0.0,
                "power_draw_w": 0.0,
                "charging_rate_w": 0.0,
                "temperature_c": 25.0,
            }

        # Sudden power loss check (for battery/solar nodes)
        if self.config.power_source != PowerSource.MAINS and self.config.sudden_loss_prob > 0:
            if self.rng.random() < self.config.sudden_loss_prob:
                self.alive = False
                self.battery_wh = 0.0
                return {
                    "alive": False,
                    "battery_level_pct": 0.0,
                    "battery_energy_wh": 0.0,
                    "power_draw_w": 0.0,
                    "charging_rate_w": 0.0,
                    "temperature_c": 25.0,
                }

        cpu_frac = max(0.0, min(1.0, cpu_usage_pct / 100.0))
        power_draw_w = self.config.base_power_w + cpu_frac * self.config.cpu_power_w

        # Update cloud cover
        if self.cloud_ttl > 0:
            self.cloud_ttl -= 1
        elif self.rng.random() < self.config.cloud_prob:
            self.cloud_factor = self.rng.uniform(0.15, 0.55)
            self.cloud_ttl = self.rng.randint(3, 10)
        else:
            self.cloud_factor = 1.0

        # Compute charging rate
        if self.config.power_source == PowerSource.MAINS:
            charging_rate_w = self.config.mains_charge_w
        elif self.config.power_source == PowerSource.SOLAR_BATTERY:
            phase = (2.0 * math.pi * sim_time_s) / self.config.solar_period_s
            sun_intensity = max(0.0, math.sin(phase))
            charging_rate_w = self.config.max_solar_w * sun_intensity * self.cloud_factor
        else:
            charging_rate_w = 0.0

        net_w = charging_rate_w - power_draw_w
        self.battery_wh = max(
            0.0,
            min(self.config.battery_capacity_wh, self.battery_wh + net_w * (dt_s / 3600.0)),
        )

        if self.battery_wh <= 0.0 and self.config.power_source != PowerSource.MAINS:
            self.alive = False

        # Simple thermal model
        target_temp = 38.0 + 25.0 * cpu_frac + self.rng.uniform(-0.5, 0.5)
        self.temperature_c = 0.8 * self.temperature_c + 0.2 * target_temp

        pct = (
            100.0
            if self.config.power_source == PowerSource.MAINS
            else (self.battery_wh / self.config.battery_capacity_wh) * 100.0
        )

        return {
            "alive": self.alive,
            "battery_level_pct": pct,
            "battery_energy_wh": self.battery_wh,
            "power_draw_w": power_draw_w,
            "charging_rate_w": charging_rate_w,
            "temperature_c": self.temperature_c,
        }

    def peek_future_energy_wh(self, sim_time_s: float, horizon_s: float, cpu_usage_pct: float) -> float:
        """Oracle helper: deterministic expected energy after horizon_s without mutating state."""
        if not self.alive:
            return 0.0
        if self.config.power_source == PowerSource.MAINS:
            return self.config.battery_capacity_wh
        cpu_frac = max(0.0, min(1.0, cpu_usage_pct / 100.0))
        draw = self.config.base_power_w + cpu_frac * self.config.cpu_power_w
        if self.config.power_source == PowerSource.SOLAR_BATTERY:
            mid_t = sim_time_s + horizon_s * 0.5
            phase = (2.0 * math.pi * mid_t) / self.config.solar_period_s
            charge = self.config.max_solar_w * max(0.0, math.sin(phase)) * self.cloud_factor
        else:
            charge = 0.0
        return max(0.0, min(self.config.battery_capacity_wh, self.battery_wh + (charge - draw) * (horizon_s / 3600.0)))
