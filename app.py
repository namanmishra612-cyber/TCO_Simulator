"""
╔══════════════════════════════════════════════════════════════════╗
║  PACKFORA TCO ENGINE v2.0 – CFO-Grade Strategic TCO Simulator  ║
║  Make-vs-Buy · CAPEX · Monte Carlo · Capacity · Board Outputs  ║
║  Run: streamlit run app.py                                      ║
╚══════════════════════════════════════════════════════════════════╝

Modules merged:
  • models/schemas.py        → Pydantic input/output models
  • core/calculators.py      → 15+ industry-grade cost calculators
  • core/validators.py       → Input validation & outlier detection
  • core/sensitivity.py      → Tornado sensitivity engine
  • core/aggregator.py       → TCO pipeline orchestrator
  • core/capex.py            → Make-vs-Buy CAPEX & project finance
  • core/capacity.py         → Capacity economics & ramp-up
  • core/revenue.py          → Revenue, margin, breakeven model
  • core/monte_carlo.py      → 5000-run stochastic simulation
  • core/supply_chain.py     → Advanced supply chain realism
  • core/tax.py              → Tax shield, VAT, transfer pricing
  • core/strategy.py         → Scenario engine & board outputs
  • data/reference_data      → Geo salaries, resin, tariff, energy DB
  • ui/app.py                → Streamlit multi-page dashboard
"""
from __future__ import annotations

import copy
import io
import json
import math
from dataclasses import dataclass, field as dc_field
from enum import Enum
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from pydantic import BaseModel, Field, field_validator
from scipy import stats as scipy_stats


# ═══════════════════════════════════════════════════════════════════
# SECTION 1: REFERENCE DATA (Geo, Resin, Tariff, Energy, Carbon)
# ═══════════════════════════════════════════════════════════════════

REF = {
    "geo_salaries": {
        "China":     {"operator_annual_usd": 8500,  "engineer_annual_usd": 18000, "currency": "CNY", "fx_rate": 7.25},
        "India":     {"operator_annual_usd": 3200,  "engineer_annual_usd": 9500,  "currency": "INR", "fx_rate": 83.5},
        "Vietnam":   {"operator_annual_usd": 4100,  "engineer_annual_usd": 11000, "currency": "VND", "fx_rate": 24500},
        "Thailand":  {"operator_annual_usd": 5800,  "engineer_annual_usd": 14000, "currency": "THB", "fx_rate": 35.5},
        "Mexico":    {"operator_annual_usd": 7200,  "engineer_annual_usd": 16000, "currency": "MXN", "fx_rate": 17.2},
        "USA":       {"operator_annual_usd": 42000, "engineer_annual_usd": 85000, "currency": "USD", "fx_rate": 1.0},
        "Germany":   {"operator_annual_usd": 48000, "engineer_annual_usd": 72000, "currency": "EUR", "fx_rate": 0.92},
        "Poland":    {"operator_annual_usd": 15000, "engineer_annual_usd": 28000, "currency": "EUR", "fx_rate": 0.92},
        "Turkey":    {"operator_annual_usd": 6500,  "engineer_annual_usd": 14000, "currency": "USD", "fx_rate": 1.0},
        "Indonesia": {"operator_annual_usd": 3800,  "engineer_annual_usd": 10000, "currency": "USD", "fx_rate": 1.0},
    },
    "energy_rates": {
        "China": 0.08, "India": 0.09, "Vietnam": 0.07, "Thailand": 0.11,
        "Mexico": 0.12, "USA": 0.10, "Germany": 0.25, "Poland": 0.15,
        "Turkey": 0.10, "Indonesia": 0.08,
    },
    "resin_prices_usd_kg": {
        "PP": 1.25, "PE-HD": 1.35, "PE-LD": 1.40, "PET": 1.15,
        "PS": 1.30, "ABS": 2.10, "PA6": 3.20, "PC": 3.50,
        "PVC": 0.95, "PLA": 2.80,
    },
    "machine_rates_usd_hr": {
        "injection_molding_small": {"<100T": 25, "100-300T": 40, "300-500T": 60, ">500T": 90},
        "blow_molding": {"small": 30, "medium": 50, "large": 75},
        "thermoforming": {"inline": 35, "standalone": 45},
        "extrusion": {"single_screw": 40, "twin_screw": 65},
    },
    "ocean_freight_usd_cbm": {
        "China-USA_West": 85, "China-USA_East": 120, "China-EU": 95,
        "India-USA_West": 110, "India-EU": 90, "Vietnam-USA_West": 90,
        "Vietnam-EU": 100, "Mexico-USA": 45, "Intra-Asia": 50,
    },
    "tariff_rates": {
        "USA_from_China": 0.25, "USA_from_India": 0.05, "USA_from_Vietnam": 0.03,
        "USA_from_Mexico": 0.00, "EU_from_China": 0.065, "EU_from_India": 0.04,
        "domestic": 0.00,
    },
    "carbon_factors_kg_co2_per_kg": {
        "PP": 1.95, "PE-HD": 1.80, "PE-LD": 2.10, "PET": 2.75,
        "PS": 3.40, "ABS": 3.80, "PA6": 8.50, "PC": 6.20,
        "PVC": 1.90, "PLA": 0.80,
    },
    "tax_rates": {
        "China": {"corporate_tax": 0.25, "vat_gst": 0.13, "vat_credit_delay_months": 3, "investment_incentive_pct": 0.05},
        "India": {"corporate_tax": 0.2517, "vat_gst": 0.18, "vat_credit_delay_months": 4, "investment_incentive_pct": 0.10},
        "Vietnam": {"corporate_tax": 0.20, "vat_gst": 0.10, "vat_credit_delay_months": 2, "investment_incentive_pct": 0.15},
        "Thailand": {"corporate_tax": 0.20, "vat_gst": 0.07, "vat_credit_delay_months": 2, "investment_incentive_pct": 0.08},
        "Mexico": {"corporate_tax": 0.30, "vat_gst": 0.16, "vat_credit_delay_months": 3, "investment_incentive_pct": 0.03},
        "USA": {"corporate_tax": 0.21, "vat_gst": 0.0, "vat_credit_delay_months": 0, "investment_incentive_pct": 0.0},
        "Germany": {"corporate_tax": 0.2975, "vat_gst": 0.19, "vat_credit_delay_months": 2, "investment_incentive_pct": 0.02},
        "Poland": {"corporate_tax": 0.19, "vat_gst": 0.23, "vat_credit_delay_months": 2, "investment_incentive_pct": 0.10},
        "Turkey": {"corporate_tax": 0.25, "vat_gst": 0.20, "vat_credit_delay_months": 4, "investment_incentive_pct": 0.05},
        "Indonesia": {"corporate_tax": 0.22, "vat_gst": 0.11, "vat_credit_delay_months": 3, "investment_incentive_pct": 0.07},
    },
    "port_delay_risk_days": {
        "China": {"mean": 3, "std": 2}, "India": {"mean": 5, "std": 4}, "Vietnam": {"mean": 4, "std": 3},
        "Thailand": {"mean": 2, "std": 1}, "Mexico": {"mean": 3, "std": 2}, "USA": {"mean": 1, "std": 1},
        "Germany": {"mean": 1, "std": 1}, "Poland": {"mean": 2, "std": 2}, "Turkey": {"mean": 4, "std": 3},
        "Indonesia": {"mean": 4, "std": 3},
    },
    "transfer_pricing_margin": {
        "China": 0.08, "India": 0.10, "Vietnam": 0.06, "Thailand": 0.07,
        "Mexico": 0.05, "USA": 0.0, "Germany": 0.05, "Poland": 0.06,
        "Turkey": 0.07, "Indonesia": 0.07,
    },
}


# ═══════════════════════════════════════════════════════════════════
# SECTION 2: PYDANTIC SCHEMAS (Input Validation + Output Models)
# ═══════════════════════════════════════════════════════════════════

class FreightMode(str, Enum):
    OCEAN = "ocean"
    AIR = "air"
    RAIL = "rail"
    TRUCK = "truck"


class CurrencyCode(str, Enum):
    USD = "USD"; EUR = "EUR"; INR = "INR"; CNY = "CNY"
    VND = "VND"; THB = "THB"; MXN = "MXN"; GBP = "GBP"; JPY = "JPY"


class MaterialInput(BaseModel):
    resin_price_per_kg: float = Field(..., gt=0)
    usage_kg_per_unit: float = Field(..., gt=0)
    scrap_rate: float = Field(0.03, ge=0, lt=1)
    regrind_recovery_rate: float = Field(0.0, ge=0, le=1)
    regrind_quality_discount: float = Field(0.15, ge=0, le=1)
    num_components: int = Field(1, ge=1)


class MachineInput(BaseModel):
    cycle_time_sec: float = Field(..., gt=0)
    cavities: int = Field(1, ge=1)
    machine_rate_per_hr: float = Field(..., gt=0)
    setup_cost: float = Field(0, ge=0)
    batch_qty: int = Field(1000, ge=1)
    oee: float = Field(0.85, gt=0, le=1)
    downtime_pct: float = Field(0.05, ge=0, lt=1)


class LaborInput(BaseModel):
    annual_salary: float = Field(..., gt=0)
    operators_per_machine: float = Field(1.0, gt=0)
    annual_working_hours: int = Field(2080, gt=0)
    benefits_multiplier: float = Field(1.3, ge=1)
    learning_curve_factor: float = Field(1.0, ge=0.5, le=2.0)


class FreightInput(BaseModel):
    mode: FreightMode = FreightMode.OCEAN
    distance_km: float = Field(0, ge=0)
    ocean_rate_per_cbm: float = Field(0, ge=0)
    air_rate_per_kg: float = Field(0, ge=0)
    truck_rate_per_km: float = Field(0, ge=0)
    unit_volume_cbm: float = Field(0.001, gt=0)
    unit_weight_kg: float = Field(0.1, gt=0)
    fuel_surcharge_pct: float = Field(0.15, ge=0)
    insurance_pct: float = Field(0.005, ge=0)
    handling_per_unit: float = Field(0, ge=0)
    units_per_container: int = Field(10000, ge=1)
    inland_trucking_per_unit: float = Field(0, ge=0)


class TariffInput(BaseModel):
    tariff_rate: float = Field(0, ge=0, le=1)
    anti_dumping_rate: float = Field(0, ge=0, le=1)
    countervailing_rate: float = Field(0, ge=0, le=1)
    fta_discount: float = Field(0, ge=0, le=1)
    customs_brokerage_per_shipment: float = Field(150, ge=0)
    shipment_units: int = Field(10000, ge=1)


class ToolingInput(BaseModel):
    mold_cost: float = Field(0, ge=0)
    lifetime_units: int = Field(500000, ge=1)
    maintenance_cost_annual: float = Field(0, ge=0)
    qualification_cost: float = Field(0, ge=0)


class QualityInput(BaseModel):
    rejection_rate: float = Field(0.02, ge=0, lt=1)
    rework_cost_per_unit: float = Field(0, ge=0)
    warranty_cost_per_unit: float = Field(0, ge=0)
    inspection_cost_per_unit: float = Field(0, ge=0)
    compliance_cert_annual: float = Field(0, ge=0)


class RiskInput(BaseModel):
    supply_disruption_prob: float = Field(0.05, ge=0, le=1)
    supply_disruption_impact_pct: float = Field(0.10, ge=0, le=1)
    quality_escape_prob: float = Field(0.02, ge=0, le=1)
    quality_escape_impact_per_event: float = Field(10000, ge=0)
    fx_volatility_pct: float = Field(0.05, ge=0, le=1)
    political_risk_premium_pct: float = Field(0.0, ge=0, le=0.5)
    ip_risk_premium_pct: float = Field(0.0, ge=0, le=0.5)


class FXInput(BaseModel):
    local_currency: CurrencyCode = CurrencyCode.USD
    exchange_rate_to_usd: float = Field(1.0, gt=0)
    hedge_pct: float = Field(0.0, ge=0, le=1)
    hedge_premium_pct: float = Field(0.02, ge=0)


class InflationInput(BaseModel):
    material_escalation_pct: float = Field(0.03, ge=-0.5, le=0.5)
    labor_escalation_pct: float = Field(0.04, ge=-0.5, le=0.5)
    energy_escalation_pct: float = Field(0.03, ge=-0.5, le=0.5)
    freight_escalation_pct: float = Field(0.02, ge=-0.5, le=0.5)


class CarbonInput(BaseModel):
    co2_per_unit_kg: float = Field(0, ge=0)
    carbon_price_per_ton: float = Field(0, ge=0)
    cbam_applicable: bool = Field(False)


class EnergyInput(BaseModel):
    kwh_per_cycle: float = Field(0, ge=0)
    power_rate_per_kwh: float = Field(0.10, gt=0)
    compressor_factor: float = Field(1.15, ge=1)
    renewable_pct: float = Field(0.0, ge=0, le=1)


class InventoryInput(BaseModel):
    safety_stock_weeks: float = Field(4, ge=0)
    transit_time_weeks: float = Field(4, ge=0)
    carrying_rate_annual: float = Field(0.25, ge=0, le=1)
    moq_units: int = Field(1, ge=1)
    order_frequency_per_year: int = Field(12, ge=1)


class OverheadInput(BaseModel):
    factory_overhead_pct: float = Field(0.15, ge=0, le=2)
    sga_pct: float = Field(0.08, ge=0, le=1)
    supplier_management_annual: float = Field(5000, ge=0)


class FinancialInput(BaseModel):
    wacc: float = Field(0.10, gt=0, le=1)
    working_capital_days: int = Field(60, ge=0)
    payment_terms_days: int = Field(30, ge=0)


class SupplierInput(BaseModel):
    supplier_name: str
    country: str
    material: MaterialInput
    machine: MachineInput
    labor: LaborInput
    freight: FreightInput
    tariff: TariffInput
    tooling: ToolingInput
    quality: QualityInput
    risk: RiskInput
    fx: FXInput
    energy: EnergyInput
    inventory: InventoryInput
    overhead: OverheadInput
    capacity_utilization: float = Field(0.80, gt=0, le=1)


class ProjectInput(BaseModel):
    project_name: str = Field(..., min_length=1)
    product_name: str = Field(..., min_length=1)
    volume_per_year: int = Field(..., gt=0)
    project_years: int = Field(5, ge=1, le=30)
    suppliers: list[SupplierInput] = Field(..., min_length=1)
    inflation: InflationInput = InflationInput()
    carbon: CarbonInput = CarbonInput()
    financial: FinancialInput = FinancialInput()


# ── Output Models ──

class CostLineItem(BaseModel):
    category: str
    subcategory: str
    annual_cost: float
    per_unit_cost: float
    pct_of_total: float
    formula_log: str


class SupplierTCOResult(BaseModel):
    supplier_name: str
    country: str
    currency: str
    tco_per_unit_usd: float
    annual_tco_usd: float
    npv_tco_usd: float
    cost_tree: list[CostLineItem]
    warnings: list[str]
    formula_log: list[str]


class SensitivityItem(BaseModel):
    parameter: str
    base_value: float
    low_value: float
    high_value: float
    tco_at_low: float
    tco_at_high: float
    swing: float


class ProjectTCOResult(BaseModel):
    project_name: str
    product_name: str
    volume_per_year: int
    project_years: int
    suppliers: list[SupplierTCOResult]
    sensitivity: list[SensitivityItem]
    recommended_supplier: str
    total_savings_vs_worst: float


# ── CAPEX / Make-vs-Buy Schemas ──

class CapexInput(BaseModel):
    land_cost: float = Field(0, ge=0, description="Land acquisition cost")
    building_cost: float = Field(0, ge=0, description="Building construction / lease buyout")
    machinery_cost: float = Field(0, ge=0, description="Base machinery purchase cost")
    installation_pct: float = Field(0.10, ge=0, le=1, description="Installation as % of machinery")
    engineering_pct: float = Field(0.05, ge=0, le=1, description="Engineering as % of machinery")
    contingency_pct: float = Field(0.10, ge=0, le=1, description="Contingency as % of machinery")
    pre_operative_expenses: float = Field(0, ge=0, description="Pre-operative / startup costs")
    initial_working_capital: float = Field(0, ge=0)
    project_life_years: int = Field(10, ge=1, le=50)
    debt_pct: float = Field(0.60, ge=0, le=1, description="Debt ratio of total capex")
    interest_rate: float = Field(0.08, gt=0, le=0.5)
    debt_tenure_years: int = Field(7, ge=1, le=30)
    corporate_tax_rate: float = Field(0.25, ge=0, le=0.6)
    salvage_value_pct: float = Field(0.10, ge=0, le=1)
    country: str = Field("India")


class CapexResult(BaseModel):
    total_capex: float
    installed_machinery: float
    depreciable_base: float
    annual_depreciation: float
    annual_cashflow_table: list[dict]
    equity_irr: float
    project_irr: float
    payback_period_years: float
    npv_at_wacc: float
    dscr_avg: float
    levelized_mfg_cost_per_unit: float


class CapacityInput(BaseModel):
    max_capacity_units_per_year: int = Field(1_500_000, ge=1)
    ramp_year1_pct: float = Field(0.60, ge=0.1, le=1)
    ramp_year2_pct: float = Field(0.80, ge=0.1, le=1)
    ramp_year3_pct: float = Field(1.0, ge=0.1, le=1)
    num_shifts: int = Field(2, ge=1, le=3)
    hours_per_shift: float = Field(8.0, gt=0, le=12)
    days_per_year: int = Field(300, ge=200, le=365)
    overtime_premium_pct: float = Field(0.50, ge=0, le=2)
    overtime_threshold_pct: float = Field(0.85, ge=0.5, le=1)
    idle_cost_per_hour: float = Field(50.0, ge=0)


class CapacityResult(BaseModel):
    yearly_utilization: list[dict]
    bottleneck_year: Optional[int]
    idle_cost_total: float
    overtime_cost_total: float
    effective_unit_cost_uplift: list[dict]


class RevenueInput(BaseModel):
    selling_price_per_unit: float = Field(..., gt=0)
    price_erosion_pct: float = Field(0.02, ge=0, le=0.5)
    demand_growth_pct: float = Field(0.05, ge=-0.5, le=2)
    fixed_selling_expenses: float = Field(0, ge=0)
    variable_selling_pct: float = Field(0.03, ge=0, le=1)


class RevenueResult(BaseModel):
    yearly_pnl: list[dict]
    breakeven_volume: int
    avg_contribution_margin: float
    avg_ebitda_margin: float
    cumulative_cashflow: list[float]


class MonteCarloConfig(BaseModel):
    num_simulations: int = Field(5000, ge=100, le=50000)
    resin_price_cv: float = Field(0.15, ge=0, le=1, description="CoV for lognormal resin")
    fx_rate_std_pct: float = Field(0.10, ge=0, le=1, description="Std as % of mean for normal FX")
    demand_min_pct: float = Field(0.70, ge=0.1, le=1, description="Triangular demand min as % of base")
    demand_mode_pct: float = Field(1.0, ge=0.5, le=2)
    demand_max_pct: float = Field(1.30, ge=1, le=3, description="Triangular demand max as % of base")
    freight_min_pct: float = Field(0.80, ge=0.1, le=1, description="Uniform freight min as % of base")
    freight_max_pct: float = Field(1.40, ge=1, le=3, description="Uniform freight max as % of base")
    scrap_alpha: float = Field(2.0, gt=0, description="Beta distribution alpha for scrap")
    scrap_beta: float = Field(50.0, gt=0, description="Beta distribution beta for scrap")


class MonteCarloResult(BaseModel):
    supplier_name: str
    tco_p10: float
    tco_p50: float
    tco_p90: float
    tco_mean: float
    tco_std: float
    risk_adjusted_npv: float
    prob_cheapest: float
    histogram_data: list[float]


class SupplyChainInput(BaseModel):
    moq_penalty_pct: float = Field(0.0, ge=0, le=1, description="Cost uplift from MOQ mismatch")
    dual_source_premium_pct: float = Field(0.0, ge=0, le=0.3, description="Premium for dual-sourcing")
    port_delay_cost_per_day: float = Field(500, ge=0, description="Cost per day of port delay")
    service_level_target: float = Field(0.95, ge=0.5, le=0.999)
    stockout_penalty_per_unit: float = Field(0.50, ge=0)
    lead_time_variability_weeks: float = Field(1.0, ge=0)
    freight_volatility_pct: float = Field(0.10, ge=0, le=1)


class TaxAccountingInput(BaseModel):
    depreciation_method: str = Field("straight_line", description="straight_line or wdv")
    wdv_rate: float = Field(0.15, ge=0, le=0.5, description="Written Down Value rate if WDV")
    import_vat_gst_rate: float = Field(0.0, ge=0, le=0.5)
    vat_credit_delay_months: int = Field(0, ge=0, le=24)
    transfer_pricing_margin: float = Field(0.0, ge=0, le=0.5)
    customs_valuation_uplift_pct: float = Field(0.0, ge=0, le=0.3)
    local_subsidy_annual: float = Field(0, ge=0)
    sez_tax_holiday_years: int = Field(0, ge=0, le=20)


class StrategyScenario(BaseModel):
    scenario_name: str
    description: str = ""
    supplier_overrides: dict = Field(default_factory=dict)
    capex_input: Optional[CapexInput] = None
    capacity_input: Optional[CapacityInput] = None
    revenue_input: Optional[RevenueInput] = None
    is_make: bool = Field(False, description="True = in-house, False = outsource")


# ═══════════════════════════════════════════════════════════════════
# SECTION 3: COST CALCULATORS (Industry-Grade Formulas)
# ═══════════════════════════════════════════════════════════════════

LogEntry = str
CalcResult = Tuple[float, float, list[LogEntry]]  # (annual, per_unit, logs)


class MaterialCostCalc:
    """Material = usage_kg / (1 - scrap_rate) × resin_price – regrind credit.
    Division by (1-scrap) is industry-correct: gross material needed to yield 1 net unit."""

    @staticmethod
    def calculate(mat: MaterialInput, volume: int) -> CalcResult:
        logs: list[str] = []
        gross_kg = mat.usage_kg_per_unit / (1 - mat.scrap_rate)
        logs.append(f"gross_kg/unit = {mat.usage_kg_per_unit} / (1 - {mat.scrap_rate}) = {gross_kg:.6f}")

        scrap_kg = gross_kg - mat.usage_kg_per_unit
        regrind_credit = (
            scrap_kg * mat.regrind_recovery_rate * mat.resin_price_per_kg * (1 - mat.regrind_quality_discount)
        )
        logs.append(f"regrind_credit/unit = {regrind_credit:.4f}")

        material_per_unit = (gross_kg * mat.resin_price_per_kg - regrind_credit) * mat.num_components
        logs.append(f"material/unit = {material_per_unit:.4f}")

        annual = material_per_unit * volume
        logs.append(f"annual_material = {annual:.2f}")
        return annual, material_per_unit, logs


class ConversionCostCalc:
    """Machine cost = (cycle_sec/3600 × rate) / (cavities × OEE × (1-downtime)) + setup/batch."""

    @staticmethod
    def calculate(mch: MachineInput, volume: int) -> CalcResult:
        logs: list[str] = []
        effective_oee = mch.oee * (1 - mch.downtime_pct)
        logs.append(f"effective_oee = {effective_oee:.4f}")

        machine_per_unit = (mch.cycle_time_sec / 3600 * mch.machine_rate_per_hr) / (mch.cavities * effective_oee)
        setup_per_unit = mch.setup_cost / mch.batch_qty
        total_per_unit = machine_per_unit + setup_per_unit
        logs.append(f"machine/unit={machine_per_unit:.4f} + setup/unit={setup_per_unit:.4f} = {total_per_unit:.4f}")

        annual = total_per_unit * volume
        return annual, total_per_unit, logs


class LaborCostCalc:
    """Labor = (annual_salary × benefits × operators × learning) / annual_output.
    Geo DB salaries are annual – never divide by 12."""

    @staticmethod
    def calculate(lab: LaborInput, mch: MachineInput, volume: int) -> CalcResult:
        logs: list[str] = []
        effective_oee = mch.oee * (1 - mch.downtime_pct)
        parts_per_hr = (3600 / mch.cycle_time_sec) * mch.cavities * effective_oee
        annual_output = parts_per_hr * lab.annual_working_hours
        logs.append(f"parts/hr={parts_per_hr:.2f}, annual_output/machine={annual_output:.0f}")

        loaded_salary = lab.annual_salary * lab.benefits_multiplier * lab.operators_per_machine * lab.learning_curve_factor
        labor_per_unit = loaded_salary / annual_output
        logs.append(f"loaded_salary={loaded_salary:.2f}, labor/unit={labor_per_unit:.4f}")

        annual = labor_per_unit * volume
        return annual, labor_per_unit, logs


class FreightCostCalc:
    """Freight = base + fuel_surcharge + insurance + handling + inland.
    Volume weight considered via max(actual, dimensional)."""

    @staticmethod
    def calculate(frt: FreightInput, unit_value: float, volume: int) -> CalcResult:
        logs: list[str] = []
        if frt.mode == FreightMode.OCEAN:
            base_per_unit = frt.ocean_rate_per_cbm * frt.unit_volume_cbm
            logs.append(f"ocean base/unit = {base_per_unit:.4f}")
        elif frt.mode == FreightMode.AIR:
            vol_weight = frt.unit_volume_cbm * 166.67
            chargeable = max(frt.unit_weight_kg, vol_weight)
            base_per_unit = chargeable * frt.air_rate_per_kg
            logs.append(f"air: chargeable={chargeable:.3f}kg, base/unit={base_per_unit:.4f}")
        elif frt.mode == FreightMode.TRUCK:
            base_per_unit = (frt.truck_rate_per_km * frt.distance_km) / max(frt.units_per_container, 1)
            logs.append(f"truck base/unit = {base_per_unit:.4f}")
        else:
            base_per_unit = (frt.truck_rate_per_km * 0.7 * frt.distance_km) / max(frt.units_per_container, 1)
            logs.append(f"rail base/unit = {base_per_unit:.4f}")

        fuel = base_per_unit * frt.fuel_surcharge_pct
        insurance = unit_value * frt.insurance_pct
        total_per_unit = base_per_unit + fuel + insurance + frt.handling_per_unit + frt.inland_trucking_per_unit
        logs.append(f"freight/unit = {total_per_unit:.4f}")

        annual = total_per_unit * volume
        return annual, total_per_unit, logs


class DutyCostCalc:
    """Duty = CIF × (tariff + AD + CVD) × (1 - FTA_discount) + brokerage."""

    @staticmethod
    def calculate(tar: TariffInput, cif_per_unit: float, volume: int) -> CalcResult:
        logs: list[str] = []
        combined = (tar.tariff_rate + tar.anti_dumping_rate + tar.countervailing_rate) * (1 - tar.fta_discount)
        duty_per_unit = cif_per_unit * combined
        brokerage_per_unit = tar.customs_brokerage_per_shipment / tar.shipment_units
        total_per_unit = duty_per_unit + brokerage_per_unit
        logs.append(f"duty_rate={combined:.4f}, duty/unit={duty_per_unit:.4f}, broker/unit={brokerage_per_unit:.4f}")

        annual = total_per_unit * volume
        return annual, total_per_unit, logs


class ToolingCostCalc:
    """Tooling/unit = (mold + qualification) / lifetime + maintenance / annual_volume."""

    @staticmethod
    def calculate(tool: ToolingInput, volume: int) -> CalcResult:
        logs: list[str] = []
        amort = (tool.mold_cost + tool.qualification_cost) / tool.lifetime_units
        maint = tool.maintenance_cost_annual / volume if volume > 0 else 0
        total = amort + maint
        logs.append(f"tooling/unit = amort {amort:.6f} + maint {maint:.6f} = {total:.6f}")

        return total * volume, total, logs


class QualityCostCalc:
    """Quality = rejection_rate × mfg_cost + rework + warranty + inspection + compliance."""

    @staticmethod
    def calculate(qual: QualityInput, unit_mfg_cost: float, volume: int) -> CalcResult:
        logs: list[str] = []
        rejection = qual.rejection_rate * unit_mfg_cost
        rework = qual.rejection_rate * 0.5 * qual.rework_cost_per_unit
        compliance = qual.compliance_cert_annual / volume if volume > 0 else 0
        total = rejection + rework + qual.warranty_cost_per_unit + qual.inspection_cost_per_unit + compliance
        logs.append(f"quality/unit = rej {rejection:.4f} + rework {rework:.4f} + warranty + inspect + compliance = {total:.4f}")

        return total * volume, total, logs


class EnergyCostCalc:
    """Energy/unit = (kWh × compressor_factor × rate) / cavities."""

    @staticmethod
    def calculate(eng: EnergyInput, mch: MachineInput, volume: int) -> CalcResult:
        logs: list[str] = []
        energy_per_cycle = eng.kwh_per_cycle * eng.compressor_factor * eng.power_rate_per_kwh
        energy_per_unit = energy_per_cycle / mch.cavities
        logs.append(f"energy/unit = ({eng.kwh_per_cycle}×{eng.compressor_factor}×{eng.power_rate_per_kwh}) / {mch.cavities} = {energy_per_unit:.6f}")

        return energy_per_unit * volume, energy_per_unit, logs


class InventoryCostCalc:
    """Carrying = avg_inventory_value × carrying_rate.
    Avg inventory = (pipeline + safety + cycle_stock) × unit_cost."""

    @staticmethod
    def calculate(inv: InventoryInput, unit_cost: float, volume: int) -> CalcResult:
        logs: list[str] = []
        weekly_demand = volume / 52
        pipeline = weekly_demand * inv.transit_time_weeks
        safety = weekly_demand * inv.safety_stock_weeks
        order_qty = volume / inv.order_frequency_per_year
        effective_order = max(order_qty, inv.moq_units)
        cycle_stock = effective_order / 2

        avg_inv_value = (pipeline + safety + cycle_stock) * unit_cost
        carrying_annual = avg_inv_value * inv.carrying_rate_annual
        carrying_per_unit = carrying_annual / volume if volume > 0 else 0
        logs.append(f"avg_inv_val={avg_inv_value:.2f}, carrying={carrying_annual:.2f}, /unit={carrying_per_unit:.4f}")

        return carrying_annual, carrying_per_unit, logs


class OverheadCostCalc:
    """Overhead = factory_OH × conversion + SG&A × mfg_cost + supplier_mgmt / volume."""

    @staticmethod
    def calculate(ovh: OverheadInput, conversion_per_unit: float, mfg_per_unit: float, volume: int) -> CalcResult:
        logs: list[str] = []
        factory_oh = conversion_per_unit * ovh.factory_overhead_pct
        sga = mfg_per_unit * ovh.sga_pct
        sup_mgmt = ovh.supplier_management_annual / volume if volume > 0 else 0
        total = factory_oh + sga + sup_mgmt
        logs.append(f"overhead/unit = factory {factory_oh:.4f} + sga {sga:.4f} + mgmt {sup_mgmt:.6f} = {total:.4f}")

        return total * volume, total, logs


class CarbonCostCalc:
    """Carbon/unit = CO2_kg × price_per_ton / 1000. CBAM adds 10%."""

    @staticmethod
    def calculate(carb: CarbonInput, volume: int) -> CalcResult:
        logs: list[str] = []
        carbon_per_unit = carb.co2_per_unit_kg * carb.carbon_price_per_ton / 1000
        if carb.cbam_applicable:
            carbon_per_unit *= 1.10
            logs.append("CBAM 10% premium applied")
        logs.append(f"carbon/unit = {carbon_per_unit:.4f}")

        return carbon_per_unit * volume, carbon_per_unit, logs


class RiskCostCalc:
    """Risk = Σ(probability × impact) for supply, quality, FX, political, IP."""

    @staticmethod
    def calculate(risk: RiskInput, annual_spend: float, volume: int) -> CalcResult:
        logs: list[str] = []
        supply = risk.supply_disruption_prob * risk.supply_disruption_impact_pct * annual_spend
        quality = risk.quality_escape_prob * risk.quality_escape_impact_per_event
        fx = risk.fx_volatility_pct * annual_spend * 0.5
        political = risk.political_risk_premium_pct * annual_spend
        ip = risk.ip_risk_premium_pct * annual_spend
        total_annual = supply + quality + fx + political + ip
        total_per_unit = total_annual / volume if volume > 0 else 0
        logs.append(f"risk/unit={total_per_unit:.4f} (supply={supply:.0f}, qual={quality:.0f}, fx={fx:.0f}, pol={political:.0f}, ip={ip:.0f})")

        return total_annual, total_per_unit, logs


class WorkingCapitalCalc:
    """WC cost = max(wc_days - payment_days, 0) / 365 × annual_spend × WACC."""

    @staticmethod
    def calculate(fin: FinancialInput, annual_spend: float, volume: int) -> CalcResult:
        logs: list[str] = []
        net_days = max(fin.working_capital_days - fin.payment_terms_days, 0)
        wc_investment = (net_days / 365) * annual_spend
        wc_cost = wc_investment * fin.wacc
        per_unit = wc_cost / volume if volume > 0 else 0
        logs.append(f"wc: net_days={net_days}, investment={wc_investment:.2f}, cost={wc_cost:.2f}, /unit={per_unit:.4f}")

        return wc_cost, per_unit, logs


class FXConverter:
    """Convert local currency to USD, add hedging cost."""

    @staticmethod
    def to_usd(local_amount: float, fx: FXInput) -> tuple[float, float, list[str]]:
        logs: list[str] = []
        usd = local_amount / fx.exchange_rate_to_usd
        hedge_cost = usd * fx.hedge_pct * fx.hedge_premium_pct
        logs.append(f"fx: {local_amount:.2f} / {fx.exchange_rate_to_usd} = {usd:.2f} USD, hedge={hedge_cost:.2f}")
        return usd + hedge_cost, hedge_cost, logs


class NPVCalculator:
    """NPV = Σ [annual_tco × (1+escalation)^t / (1+wacc)^t] for t=1..N."""

    @staticmethod
    def calculate(annual_tco: float, years: int, wacc: float, avg_escalation: float) -> tuple[float, list[str]]:
        logs: list[str] = []
        npv = 0.0
        for t in range(1, years + 1):
            escalated = annual_tco * ((1 + avg_escalation) ** t)
            discounted = escalated / ((1 + wacc) ** t)
            npv += discounted
            logs.append(f"Year {t}: escalated={escalated:.2f}, discounted={discounted:.2f}, cum_npv={npv:.2f}")
        return npv, logs


# ═══════════════════════════════════════════════════════════════════
# SECTION 3b: CAPEX / MAKE-VS-BUY ENGINE
# ═══════════════════════════════════════════════════════════════════

class CapexEngine:
    """Full Make-vs-Buy project finance model with IRR, payback, DSCR."""

    @staticmethod
    def calculate(capex_in: CapexInput, annual_revenue: float, annual_opex: float,
                  volume: int, wacc: float) -> CapexResult:
        installed_machinery = capex_in.machinery_cost * (
            1 + capex_in.installation_pct + capex_in.engineering_pct + capex_in.contingency_pct
        )
        total_capex = (
            capex_in.land_cost + capex_in.building_cost + installed_machinery + capex_in.pre_operative_expenses
        )
        depreciable_base = total_capex - capex_in.land_cost
        life = capex_in.project_life_years
        annual_dep = depreciable_base / life if life > 0 else 0

        debt_amount = total_capex * capex_in.debt_pct
        equity_amount = total_capex - debt_amount
        tenure = min(capex_in.debt_tenure_years, life)
        annual_principal = debt_amount / tenure if tenure > 0 else 0
        tax_rate = capex_in.corporate_tax_rate

        # Check for subsidy / SEZ holiday
        tax_info = REF["tax_rates"].get(capex_in.country, {})
        investment_incentive = tax_info.get("investment_incentive_pct", 0)
        effective_capex = total_capex * (1 - investment_incentive)

        salvage = total_capex * capex_in.salvage_value_pct

        cashflow_table: list[dict] = []
        project_cf: list[float] = [-effective_capex - capex_in.initial_working_capital]
        equity_cf: list[float] = [-(equity_amount + capex_in.initial_working_capital)]
        cumulative_cf = -effective_capex - capex_in.initial_working_capital
        payback_year = float(life)
        total_dscr_terms: list[float] = []

        for yr in range(1, life + 1):
            ebitda = annual_revenue - annual_opex
            interest = max(0, (debt_amount - annual_principal * max(0, yr - 1))) * capex_in.interest_rate
            dep_for_yr = annual_dep if yr <= life else 0
            ebt = ebitda - dep_for_yr - interest
            tax = max(0, ebt * tax_rate)
            dep_shield = dep_for_yr * tax_rate
            pat = ebt - tax
            free_cf = pat + dep_for_yr  # Add back depreciation
            debt_service = (annual_principal + interest) if yr <= tenure else 0
            cf_after_debt = free_cf - (annual_principal if yr <= tenure else 0)

            # Terminal year: add salvage + WC recovery
            terminal_inflow = 0.0
            if yr == life:
                terminal_inflow = salvage + capex_in.initial_working_capital

            project_cf.append(free_cf + terminal_inflow)
            equity_cf.append(cf_after_debt + terminal_inflow)

            dscr = (ebitda) / debt_service if debt_service > 0 else 99.0
            total_dscr_terms.append(dscr)

            cumulative_cf += free_cf
            if cumulative_cf >= 0 and payback_year == float(life):
                prev_cum = cumulative_cf - free_cf
                payback_year = yr - 1 + (-prev_cum / free_cf) if free_cf != 0 else float(yr)

            cashflow_table.append({
                "year": yr, "revenue": round(annual_revenue, 2), "opex": round(annual_opex, 2),
                "ebitda": round(ebitda, 2), "depreciation": round(dep_for_yr, 2),
                "interest": round(interest, 2), "ebt": round(ebt, 2), "tax": round(tax, 2),
                "pat": round(pat, 2), "free_cashflow": round(free_cf, 2),
                "debt_service": round(debt_service, 2), "dscr": round(dscr, 2),
                "dep_tax_shield": round(dep_shield, 2),
                "cumulative_cf": round(cumulative_cf, 2),
            })

        # IRR calculations
        project_irr = CapexEngine._irr(project_cf)
        equity_irr = CapexEngine._irr(equity_cf)
        npv_at_wacc = CapexEngine._npv(project_cf, wacc)
        avg_dscr = float(np.mean(total_dscr_terms)) if total_dscr_terms else 0

        # Levelized manufacturing cost: total lifetime opex + annualized capex / total lifetime units
        total_opex_npv = sum(annual_opex / (1 + wacc) ** t for t in range(1, life + 1))
        total_units_npv = sum(volume / (1 + wacc) ** t for t in range(1, life + 1))
        levelized = (effective_capex + total_opex_npv) / total_units_npv if total_units_npv > 0 else 0

        return CapexResult(
            total_capex=round(total_capex, 2), installed_machinery=round(installed_machinery, 2),
            depreciable_base=round(depreciable_base, 2), annual_depreciation=round(annual_dep, 2),
            annual_cashflow_table=cashflow_table, equity_irr=round(equity_irr, 4),
            project_irr=round(project_irr, 4), payback_period_years=round(payback_year, 2),
            npv_at_wacc=round(npv_at_wacc, 2), dscr_avg=round(avg_dscr, 2),
            levelized_mfg_cost_per_unit=round(levelized, 6),
        )

    @staticmethod
    def _irr(cashflows: list[float], guess: float = 0.10) -> float:
        """Newton-Raphson IRR solver."""
        rate = guess
        for _ in range(200):
            npv_val = sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows))
            d_npv = sum(-t * cf / (1 + rate) ** (t + 1) for t, cf in enumerate(cashflows))
            if abs(d_npv) < 1e-12:
                break
            rate -= npv_val / d_npv
            if abs(npv_val) < 1e-6:
                break
        return rate

    @staticmethod
    def _npv(cashflows: list[float], rate: float) -> float:
        return sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows))


# ═══════════════════════════════════════════════════════════════════
# SECTION 3c: CAPACITY ECONOMICS ENGINE
# ═══════════════════════════════════════════════════════════════════

class CapacityEngine:
    """Ramp-up, idle cost, overtime, bottleneck detection."""

    @staticmethod
    def calculate(cap: CapacityInput, demand_per_year: int, project_years: int,
                  base_unit_cost: float, demand_growth_pct: float = 0.0) -> CapacityResult:
        yearly: list[dict] = []
        uplift: list[dict] = []
        total_idle = 0.0
        total_overtime = 0.0
        bottleneck_yr: Optional[int] = None

        available_hours = cap.num_shifts * cap.hours_per_shift * cap.days_per_year
        max_cap = cap.max_capacity_units_per_year

        for yr in range(1, project_years + 1):
            demand = int(demand_per_year * ((1 + demand_growth_pct) ** (yr - 1)))

            # Ramp curve
            if yr == 1:
                effective_cap = int(max_cap * cap.ramp_year1_pct)
            elif yr == 2:
                effective_cap = int(max_cap * cap.ramp_year2_pct)
            else:
                effective_cap = int(max_cap * cap.ramp_year3_pct)

            actual_production = min(demand, effective_cap)
            utilization = actual_production / effective_cap if effective_cap > 0 else 0

            # Idle cost: unused capacity × idle rate
            idle_hours = available_hours * max(0, 1 - utilization)
            idle_cost = idle_hours * cap.idle_cost_per_hour
            total_idle += idle_cost

            # Overtime: production above threshold needs premium
            overtime_cost = 0.0
            overtime_units = 0
            if utilization > cap.overtime_threshold_pct and actual_production > 0:
                regular_cap = int(effective_cap * cap.overtime_threshold_pct)
                overtime_units = actual_production - regular_cap
                overtime_cost = overtime_units * base_unit_cost * cap.overtime_premium_pct
                total_overtime += overtime_cost

            # Bottleneck: demand exceeds capacity
            unmet = max(0, demand - effective_cap)
            if unmet > 0 and bottleneck_yr is None:
                bottleneck_yr = yr

            # Unit cost uplift from under-utilization
            unit_cost_factor = 1.0 / utilization if utilization > 0 else 999
            cost_uplift_per_unit = base_unit_cost * (unit_cost_factor - 1)

            yearly.append({
                "year": yr, "demand": demand, "effective_capacity": effective_cap,
                "actual_production": actual_production, "utilization_pct": round(utilization * 100, 1),
                "idle_cost": round(idle_cost, 2), "overtime_cost": round(overtime_cost, 2),
                "overtime_units": overtime_units, "unmet_demand": unmet,
            })
            uplift.append({
                "year": yr, "utilization_pct": round(utilization * 100, 1),
                "unit_cost_uplift": round(cost_uplift_per_unit, 6),
                "effective_unit_cost": round(base_unit_cost + cost_uplift_per_unit, 6),
            })

        return CapacityResult(
            yearly_utilization=yearly, bottleneck_year=bottleneck_yr,
            idle_cost_total=round(total_idle, 2), overtime_cost_total=round(total_overtime, 2),
            effective_unit_cost_uplift=uplift,
        )


# ═══════════════════════════════════════════════════════════════════
# SECTION 3d: REVENUE & PROFIT MODEL
# ═══════════════════════════════════════════════════════════════════

class RevenueEngine:
    """P&L projection with contribution margin, EBITDA, breakeven."""

    @staticmethod
    def calculate(rev: RevenueInput, base_volume: int, tco_per_unit: float,
                  fixed_costs_annual: float, project_years: int,
                  capex_dep_annual: float = 0, interest_annual: float = 0,
                  tax_rate: float = 0.25) -> RevenueResult:
        yearly_pnl: list[dict] = []
        cumulative_cf: list[float] = []
        cum = 0.0

        total_cm = 0.0
        total_ebitda = 0.0
        total_rev = 0.0

        for yr in range(1, project_years + 1):
            volume = int(base_volume * ((1 + rev.demand_growth_pct) ** (yr - 1)))
            price = rev.selling_price_per_unit * ((1 - rev.price_erosion_pct) ** (yr - 1))
            revenue = price * volume
            cogs = tco_per_unit * volume
            gross_profit = revenue - cogs
            variable_selling = revenue * rev.variable_selling_pct
            contribution = gross_profit - variable_selling
            contribution_margin = contribution / revenue if revenue > 0 else 0

            ebitda = contribution - rev.fixed_selling_expenses - fixed_costs_annual
            ebitda_margin = ebitda / revenue if revenue > 0 else 0
            ebit = ebitda - capex_dep_annual
            ebt = ebit - interest_annual
            tax = max(0, ebt * tax_rate)
            net_profit = ebt - tax

            cum += net_profit + capex_dep_annual  # Cashflow proxy
            cumulative_cf.append(round(cum, 2))

            total_cm += contribution_margin
            total_ebitda += ebitda_margin
            total_rev += revenue

            yearly_pnl.append({
                "year": yr, "volume": volume, "price": round(price, 4),
                "revenue": round(revenue, 2), "cogs": round(cogs, 2),
                "gross_profit": round(gross_profit, 2),
                "contribution": round(contribution, 2),
                "contribution_margin_pct": round(contribution_margin * 100, 2),
                "ebitda": round(ebitda, 2), "ebitda_margin_pct": round(ebitda_margin * 100, 2),
                "ebit": round(ebit, 2), "ebt": round(ebt, 2),
                "tax": round(tax, 2), "net_profit": round(net_profit, 2),
            })

        # Breakeven volume: fixed / (price - variable_per_unit)
        price_yr1 = rev.selling_price_per_unit
        var_per_unit = tco_per_unit + price_yr1 * rev.variable_selling_pct
        cm_per_unit = price_yr1 - var_per_unit
        total_fixed = rev.fixed_selling_expenses + fixed_costs_annual + capex_dep_annual
        breakeven_vol = int(total_fixed / cm_per_unit) if cm_per_unit > 0 else 999999999

        return RevenueResult(
            yearly_pnl=yearly_pnl, breakeven_volume=breakeven_vol,
            avg_contribution_margin=round(total_cm / project_years * 100, 2) if project_years > 0 else 0,
            avg_ebitda_margin=round(total_ebitda / project_years * 100, 2) if project_years > 0 else 0,
            cumulative_cashflow=cumulative_cf,
        )


# ═══════════════════════════════════════════════════════════════════
# SECTION 3e: MONTE CARLO SIMULATION ENGINE
# ═══════════════════════════════════════════════════════════════════

class MonteCarloEngine:
    """5000-run stochastic TCO simulation with parametric distributions."""

    @staticmethod
    def run_simulation(
        suppliers: list[SupplierInput], project: ProjectInput,
        config: MonteCarloConfig = MonteCarloConfig()
    ) -> list[MonteCarloResult]:
        n = config.num_simulations
        results: list[MonteCarloResult] = []
        all_tco_arrays: list[np.ndarray] = []

        for sup in suppliers:
            tco_samples = np.zeros(n, dtype=np.float64)
            base_resin = sup.material.resin_price_per_kg
            base_fx = sup.fx.exchange_rate_to_usd
            base_volume = project.volume_per_year
            base_ocean = sup.freight.ocean_rate_per_cbm
            base_scrap = sup.material.scrap_rate

            # Pre-generate random variates (vectorized)
            sigma_resin = np.sqrt(np.log(1 + config.resin_price_cv ** 2))
            mu_resin = np.log(base_resin) - sigma_resin ** 2 / 2
            resin_samples = np.random.lognormal(mu_resin, sigma_resin, n)

            fx_samples = np.random.normal(base_fx, base_fx * config.fx_rate_std_pct, n)
            fx_samples = np.maximum(fx_samples, base_fx * 0.3)  # Floor

            demand_samples = np.random.triangular(
                base_volume * config.demand_min_pct,
                base_volume * config.demand_mode_pct,
                base_volume * config.demand_max_pct, n
            ).astype(int)
            demand_samples = np.maximum(demand_samples, 1)

            freight_samples = np.random.uniform(
                base_ocean * config.freight_min_pct,
                base_ocean * config.freight_max_pct, n
            )

            scrap_samples = np.random.beta(config.scrap_alpha, config.scrap_beta, n)
            scrap_samples = np.clip(scrap_samples, 0.001, 0.50)

            for i in range(n):
                sim_sup = copy.deepcopy(sup)
                sim_proj = copy.deepcopy(project)

                sim_sup.material.resin_price_per_kg = float(resin_samples[i])
                sim_sup.fx.exchange_rate_to_usd = float(fx_samples[i])
                sim_proj.volume_per_year = int(demand_samples[i])
                sim_sup.freight.ocean_rate_per_cbm = float(freight_samples[i])
                sim_sup.material.scrap_rate = float(scrap_samples[i])

                tco_samples[i] = _quick_tco(sim_sup, sim_proj)

            # Risk-adjusted NPV: use P50 as base
            p50 = float(np.percentile(tco_samples, 50))
            avg_esc = (
                project.inflation.material_escalation_pct + project.inflation.labor_escalation_pct
                + project.inflation.energy_escalation_pct + project.inflation.freight_escalation_pct
            ) / 4
            ra_npv, _ = NPVCalculator.calculate(
                p50 * project.volume_per_year, project.project_years,
                project.financial.wacc, avg_esc
            )

            all_tco_arrays.append(tco_samples)

            results.append(MonteCarloResult(
                supplier_name=sup.supplier_name,
                tco_p10=round(float(np.percentile(tco_samples, 10)), 6),
                tco_p50=round(p50, 6),
                tco_p90=round(float(np.percentile(tco_samples, 90)), 6),
                tco_mean=round(float(np.mean(tco_samples)), 6),
                tco_std=round(float(np.std(tco_samples)), 6),
                risk_adjusted_npv=round(ra_npv, 2),
                prob_cheapest=0.0,  # computed below
                histogram_data=tco_samples.tolist(),
            ))

        # Compute prob_cheapest: for each simulation, which supplier wins?
        if len(all_tco_arrays) > 1:
            stacked = np.column_stack(all_tco_arrays)
            winners = np.argmin(stacked, axis=1)
            for idx, r in enumerate(results):
                r.prob_cheapest = round(float(np.mean(winners == idx)), 4)
        elif len(results) == 1:
            results[0].prob_cheapest = 1.0

        return results


# ═══════════════════════════════════════════════════════════════════
# SECTION 3f: ADVANCED SUPPLY CHAIN REALISM
# ═══════════════════════════════════════════════════════════════════

class SupplyChainCalc:
    """MOQ penalty, dual sourcing, port delays, stockout, service level."""

    @staticmethod
    def calculate(sc: SupplyChainInput, sup: SupplierInput, unit_cost: float,
                  volume: int, country: str) -> tuple[float, float, list[str]]:
        logs: list[str] = []
        total_penalty = 0.0

        # 1. MOQ penalty: excess inventory carrying cost from MOQ mismatch
        order_qty = volume / sup.inventory.order_frequency_per_year if sup.inventory.order_frequency_per_year > 0 else volume
        if sup.inventory.moq_units > order_qty:
            excess = sup.inventory.moq_units - order_qty
            moq_carrying = excess * unit_cost * sup.inventory.carrying_rate_annual / 2
            moq_penalty_per_unit = moq_carrying / volume if volume > 0 else 0
            total_penalty += moq_penalty_per_unit
            logs.append(f"MOQ penalty: excess {excess:.0f} units → ${moq_penalty_per_unit:.6f}/unit")
        moq_explicit = sc.moq_penalty_pct * unit_cost
        total_penalty += moq_explicit

        # 2. Dual sourcing premium
        dual_premium = sc.dual_source_premium_pct * unit_cost
        total_penalty += dual_premium
        if dual_premium > 0:
            logs.append(f"Dual-source premium: ${dual_premium:.6f}/unit")

        # 3. Port delay risk (expected cost)
        port_data = REF.get("port_delay_risk_days", {}).get(country, {"mean": 3, "std": 2})
        expected_delay_days = port_data["mean"]
        port_cost_annual = expected_delay_days * sc.port_delay_cost_per_day * (volume / (volume / sup.inventory.order_frequency_per_year if sup.inventory.order_frequency_per_year else 12))
        port_per_unit = port_cost_annual / volume if volume > 0 else 0
        total_penalty += port_per_unit
        logs.append(f"Port delay: E[{expected_delay_days}d] → ${port_per_unit:.6f}/unit")

        # 4. Safety stock adjustment for service level
        # z-score from service level target
        z = float(scipy_stats.norm.ppf(sc.service_level_target))
        weekly_demand = volume / 52
        ss_units = z * np.sqrt(sc.lead_time_variability_weeks) * weekly_demand
        ss_carrying = ss_units * unit_cost * sup.inventory.carrying_rate_annual
        ss_per_unit = ss_carrying / volume if volume > 0 else 0
        total_penalty += ss_per_unit
        logs.append(f"Service-level SS: z={z:.2f}, SS={ss_units:.0f} units → ${ss_per_unit:.6f}/unit")

        # 5. Stockout expected cost
        stockout_prob = 1 - sc.service_level_target
        stockout_per_unit = stockout_prob * sc.stockout_penalty_per_unit
        total_penalty += stockout_per_unit
        logs.append(f"Stockout risk: {stockout_prob:.2%} × ${sc.stockout_penalty_per_unit} = ${stockout_per_unit:.6f}/unit")

        # 6. Freight volatility buffer
        freight_vol = sc.freight_volatility_pct * unit_cost * 0.1  # 10% of cost is freight exposed
        total_penalty += freight_vol
        logs.append(f"Freight volatility: ${freight_vol:.6f}/unit")

        annual = total_penalty * volume
        return annual, total_penalty, logs


# ═══════════════════════════════════════════════════════════════════
# SECTION 3g: TAX & ACCOUNTING REALISM
# ═══════════════════════════════════════════════════════════════════

class TaxAccountingCalc:
    """Depreciation tax shield, VAT credit delay, transfer pricing, customs."""

    @staticmethod
    def calculate(tax_in: TaxAccountingInput, unit_cost: float, annual_spend: float,
                  volume: int, country: str, wacc: float) -> tuple[float, float, list[str]]:
        logs: list[str] = []
        total_adj = 0.0

        # 1. VAT/GST credit delay: opportunity cost of locked capital
        tax_data = REF.get("tax_rates", {}).get(country, {})
        effective_vat = tax_in.import_vat_gst_rate or tax_data.get("vat_gst", 0)
        delay_months = tax_in.vat_credit_delay_months or tax_data.get("vat_credit_delay_months", 0)
        if effective_vat > 0 and delay_months > 0:
            locked_capital = annual_spend * effective_vat
            opp_cost = locked_capital * (delay_months / 12) * wacc
            vat_per_unit = opp_cost / volume if volume > 0 else 0
            total_adj += vat_per_unit
            logs.append(f"VAT credit delay: {effective_vat:.0%} × {delay_months}mo → ${vat_per_unit:.6f}/unit")

        # 2. Transfer pricing margin
        tp_margin = tax_in.transfer_pricing_margin or REF.get("transfer_pricing_margin", {}).get(country, 0)
        if tp_margin > 0:
            tp_adj = unit_cost * tp_margin
            total_adj += tp_adj
            logs.append(f"Transfer pricing: {tp_margin:.0%} → ${tp_adj:.6f}/unit")

        # 3. Customs valuation uplift (some countries add % to declared value)
        if tax_in.customs_valuation_uplift_pct > 0:
            customs_adj = unit_cost * tax_in.customs_valuation_uplift_pct
            total_adj += customs_adj
            logs.append(f"Customs valuation uplift: {tax_in.customs_valuation_uplift_pct:.0%} → ${customs_adj:.6f}/unit")

        # 4. Local subsidy credit (reduces cost)
        if tax_in.local_subsidy_annual > 0:
            subsidy_per_unit = tax_in.local_subsidy_annual / volume if volume > 0 else 0
            total_adj -= subsidy_per_unit
            logs.append(f"Local subsidy credit: -${subsidy_per_unit:.6f}/unit")

        annual = total_adj * volume
        return annual, total_adj, logs


# ═══════════════════════════════════════════════════════════════════
# SECTION 4: VALIDATORS
# ═══════════════════════════════════════════════════════════════════

def validate_supplier(sup: SupplierInput, volume: int) -> list[str]:
    """Return warning strings for questionable inputs."""
    w: list[str] = []

    if sup.material.resin_price_per_kg <= 0:
        w.append("CRITICAL: Resin price is zero or negative.")
    if sup.machine.machine_rate_per_hr <= 0:
        w.append("CRITICAL: Machine rate is zero or negative.")
    if sup.labor.annual_salary <= 0:
        w.append("CRITICAL: Annual salary is zero or negative.")
    if sup.material.scrap_rate > 0.15:
        w.append(f"WARNING: Scrap rate {sup.material.scrap_rate:.0%} is unusually high (>15%).")
    if sup.material.scrap_rate == 0:
        w.append("INFO: Scrap rate is 0% – unusual for manufacturing. Verify.")
    if sup.machine.oee < 0.50:
        w.append(f"WARNING: OEE {sup.machine.oee:.0%} is very low. Industry avg is 60-85%.")
    if sup.machine.oee > 0.95:
        w.append(f"WARNING: OEE {sup.machine.oee:.0%} is suspiciously high. World-class is ~85%.")
    if sup.machine.cycle_time_sec < 1:
        w.append("WARNING: Cycle time < 1 second. Check units.")
    if sup.machine.cycle_time_sec > 300:
        w.append("WARNING: Cycle time > 5 minutes. Unusual for packaging.")

    order_qty = volume / sup.inventory.order_frequency_per_year
    if sup.inventory.moq_units > order_qty * 2:
        w.append(f"WARNING: MOQ ({sup.inventory.moq_units:,}) is >2× order qty ({order_qty:,.0f}).")
    if sup.inventory.moq_units > volume:
        w.append(f"CRITICAL: MOQ ({sup.inventory.moq_units:,}) exceeds annual demand ({volume:,}).")
    if sup.capacity_utilization > 0.95:
        w.append("WARNING: Capacity >95% – may not handle demand spikes.")
    if sup.capacity_utilization < 0.40:
        w.append("WARNING: Capacity <40% – supplier may not be viable.")
    if sup.tooling.lifetime_units < volume:
        w.append(f"INFO: Tooling life ({sup.tooling.lifetime_units:,}) < 1yr demand.")
    if sup.quality.rejection_rate > 0.10:
        w.append(f"WARNING: Rejection rate {sup.quality.rejection_rate:.0%} is very high (>10%).")
    if sup.inventory.transit_time_weeks > 8:
        w.append(f"INFO: Transit time {sup.inventory.transit_time_weeks} weeks – high supply chain exposure.")
    if sup.fx.local_currency.value == "USD" and sup.fx.exchange_rate_to_usd != 1.0:
        w.append("WARNING: Currency is USD but exchange rate != 1.0.")
    if sup.freight.unit_volume_cbm > 1:
        w.append("WARNING: Unit volume > 1 CBM – check units.")

    return w


# ═══════════════════════════════════════════════════════════════════
# SECTION 5: TCO AGGREGATOR (Pipeline Orchestrator)
# ═══════════════════════════════════════════════════════════════════

class TCOAggregator:
    """Runs the full TCO pipeline for a project across all suppliers."""

    def run(self, project: ProjectInput) -> ProjectTCOResult:
        supplier_results: list[SupplierTCOResult] = []
        for supplier in project.suppliers:
            result = self._calc_supplier(supplier, project)
            supplier_results.append(result)

        supplier_results.sort(key=lambda s: s.npv_tco_usd)
        best = supplier_results[0].supplier_name if supplier_results else ""
        worst_npv = max(s.npv_tco_usd for s in supplier_results) if supplier_results else 0
        best_npv = min(s.npv_tco_usd for s in supplier_results) if supplier_results else 0

        sensitivity: list[SensitivityItem] = []
        if supplier_results:
            best_sup = next(s for s in project.suppliers if s.supplier_name == best)
            sensitivity = SensitivityEngine.run(best_sup, project)

        return ProjectTCOResult(
            project_name=project.project_name,
            product_name=project.product_name,
            volume_per_year=project.volume_per_year,
            project_years=project.project_years,
            suppliers=supplier_results,
            sensitivity=sensitivity,
            recommended_supplier=best,
            total_savings_vs_worst=worst_npv - best_npv,
        )

    def _calc_supplier(self, sup: SupplierInput, proj: ProjectInput) -> SupplierTCOResult:
        volume = proj.volume_per_year
        warnings = validate_supplier(sup, volume)
        all_logs: list[str] = []
        fx_rate = sup.fx.exchange_rate_to_usd

        def usd(v: float) -> float:
            return v / fx_rate

        # 1. Material
        mat_ann, mat_u, mat_l = MaterialCostCalc.calculate(sup.material, volume)
        all_logs.extend([f"[MATERIAL] {l}" for l in mat_l])

        # 2. Conversion
        conv_ann, conv_u, conv_l = ConversionCostCalc.calculate(sup.machine, volume)
        all_logs.extend([f"[CONVERSION] {l}" for l in conv_l])

        # 3. Labor
        lab_ann, lab_u, lab_l = LaborCostCalc.calculate(sup.labor, sup.machine, volume)
        all_logs.extend([f"[LABOR] {l}" for l in lab_l])

        # 4. Energy
        eng_ann, eng_u, eng_l = EnergyCostCalc.calculate(sup.energy, sup.machine, volume)
        all_logs.extend([f"[ENERGY] {l}" for l in eng_l])

        # 5. Tooling
        tool_ann, tool_u, tool_l = ToolingCostCalc.calculate(sup.tooling, volume)
        all_logs.extend([f"[TOOLING] {l}" for l in tool_l])

        # Manufacturing subtotal (local currency)
        mfg_u = mat_u + conv_u + lab_u + eng_u + tool_u

        # 6. Quality
        qual_ann, qual_u, qual_l = QualityCostCalc.calculate(sup.quality, mfg_u, volume)
        all_logs.extend([f"[QUALITY] {l}" for l in qual_l])

        # 7. Overhead
        ovh_ann, ovh_u, ovh_l = OverheadCostCalc.calculate(sup.overhead, conv_u, mfg_u, volume)
        all_logs.extend([f"[OVERHEAD] {l}" for l in ovh_l])

        # Convert to USD for landed cost
        local_u = mfg_u + qual_u + ovh_u
        unit_val_usd = usd(local_u)

        # 8. Freight
        frt_ann, frt_u, frt_l = FreightCostCalc.calculate(sup.freight, unit_val_usd, volume)
        all_logs.extend([f"[FREIGHT] {l}" for l in frt_l])

        # 9. Duties (CIF)
        cif = unit_val_usd + frt_u
        duty_ann, duty_u, duty_l = DutyCostCalc.calculate(sup.tariff, cif, volume)
        all_logs.extend([f"[DUTY] {l}" for l in duty_l])

        # 10. Inventory
        pre_inv_u = unit_val_usd + frt_u + duty_u
        inv_ann, inv_u, inv_l = InventoryCostCalc.calculate(sup.inventory, pre_inv_u, volume)
        all_logs.extend([f"[INVENTORY] {l}" for l in inv_l])

        # 11. Carbon
        carb_ann, carb_u, carb_l = CarbonCostCalc.calculate(proj.carbon, volume)
        all_logs.extend([f"[CARBON] {l}" for l in carb_l])

        # Pre-risk annual spend
        annual_spend = (
            usd(mat_ann + conv_ann + lab_ann + eng_ann + tool_ann + qual_ann + ovh_ann)
            + frt_ann + duty_ann + inv_ann + carb_ann
        )

        # 12. Risk
        risk_ann, risk_u, risk_l = RiskCostCalc.calculate(sup.risk, annual_spend, volume)
        all_logs.extend([f"[RISK] {l}" for l in risk_l])

        # 13. Working capital
        wc_ann, wc_u, wc_l = WorkingCapitalCalc.calculate(proj.financial, annual_spend, volume)
        all_logs.extend([f"[WORKING_CAPITAL] {l}" for l in wc_l])

        # 14. FX hedging
        total_local = mat_ann + conv_ann + lab_ann + eng_ann + tool_ann + qual_ann + ovh_ann
        _, hedge_cost, fx_l = FXConverter.to_usd(total_local, sup.fx)
        hedge_u = hedge_cost / volume if volume > 0 else 0
        all_logs.extend([f"[FX] {l}" for l in fx_l])

        # TOTAL TCO
        tco_u = (
            usd(mat_u + conv_u + lab_u + eng_u + tool_u + qual_u + ovh_u)
            + frt_u + duty_u + inv_u + carb_u + risk_u + wc_u + hedge_u
        )
        annual_tco = tco_u * volume

        # NPV
        avg_esc = (
            proj.inflation.material_escalation_pct + proj.inflation.labor_escalation_pct
            + proj.inflation.energy_escalation_pct + proj.inflation.freight_escalation_pct
        ) / 4
        npv, npv_l = NPVCalculator.calculate(annual_tco, proj.project_years, proj.financial.wacc, avg_esc)
        all_logs.extend([f"[NPV] {l}" for l in npv_l])

        # Build cost tree
        items = [
            ("Material", "Raw Material + Scrap", usd(mat_ann), usd(mat_u)),
            ("Conversion", "Machine + Setup", usd(conv_ann), usd(conv_u)),
            ("Labor", "Direct Labor", usd(lab_ann), usd(lab_u)),
            ("Energy", "Electricity + Aux", usd(eng_ann), usd(eng_u)),
            ("Tooling", "Mold Amortisation", usd(tool_ann), usd(tool_u)),
            ("Quality", "Reject + Rework", usd(qual_ann), usd(qual_u)),
            ("Overhead", "Factory OH + SG&A", usd(ovh_ann), usd(ovh_u)),
            ("Freight", "Logistics + Insurance", frt_ann, frt_u),
            ("Duties", "Tariff + Brokerage", duty_ann, duty_u),
            ("Inventory", "Carrying Cost", inv_ann, inv_u),
            ("Carbon", "CO2 Cost", carb_ann, carb_u),
            ("Risk", "Risk Premium", risk_ann, risk_u),
            ("Working Capital", "WC Cost", wc_ann, wc_u),
            ("FX Hedging", "Currency Hedge", hedge_cost, hedge_u),
        ]

        cost_tree: list[CostLineItem] = []
        for cat, sub, ann, unit in items:
            pct = (ann / annual_tco * 100) if annual_tco > 0 else 0
            cost_tree.append(CostLineItem(
                category=cat, subcategory=sub,
                annual_cost=round(ann, 2), per_unit_cost=round(unit, 6),
                pct_of_total=round(pct, 2),
                formula_log="; ".join([l for l in all_logs if f"[{cat.upper().split()[0]}]" in l][:3]),
            ))

        return SupplierTCOResult(
            supplier_name=sup.supplier_name, country=sup.country,
            currency=sup.fx.local_currency.value,
            tco_per_unit_usd=round(tco_u, 6), annual_tco_usd=round(annual_tco, 2),
            npv_tco_usd=round(npv, 2), cost_tree=cost_tree,
            warnings=warnings, formula_log=all_logs,
        )


# ═══════════════════════════════════════════════════════════════════
# SECTION 6: SENSITIVITY ENGINE
# ═══════════════════════════════════════════════════════════════════

def _quick_tco(sup: SupplierInput, proj: ProjectInput) -> float:
    """Fast TCO/unit for sensitivity sweeps."""
    vol = proj.volume_per_year
    fx_rate = sup.fx.exchange_rate_to_usd

    def usd(v: float) -> float:
        return v / fx_rate

    _, mat_u, _ = MaterialCostCalc.calculate(sup.material, vol)
    _, conv_u, _ = ConversionCostCalc.calculate(sup.machine, vol)
    _, lab_u, _ = LaborCostCalc.calculate(sup.labor, sup.machine, vol)
    _, eng_u, _ = EnergyCostCalc.calculate(sup.energy, sup.machine, vol)
    _, tool_u, _ = ToolingCostCalc.calculate(sup.tooling, vol)

    mfg_u = mat_u + conv_u + lab_u + eng_u + tool_u
    _, qual_u, _ = QualityCostCalc.calculate(sup.quality, mfg_u, vol)
    _, ovh_u, _ = OverheadCostCalc.calculate(sup.overhead, conv_u, mfg_u, vol)

    unit_val = usd(mfg_u + qual_u + ovh_u)
    _, frt_u, _ = FreightCostCalc.calculate(sup.freight, unit_val, vol)
    cif = unit_val + frt_u
    _, duty_u, _ = DutyCostCalc.calculate(sup.tariff, cif, vol)
    _, inv_u, _ = InventoryCostCalc.calculate(sup.inventory, unit_val + frt_u + duty_u, vol)
    _, carb_u, _ = CarbonCostCalc.calculate(proj.carbon, vol)

    annual = (usd(mfg_u + qual_u + ovh_u) + frt_u + duty_u + inv_u + carb_u) * vol
    _, risk_u, _ = RiskCostCalc.calculate(sup.risk, annual, vol)
    _, wc_u, _ = WorkingCapitalCalc.calculate(proj.financial, annual, vol)

    total_local = (mat_u + conv_u + lab_u + eng_u + tool_u + qual_u + ovh_u) * vol
    _, hedge_cost, _ = FXConverter.to_usd(total_local, sup.fx)
    hedge_u = hedge_cost / vol if vol > 0 else 0

    return usd(mat_u + conv_u + lab_u + eng_u + tool_u + qual_u + ovh_u) + frt_u + duty_u + inv_u + carb_u + risk_u + wc_u + hedge_u


class SensitivityEngine:
    """Varies key parameters ±N% and measures TCO impact."""

    PARAMS = [
        ("Resin Price", "material", "resin_price_per_kg", 0.20),
        ("Scrap Rate", "material", "scrap_rate", 0.50),
        ("Cycle Time", "machine", "cycle_time_sec", 0.20),
        ("Machine Rate", "machine", "machine_rate_per_hr", 0.20),
        ("OEE", "machine", "oee", 0.10),
        ("Labor Salary", "labor", "annual_salary", 0.20),
        ("Ocean Freight", "freight", "ocean_rate_per_cbm", 0.30),
        ("Tariff Rate", "tariff", "tariff_rate", 0.50),
        ("Exchange Rate", "fx", "exchange_rate_to_usd", 0.15),
        ("Rejection Rate", "quality", "rejection_rate", 0.50),
        ("Energy Rate", "energy", "power_rate_per_kwh", 0.25),
        ("Volume", "_project", "volume_per_year", 0.25),
        ("WACC", "_financial", "wacc", 0.30),
        ("Carbon Price", "_carbon", "carbon_price_per_ton", 0.50),
    ]

    @staticmethod
    def run(supplier: SupplierInput, project: ProjectInput) -> list[SensitivityItem]:
        base_tco = _quick_tco(supplier, project)
        results: list[SensitivityItem] = []

        for name, obj_path, attr, pct in SensitivityEngine.PARAMS:
            try:
                if obj_path == "_project":
                    base_val = getattr(project, attr)
                elif obj_path == "_financial":
                    base_val = getattr(project.financial, attr)
                elif obj_path == "_carbon":
                    base_val = getattr(project.carbon, attr)
                else:
                    base_val = getattr(getattr(supplier, obj_path), attr)

                if base_val == 0:
                    continue

                low_val = base_val * (1 - pct)
                high_val = base_val * (1 + pct)

                if attr in ("scrap_rate", "rejection_rate", "oee", "tariff_rate"):
                    low_val = max(low_val, 0.001)
                    high_val = min(high_val, 0.999)

                # TCO at low
                sup_low = copy.deepcopy(supplier)
                proj_low = copy.deepcopy(project)
                if obj_path == "_project":
                    setattr(proj_low, attr, int(low_val) if isinstance(base_val, int) else low_val)
                elif obj_path == "_financial":
                    setattr(proj_low.financial, attr, low_val)
                elif obj_path == "_carbon":
                    setattr(proj_low.carbon, attr, low_val)
                else:
                    setattr(getattr(sup_low, obj_path), attr, low_val)
                tco_low = _quick_tco(sup_low, proj_low)

                # TCO at high
                sup_high = copy.deepcopy(supplier)
                proj_high = copy.deepcopy(project)
                if obj_path == "_project":
                    setattr(proj_high, attr, int(high_val) if isinstance(base_val, int) else high_val)
                elif obj_path == "_financial":
                    setattr(proj_high.financial, attr, high_val)
                elif obj_path == "_carbon":
                    setattr(proj_high.carbon, attr, high_val)
                else:
                    setattr(getattr(sup_high, obj_path), attr, high_val)
                tco_high = _quick_tco(sup_high, proj_high)

                swing = abs(tco_high - tco_low)
                results.append(SensitivityItem(
                    parameter=name, base_value=round(base_val, 4),
                    low_value=round(low_val, 4), high_value=round(high_val, 4),
                    tco_at_low=round(tco_low, 6), tco_at_high=round(tco_high, 6),
                    swing=round(swing, 6),
                ))
            except Exception:
                continue

        results.sort(key=lambda x: x.swing, reverse=True)
        return results


# ═══════════════════════════════════════════════════════════════════
# SECTION 7: STREAMLIT UI
# ═══════════════════════════════════════════════════════════════════

st.set_page_config(page_title="Strategy Analyzing Engine", page_icon="📦", layout="wide", initial_sidebar_state="expanded")


def check_auth():
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if not st.session_state.authenticated:
        st.title("Strategy Analyzing Engine")
        st.subheader("Login")
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            username = st.text_input("Username", value="admin")
            password = st.text_input("Password", type="password")
            if st.button("Login", use_container_width=True):
                if username == "admin" and password == "packfora2024":
                    st.session_state.authenticated = True
                    st.session_state.username = username
                    st.rerun()
                else:
                    st.error("Invalid credentials. Default: admin / packfora2024")
        return False
    return True


def sidebar():
    with st.sidebar:
        st.title("Strategy Analyzing Engine")
        st.caption(f"User: {st.session_state.get('username', 'admin')}")
        st.divider()
        st.markdown("**Core TCO**")
        page = st.radio(
            "Navigation",
            [" Project Setup", " Product & Material", " Suppliers",
             " Freight & Duties", " Tooling & Risk",
             " Results Dashboard", " Scenario Compare", " Sensitivity",
             " Make vs Buy (CAPEX)", " Capacity Economics",
             " Revenue & Profit", " Monte Carlo",
             " Strategy Scenarios", " Dashboard"],
            label_visibility="collapsed",
        )
        st.divider()
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.authenticated = False
            st.rerun()
        return page


def init_state():
    defaults = {
        "project_name": "New TCO Analysis", "product_name": "Packaging Component",
        "volume_per_year": 1_000_000, "project_years": 5,
        "num_suppliers": 2, "result": None, "scenarios": [],
        "capex_result": None, "cap_result": None, "rev_result": None, "mc_results": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def build_supplier_input(idx: int) -> SupplierInput:
    p = f"sup_{idx}_"
    s = st.session_state

    country = s.get(f"{p}country", "China")
    geo = REF["geo_salaries"].get(country, REF["geo_salaries"]["China"])
    fx_rate = geo["fx_rate"]
    currency_map = {
        "CNY": CurrencyCode.CNY, "INR": CurrencyCode.INR, "VND": CurrencyCode.VND,
        "THB": CurrencyCode.THB, "MXN": CurrencyCode.MXN, "USD": CurrencyCode.USD,
        "EUR": CurrencyCode.EUR, "GBP": CurrencyCode.GBP, "JPY": CurrencyCode.JPY,
    }
    local_curr = currency_map.get(geo["currency"], CurrencyCode.USD)

    return SupplierInput(
        supplier_name=s.get(f"{p}name", f"Supplier {idx+1}"),
        country=country,
        material=MaterialInput(
            resin_price_per_kg=s.get(f"{p}resin_price", 1.25) * fx_rate,
            usage_kg_per_unit=s.get(f"{p}usage_kg", 0.05),
            scrap_rate=s.get(f"{p}scrap_rate", 0.03),
            regrind_recovery_rate=s.get(f"{p}regrind_rate", 0.0),
            regrind_quality_discount=s.get(f"{p}regrind_discount", 0.15),
            num_components=s.get(f"{p}num_components", 1),
        ),
        machine=MachineInput(
            cycle_time_sec=s.get(f"{p}cycle_time", 15.0),
            cavities=s.get(f"{p}cavities", 4),
            machine_rate_per_hr=s.get(f"{p}machine_rate", 40.0) * fx_rate,
            setup_cost=s.get(f"{p}setup_cost", 500.0) * fx_rate,
            batch_qty=s.get(f"{p}batch_qty", 50000),
            oee=s.get(f"{p}oee", 0.85),
            downtime_pct=s.get(f"{p}downtime", 0.05),
        ),
        labor=LaborInput(
            annual_salary=geo["operator_annual_usd"] * fx_rate,
            operators_per_machine=s.get(f"{p}operators", 1.0),
            annual_working_hours=s.get(f"{p}work_hours", 2080),
            benefits_multiplier=s.get(f"{p}benefits_mult", 1.3),
            learning_curve_factor=s.get(f"{p}learning_curve", 1.0),
        ),
        freight=FreightInput(
            mode=FreightMode(s.get(f"{p}freight_mode", "ocean")),
            distance_km=s.get(f"{p}distance_km", 0),
            ocean_rate_per_cbm=s.get(f"{p}ocean_rate", 85),
            air_rate_per_kg=s.get(f"{p}air_rate", 4.0),
            truck_rate_per_km=s.get(f"{p}truck_rate", 2.0),
            unit_volume_cbm=s.get(f"{p}unit_vol", 0.001),
            unit_weight_kg=s.get(f"{p}unit_wt", 0.05),
            fuel_surcharge_pct=s.get(f"{p}fuel_surcharge", 0.15),
            insurance_pct=s.get(f"{p}insurance_pct", 0.005),
            handling_per_unit=s.get(f"{p}handling", 0.002),
            units_per_container=s.get(f"{p}units_container", 50000),
            inland_trucking_per_unit=s.get(f"{p}inland_truck", 0.003),
        ),
        tariff=TariffInput(
            tariff_rate=s.get(f"{p}tariff_rate", 0.05),
            anti_dumping_rate=s.get(f"{p}ad_rate", 0.0),
            countervailing_rate=s.get(f"{p}cv_rate", 0.0),
            fta_discount=s.get(f"{p}fta_disc", 0.0),
            customs_brokerage_per_shipment=s.get(f"{p}brokerage", 150),
            shipment_units=s.get(f"{p}shipment_units", 50000),
        ),
        tooling=ToolingInput(
            mold_cost=s.get(f"{p}mold_cost", 50000),
            lifetime_units=s.get(f"{p}tool_life", 500000),
            maintenance_cost_annual=s.get(f"{p}tool_maint", 2000),
            qualification_cost=s.get(f"{p}tool_qual", 5000),
        ),
        quality=QualityInput(
            rejection_rate=s.get(f"{p}rejection_rate", 0.02),
            rework_cost_per_unit=s.get(f"{p}rework_cost", 0.05),
            warranty_cost_per_unit=s.get(f"{p}warranty_cost", 0.01),
            inspection_cost_per_unit=s.get(f"{p}inspect_cost", 0.005),
            compliance_cert_annual=s.get(f"{p}compliance_cost", 5000),
        ),
        risk=RiskInput(
            supply_disruption_prob=s.get(f"{p}disruption_prob", 0.05),
            supply_disruption_impact_pct=s.get(f"{p}disruption_impact", 0.10),
            quality_escape_prob=s.get(f"{p}escape_prob", 0.02),
            quality_escape_impact_per_event=s.get(f"{p}escape_impact", 10000),
            fx_volatility_pct=s.get(f"{p}fx_vol", 0.05),
            political_risk_premium_pct=s.get(f"{p}political_risk", 0.0),
            ip_risk_premium_pct=s.get(f"{p}ip_risk", 0.0),
        ),
        fx=FXInput(
            local_currency=local_curr, exchange_rate_to_usd=fx_rate,
            hedge_pct=s.get(f"{p}hedge_pct", 0.0),
            hedge_premium_pct=s.get(f"{p}hedge_premium", 0.02),
        ),
        energy=EnergyInput(
            kwh_per_cycle=s.get(f"{p}kwh_cycle", 2.5),
            power_rate_per_kwh=REF["energy_rates"].get(country, 0.10) * fx_rate,
            compressor_factor=s.get(f"{p}compressor", 1.15),
            renewable_pct=s.get(f"{p}renewable", 0.0),
        ),
        inventory=InventoryInput(
            safety_stock_weeks=s.get(f"{p}safety_weeks", 4),
            transit_time_weeks=s.get(f"{p}transit_weeks", 4),
            carrying_rate_annual=s.get(f"{p}carrying_rate", 0.25),
            moq_units=s.get(f"{p}moq", 10000),
            order_frequency_per_year=s.get(f"{p}order_freq", 12),
        ),
        overhead=OverheadInput(
            factory_overhead_pct=s.get(f"{p}factory_oh", 0.15),
            sga_pct=s.get(f"{p}sga", 0.08),
            supplier_management_annual=s.get(f"{p}sup_mgmt", 5000),
        ),
        capacity_utilization=s.get(f"{p}capacity", 0.80),
    )


# ─── PAGE FUNCTIONS ─────────────────────────────────────────

def page_project_setup():
    st.header("🏗️ Project Setup")
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.project_name = st.text_input("Project Name", st.session_state.project_name)
        st.session_state.product_name = st.text_input("Product Name", st.session_state.product_name)
    with col2:
        st.session_state.volume_per_year = st.number_input("Annual Volume (units)", min_value=100, value=st.session_state.volume_per_year, step=10000)
        st.session_state.project_years = st.slider("Project Horizon (years)", 1, 20, st.session_state.project_years)

    st.divider()
    st.subheader("Financial Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.session_state["wacc"] = st.number_input("WACC (%)", 1.0, 30.0, 10.0, 0.5) / 100
        st.session_state["wc_days"] = st.number_input("Working Capital Days", 0, 180, 60)
    with col2:
        st.session_state["payment_terms"] = st.number_input("Payment Terms (days)", 0, 120, 30)
    with col3:
        st.session_state["carbon_price"] = st.number_input("Carbon Price (USD/ton)", 0.0, 200.0, 50.0)
        st.session_state["cbam"] = st.checkbox("EU CBAM Applicable", False)

    st.divider()
    st.subheader("Inflation Assumptions")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.session_state["mat_esc"] = st.number_input("Material Escalation %", -10.0, 20.0, 3.0, 0.5) / 100
    with col2:
        st.session_state["lab_esc"] = st.number_input("Labor Escalation %", -10.0, 20.0, 4.0, 0.5) / 100
    with col3:
        st.session_state["eng_esc"] = st.number_input("Energy Escalation %", -10.0, 20.0, 3.0, 0.5) / 100
    with col4:
        st.session_state["frt_esc"] = st.number_input("Freight Escalation %", -10.0, 20.0, 2.0, 0.5) / 100

    st.divider()
    n = st.number_input("Number of Suppliers to Compare", 1, 10, st.session_state.num_suppliers)
    st.session_state.num_suppliers = n
    st.success(f"✅ Project: {st.session_state.volume_per_year:,} units/yr × {st.session_state.project_years} yrs, {n} suppliers")


def page_product_material():
    st.header(" Product & Material Specifications")
    resin_type = st.selectbox("Resin Type", list(REF["resin_prices_usd_kg"].keys()))
    base_price = REF["resin_prices_usd_kg"][resin_type]
    st.info(f"Reference price for {resin_type}: **${base_price:.2f}/kg** USD")
    co2_factor = REF["carbon_factors_kg_co2_per_kg"].get(resin_type, 2.0)
    st.caption(f"Carbon footprint: {co2_factor} kg CO₂/kg")
    st.session_state["resin_type"] = resin_type
    st.session_state["base_resin_price"] = base_price
    st.session_state["co2_factor"] = co2_factor

    st.divider()
    for i in range(st.session_state.num_suppliers):
        p = f"sup_{i}_"
        with st.expander(f"🏭 Supplier {i+1} – Material & Machine", expanded=(i == 0)):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Material**")
                st.session_state[f"{p}resin_price"] = st.number_input(f"Resin Price (USD/kg) [S{i+1}]", 0.10, 50.0, base_price, 0.05, key=f"rp_{i}")
                st.session_state[f"{p}usage_kg"] = st.number_input(f"Usage/Unit (kg) [S{i+1}]", 0.001, 100.0, 0.05, 0.001, key=f"uk_{i}", format="%.4f")
                st.session_state[f"{p}scrap_rate"] = st.slider(f"Scrap Rate % [S{i+1}]", 0.0, 25.0, 3.0, 0.5, key=f"sr_{i}") / 100
                st.session_state[f"{p}regrind_rate"] = st.slider(f"Regrind Recovery % [S{i+1}]", 0.0, 100.0, 0.0, 5.0, key=f"rr_{i}") / 100
                st.session_state[f"{p}num_components"] = st.number_input(f"Components/Unit [S{i+1}]", 1, 20, 1, key=f"nc_{i}")
            with col2:
                st.markdown("**Machine**")
                st.session_state[f"{p}cycle_time"] = st.number_input(f"Cycle Time (sec) [S{i+1}]", 1.0, 300.0, 15.0, 0.5, key=f"ct_{i}")
                st.session_state[f"{p}cavities"] = st.number_input(f"Cavities [S{i+1}]", 1, 128, 4, key=f"cav_{i}")
                st.session_state[f"{p}machine_rate"] = st.number_input(f"Machine Rate (USD/hr) [S{i+1}]", 5.0, 500.0, 40.0, 5.0, key=f"mr_{i}")
                st.session_state[f"{p}oee"] = st.slider(f"OEE % [S{i+1}]", 30.0, 99.0, 85.0, 1.0, key=f"oee_{i}") / 100
                st.session_state[f"{p}downtime"] = st.slider(f"Unplanned Downtime % [S{i+1}]", 0.0, 30.0, 5.0, 1.0, key=f"dt_{i}") / 100
                st.session_state[f"{p}setup_cost"] = st.number_input(f"Setup Cost (USD) [S{i+1}]", 0.0, 10000.0, 500.0, 50.0, key=f"sc_{i}")
                st.session_state[f"{p}batch_qty"] = st.number_input(f"Batch Qty [S{i+1}]", 100, 1000000, 50000, 1000, key=f"bq_{i}")


def page_suppliers():
    st.header(" Supplier & Country Configuration")
    countries = list(REF["geo_salaries"].keys())

    for i in range(st.session_state.num_suppliers):
        p = f"sup_{i}_"
        with st.expander(f"Supplier {i+1}", expanded=(i == 0)):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.session_state[f"{p}name"] = st.text_input(f"Supplier Name [S{i+1}]", f"Supplier {i+1}", key=f"sn_{i}")
                st.session_state[f"{p}country"] = st.selectbox(f"Country [S{i+1}]", countries, key=f"sc2_{i}")
                geo = REF["geo_salaries"][st.session_state[f"{p}country"]]
                st.caption(f"Salary: ${geo['operator_annual_usd']:,}/yr | FX: {geo['fx_rate']} {geo['currency']}/USD")
            with col2:
                st.markdown("**Labor**")
                st.session_state[f"{p}operators"] = st.number_input(f"Operators/Machine [S{i+1}]", 0.5, 5.0, 1.0, 0.5, key=f"op_{i}")
                st.session_state[f"{p}work_hours"] = st.number_input(f"Annual Work Hours [S{i+1}]", 1000, 3500, 2080, 40, key=f"wh_{i}")
                st.session_state[f"{p}benefits_mult"] = st.number_input(f"Benefits Multiplier [S{i+1}]", 1.0, 2.5, 1.3, 0.05, key=f"bm_{i}")
                st.session_state[f"{p}learning_curve"] = st.slider(f"Learning Curve [S{i+1}]", 0.8, 1.5, 1.0, 0.05, key=f"lc_{i}")
            with col3:
                st.markdown("**Energy**")
                energy_rate = REF["energy_rates"].get(st.session_state[f"{p}country"], 0.10)
                st.caption(f"Ref energy: ${energy_rate}/kWh")
                st.session_state[f"{p}kwh_cycle"] = st.number_input(f"kWh/Cycle [S{i+1}]", 0.0, 50.0, 2.5, 0.1, key=f"kwh_{i}")
                st.session_state[f"{p}compressor"] = st.number_input(f"Compressor Factor [S{i+1}]", 1.0, 2.0, 1.15, 0.05, key=f"cf_{i}")
                st.session_state[f"{p}capacity"] = st.slider(f"Capacity Util % [S{i+1}]", 30, 100, 80, 5, key=f"cu_{i}") / 100

            st.markdown("**Currency & Hedging**")
            col1, col2 = st.columns(2)
            with col1:
                st.session_state[f"{p}hedge_pct"] = st.slider(f"Hedge % [S{i+1}]", 0, 100, 0, 5, key=f"hp_{i}") / 100
            with col2:
                st.session_state[f"{p}hedge_premium"] = st.number_input(f"Hedge Premium % [S{i+1}]", 0.0, 10.0, 2.0, 0.5, key=f"hpr_{i}") / 100


def page_freight_duties():
    st.header(" Freight & Duties")
    for i in range(st.session_state.num_suppliers):
        p = f"sup_{i}_"
        with st.expander(f"Supplier {i+1} – Logistics", expanded=(i == 0)):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Freight**")
                st.session_state[f"{p}freight_mode"] = st.selectbox(f"Freight Mode [S{i+1}]", ["ocean", "air", "truck", "rail"], key=f"fm_{i}")
                st.session_state[f"{p}ocean_rate"] = st.number_input(f"Ocean Rate ($/CBM) [S{i+1}]", 0.0, 500.0, 85.0, 5.0, key=f"or_{i}")
                st.session_state[f"{p}air_rate"] = st.number_input(f"Air Rate ($/kg) [S{i+1}]", 0.0, 30.0, 4.0, 0.5, key=f"ar_{i}")
                st.session_state[f"{p}unit_vol"] = st.number_input(f"Unit Vol (CBM) [S{i+1}]", 0.0001, 1.0, 0.001, 0.0001, key=f"uv_{i}", format="%.4f")
                st.session_state[f"{p}unit_wt"] = st.number_input(f"Unit Wt (kg) [S{i+1}]", 0.001, 50.0, 0.05, 0.005, key=f"uw_{i}", format="%.4f")
                st.session_state[f"{p}units_container"] = st.number_input(f"Units/Container [S{i+1}]", 100, 200000, 50000, 1000, key=f"uc_{i}")
                st.session_state[f"{p}fuel_surcharge"] = st.number_input(f"Fuel Surcharge % [S{i+1}]", 0.0, 50.0, 15.0, 1.0, key=f"fs_{i}") / 100
                st.session_state[f"{p}handling"] = st.number_input(f"Handling/Unit ($) [S{i+1}]", 0.0, 1.0, 0.002, 0.001, key=f"hd_{i}", format="%.4f")
                st.session_state[f"{p}inland_truck"] = st.number_input(f"Inland Truck/Unit ($) [S{i+1}]", 0.0, 1.0, 0.003, 0.001, key=f"it_{i}", format="%.4f")
            with col2:
                st.markdown("**Duties & Tariffs**")
                st.session_state[f"{p}tariff_rate"] = st.number_input(f"Tariff % [S{i+1}]", 0.0, 100.0, 5.0, 0.5, key=f"tr_{i}") / 100
                st.session_state[f"{p}ad_rate"] = st.number_input(f"Anti-Dumping % [S{i+1}]", 0.0, 100.0, 0.0, 0.5, key=f"ad_{i}") / 100
                st.session_state[f"{p}cv_rate"] = st.number_input(f"Countervailing % [S{i+1}]", 0.0, 100.0, 0.0, 0.5, key=f"cv_{i}") / 100
                st.session_state[f"{p}fta_disc"] = st.number_input(f"FTA Discount % [S{i+1}]", 0.0, 100.0, 0.0, 5.0, key=f"fta_{i}") / 100
                st.session_state[f"{p}brokerage"] = st.number_input(f"Brokerage/Shipment ($) [S{i+1}]", 0.0, 2000.0, 150.0, 25.0, key=f"cb_{i}")
                st.session_state[f"{p}shipment_units"] = st.number_input(f"Units/Shipment [S{i+1}]", 100, 200000, 50000, 1000, key=f"su_{i}")

                st.markdown("**Inventory**")
                st.session_state[f"{p}safety_weeks"] = st.number_input(f"Safety Stock (wks) [S{i+1}]", 0, 20, 4, key=f"sw_{i}")
                st.session_state[f"{p}transit_weeks"] = st.number_input(f"Transit Time (wks) [S{i+1}]", 0, 16, 4, key=f"tw_{i}")
                st.session_state[f"{p}carrying_rate"] = st.number_input(f"Carrying Rate % [S{i+1}]", 5.0, 50.0, 25.0, 1.0, key=f"cr_{i}") / 100
                st.session_state[f"{p}moq"] = st.number_input(f"MOQ (units) [S{i+1}]", 1, 1000000, 10000, 1000, key=f"moq_{i}")
                st.session_state[f"{p}order_freq"] = st.number_input(f"Orders/Year [S{i+1}]", 1, 52, 12, key=f"of_{i}")


def page_tooling_risk():
    st.header("🔧 Tooling & Risk")
    for i in range(st.session_state.num_suppliers):
        p = f"sup_{i}_"
        with st.expander(f"Supplier {i+1}", expanded=(i == 0)):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown("**Tooling**")
                st.session_state[f"{p}mold_cost"] = st.number_input(f"Mold Cost ($) [S{i+1}]", 0, 1000000, 50000, 5000, key=f"mc_{i}")
                st.session_state[f"{p}tool_life"] = st.number_input(f"Tool Life (units) [S{i+1}]", 1000, 5000000, 500000, 50000, key=f"tl_{i}")
                st.session_state[f"{p}tool_maint"] = st.number_input(f"Annual Maint ($) [S{i+1}]", 0, 50000, 2000, 500, key=f"tm_{i}")
                st.session_state[f"{p}tool_qual"] = st.number_input(f"Qualification ($) [S{i+1}]", 0, 100000, 5000, 1000, key=f"tq_{i}")
            with col2:
                st.markdown("**Quality**")
                st.session_state[f"{p}rejection_rate"] = st.slider(f"Rejection Rate % [S{i+1}]", 0.0, 20.0, 2.0, 0.5, key=f"rj_{i}") / 100
                st.session_state[f"{p}rework_cost"] = st.number_input(f"Rework $/Unit [S{i+1}]", 0.0, 10.0, 0.05, 0.01, key=f"rc_{i}")
                st.session_state[f"{p}warranty_cost"] = st.number_input(f"Warranty $/Unit [S{i+1}]", 0.0, 5.0, 0.01, 0.005, key=f"wc_{i}")
                st.session_state[f"{p}inspect_cost"] = st.number_input(f"Inspect $/Unit [S{i+1}]", 0.0, 1.0, 0.005, 0.001, key=f"ic_{i}", format="%.4f")
                st.session_state[f"{p}compliance_cost"] = st.number_input(f"Annual Compliance ($) [S{i+1}]", 0, 100000, 5000, 1000, key=f"cc_{i}")
            with col3:
                st.markdown("**Risk**")
                st.session_state[f"{p}disruption_prob"] = st.slider(f"Disruption Prob % [S{i+1}]", 0.0, 30.0, 5.0, 1.0, key=f"dp_{i}") / 100
                st.session_state[f"{p}disruption_impact"] = st.slider(f"Disruption Impact % [S{i+1}]", 0.0, 50.0, 10.0, 1.0, key=f"di_{i}") / 100
                st.session_state[f"{p}escape_prob"] = st.slider(f"Quality Escape % [S{i+1}]", 0.0, 20.0, 2.0, 0.5, key=f"ep_{i}") / 100
                st.session_state[f"{p}escape_impact"] = st.number_input(f"Escape Impact ($/event) [S{i+1}]", 0, 500000, 10000, 1000, key=f"ei_{i}")
                st.session_state[f"{p}fx_vol"] = st.slider(f"FX Volatility % [S{i+1}]", 0.0, 30.0, 5.0, 1.0, key=f"fv_{i}") / 100
                st.session_state[f"{p}political_risk"] = st.slider(f"Political Risk % [S{i+1}]", 0.0, 20.0, 0.0, 0.5, key=f"pr_{i}") / 100
                st.session_state[f"{p}ip_risk"] = st.slider(f"IP Risk % [S{i+1}]", 0.0, 20.0, 0.0, 0.5, key=f"ir_{i}") / 100

            st.markdown("**Overhead**")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.session_state[f"{p}factory_oh"] = st.number_input(f"Factory OH % [S{i+1}]", 0.0, 100.0, 15.0, 1.0, key=f"foh_{i}") / 100
            with col2:
                st.session_state[f"{p}sga"] = st.number_input(f"SG&A % [S{i+1}]", 0.0, 50.0, 8.0, 1.0, key=f"sga_{i}") / 100
            with col3:
                st.session_state[f"{p}sup_mgmt"] = st.number_input(f"Supplier Mgmt Annual ($) [S{i+1}]", 0, 100000, 5000, 1000, key=f"sm_{i}")


def run_calculation():
    suppliers = [build_supplier_input(i) for i in range(st.session_state.num_suppliers)]
    co2_per_unit = st.session_state.get("co2_factor", 2.0) * st.session_state.get("sup_0_usage_kg", 0.05)

    project = ProjectInput(
        project_name=st.session_state.project_name,
        product_name=st.session_state.product_name,
        volume_per_year=st.session_state.volume_per_year,
        project_years=st.session_state.project_years,
        suppliers=suppliers,
        inflation=InflationInput(
            material_escalation_pct=st.session_state.get("mat_esc", 0.03),
            labor_escalation_pct=st.session_state.get("lab_esc", 0.04),
            energy_escalation_pct=st.session_state.get("eng_esc", 0.03),
            freight_escalation_pct=st.session_state.get("frt_esc", 0.02),
        ),
        carbon=CarbonInput(
            co2_per_unit_kg=co2_per_unit,
            carbon_price_per_ton=st.session_state.get("carbon_price", 50),
            cbam_applicable=st.session_state.get("cbam", False),
        ),
        financial=FinancialInput(
            wacc=st.session_state.get("wacc", 0.10),
            working_capital_days=st.session_state.get("wc_days", 60),
            payment_terms_days=st.session_state.get("payment_terms", 30),
        ),
    )
    st.session_state.result = TCOAggregator().run(project)


def page_results():
    st.header(" Results Dashboard")
    if st.button(" Calculate TCO", use_container_width=True, type="primary"):
        with st.spinner("Running TCO calculations..."):
            run_calculation()

    result = st.session_state.get("result")
    if not result:
        st.info("Configure suppliers and click Calculate TCO to see results.")
        return

    # KPI Cards
    st.subheader("Summary")
    cols = st.columns(len(result.suppliers) + 1)
    for idx, sup in enumerate(result.suppliers):
        with cols[idx]:
            is_best = sup.supplier_name == result.recommended_supplier
            st.metric(
                label=f"{'⭐ ' if is_best else ''}{sup.supplier_name} ({sup.country})",
                value=f"${sup.tco_per_unit_usd:.4f}/unit",
                delta=f"NPV: ${sup.npv_tco_usd:,.0f}",
            )
    with cols[-1]:
        st.metric("💰 Total Savings", f"${result.total_savings_vs_worst:,.0f}", "vs worst option")

    # Comparison charts
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("TCO per Unit")
        names = [s.supplier_name for s in result.suppliers]
        tcos = [s.tco_per_unit_usd for s in result.suppliers]
        colors = ["#28A745" if s.supplier_name == result.recommended_supplier else "#2E86AB" for s in result.suppliers]
        fig = go.Figure(go.Bar(x=names, y=tcos, marker_color=colors, text=[f"${t:.4f}" for t in tcos], textposition="auto"))
        fig.update_layout(yaxis_title="USD / Unit", height=400, margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        st.subheader("NPV TCO")
        npvs = [s.npv_tco_usd for s in result.suppliers]
        fig2 = go.Figure(go.Bar(x=names, y=npvs, marker_color=colors, text=[f"${n:,.0f}" for n in npvs], textposition="auto"))
        fig2.update_layout(yaxis_title="NPV (USD)", height=400, margin=dict(t=20))
        st.plotly_chart(fig2, use_container_width=True)

    # Cost breakdown per supplier
    st.divider()
    st.subheader("Cost Breakdown")
    tabs = st.tabs([s.supplier_name for s in result.suppliers])
    for tab, sup in zip(tabs, result.suppliers):
        with tab:
            categories = [item.category for item in sup.cost_tree]
            values = [item.per_unit_cost for item in sup.cost_tree]

            fig3 = go.Figure(go.Waterfall(
                x=categories, y=values, textposition="outside",
                text=[f"${v:.4f}" for v in values],
                connector={"line": {"color": "rgb(63,63,63)"}},
            ))
            fig3.update_layout(title=f"Cost Waterfall – {sup.supplier_name}", yaxis_title="USD/Unit", height=450)
            st.plotly_chart(fig3, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig4 = px.pie(names=categories, values=[i.annual_cost for i in sup.cost_tree],
                              title=f"Annual Distribution – {sup.supplier_name}", hole=0.4)
                fig4.update_layout(height=400)
                st.plotly_chart(fig4, use_container_width=True)
            with col2:
                df = pd.DataFrame([{
                    "Category": i.category, "Annual ($)": f"${i.annual_cost:,.2f}",
                    "Per Unit ($)": f"${i.per_unit_cost:.6f}", "% Total": f"{i.pct_of_total:.1f}%",
                } for i in sup.cost_tree])
                st.dataframe(df, hide_index=True, use_container_width=True)

            if sup.warnings:
                st.warning("⚠️ Validation Warnings")
                for w in sup.warnings:
                    st.caption(w)
            with st.expander("📝 Formula Log"):
                for log in sup.formula_log[:50]:
                    st.code(log, language=None)


def page_scenario():
    st.header("⚖️ Scenario Compare")
    result = st.session_state.get("result")
    if not result:
        st.info("Run a base calculation first from the Results page.")
        return

    st.subheader("Country Comparison Table")
    rows = []
    for sup in result.suppliers:
        row = {"Supplier": sup.supplier_name, "Country": sup.country}
        for item in sup.cost_tree:
            row[item.category] = item.per_unit_cost
        row["Total TCO/Unit"] = sup.tco_per_unit_usd
        row["NPV TCO"] = sup.npv_tco_usd
        rows.append(row)
    df = pd.DataFrame(rows)
    st.dataframe(df.style.format({
        col: "${:,.4f}" for col in df.columns if col not in ("Supplier", "Country", "NPV TCO")
    } | {"NPV TCO": "${:,.0f}"}), use_container_width=True)

    st.subheader("Cost Structure Comparison")
    fig = go.Figure()
    categories = [item.category for item in result.suppliers[0].cost_tree] if result.suppliers else []
    for cat in categories:
        vals = []
        for sup in result.suppliers:
            item = next((i for i in sup.cost_tree if i.category == cat), None)
            vals.append(item.per_unit_cost if item else 0)
        fig.add_trace(go.Bar(name=cat, x=[s.supplier_name for s in result.suppliers], y=vals))
    fig.update_layout(barmode="stack", yaxis_title="USD / Unit", height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.divider()
    st.subheader("Export Results")
    col1, col2 = st.columns(2)
    with col1:
        st.download_button("📥 Download CSV", df.to_csv(index=False), "tco_comparison.csv", "text/csv", use_container_width=True)
    with col2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="TCO Comparison")
            if result.sensitivity:
                sens_df = pd.DataFrame([s.model_dump() for s in result.sensitivity])
                sens_df.to_excel(writer, index=False, sheet_name="Sensitivity")
        buf.seek(0)
        st.download_button("📥 Download Excel", buf.getvalue(), "tco_results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)


def page_sensitivity():
    st.header(" Sensitivity Analysis")
    result = st.session_state.get("result")
    if not result or not result.sensitivity:
        st.info("Run a base calculation first. Sensitivity runs on the best supplier.")
        return

    base_supplier = result.recommended_supplier
    st.subheader(f"Tornado Chart – {base_supplier}")
    base_tco = next(s.tco_per_unit_usd for s in result.suppliers if s.supplier_name == base_supplier)
    sens = result.sensitivity[:12]

    fig = go.Figure()
    params = [s.parameter for s in reversed(sens)]
    low_deltas = [s.tco_at_low - base_tco for s in reversed(sens)]
    high_deltas = [s.tco_at_high - base_tco for s in reversed(sens)]

    fig.add_trace(go.Bar(y=params, x=low_deltas, orientation="h", name="Low", marker_color="#E74C3C",
                         text=[f"${d:.5f}" for d in low_deltas], textposition="auto"))
    fig.add_trace(go.Bar(y=params, x=high_deltas, orientation="h", name="High", marker_color="#2ECC71",
                         text=[f"${d:.5f}" for d in high_deltas], textposition="auto"))
    fig.update_layout(barmode="overlay", xaxis_title="TCO/Unit Change (USD)", height=max(400, len(sens) * 40), margin=dict(l=200))
    fig.add_vline(x=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensitivity Rankings")
    df = pd.DataFrame([{
        "Rank": idx + 1, "Parameter": s.parameter,
        "Base": f"{s.base_value:.4f}", "Low": f"{s.low_value:.4f}", "High": f"{s.high_value:.4f}",
        "TCO@Low": f"${s.tco_at_low:.6f}", "TCO@High": f"${s.tco_at_high:.6f}", "Swing": f"${s.swing:.6f}",
    } for idx, s in enumerate(result.sensitivity)])
    st.dataframe(df, hide_index=True, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7b: MAKE-VS-BUY CAPEX PAGE
# ═══════════════════════════════════════════════════════════════════

def page_capex():
    st.header(" Make vs Buy – CAPEX Analysis")

    tab1, tab2 = st.tabs(["CAPEX Inputs", "Results"])

    with tab1:
        st.subheader("Investment Parameters")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Land & Building**")
            st.session_state["capex_land"] = st.number_input("Land Cost ($)", 0, 50_000_000, 500_000, 50_000, key="cx_land")
            st.session_state["capex_building"] = st.number_input("Building Cost ($)", 0, 100_000_000, 2_000_000, 100_000, key="cx_bldg")
            st.session_state["capex_preop"] = st.number_input("Pre-Operative Expenses ($)", 0, 10_000_000, 200_000, 50_000, key="cx_preop")
            st.session_state["capex_wc_init"] = st.number_input("Initial Working Capital ($)", 0, 20_000_000, 500_000, 50_000, key="cx_wc")
        with col2:
            st.markdown("**Machinery**")
            st.session_state["capex_machinery"] = st.number_input("Machinery Cost ($)", 0, 200_000_000, 5_000_000, 100_000, key="cx_mach")
            st.session_state["capex_install_pct"] = st.slider("Installation %", 0, 30, 10, key="cx_inst") / 100
            st.session_state["capex_eng_pct"] = st.slider("Engineering %", 0, 20, 5, key="cx_eng") / 100
            st.session_state["capex_contingency"] = st.slider("Contingency %", 0, 25, 10, key="cx_cont") / 100
            st.session_state["capex_salvage"] = st.slider("Salvage Value %", 0, 30, 10, key="cx_salv") / 100
        with col3:
            st.markdown("**Financing**")
            st.session_state["capex_life"] = st.slider("Project Life (years)", 3, 30, 10, key="cx_life")
            st.session_state["capex_debt_pct"] = st.slider("Debt %", 0, 90, 60, key="cx_debt") / 100
            st.session_state["capex_interest"] = st.number_input("Interest Rate %", 1.0, 25.0, 8.0, 0.5, key="cx_int") / 100
            st.session_state["capex_tenure"] = st.slider("Debt Tenure (years)", 1, 20, 7, key="cx_ten")
            st.session_state["capex_tax"] = st.number_input("Corporate Tax %", 0.0, 50.0, 25.0, 1.0, key="cx_tax") / 100
            st.session_state["capex_country"] = st.selectbox("Country", list(REF["geo_salaries"].keys()), key="cx_ctry")

        # Show computed capex summary
        installed = st.session_state["capex_machinery"] * (1 + st.session_state["capex_install_pct"] + st.session_state["capex_eng_pct"] + st.session_state["capex_contingency"])
        total_capex = st.session_state["capex_land"] + st.session_state["capex_building"] + installed + st.session_state["capex_preop"]
        st.info(f"**Total CAPEX:** ${total_capex:,.0f} | **Installed Machinery:** ${installed:,.0f} | **Equity Required:** ${total_capex * (1 - st.session_state['capex_debt_pct']):,.0f}")

        st.subheader("Revenue Assumptions for Make Scenario")
        col1, col2 = st.columns(2)
        with col1:
            st.session_state["make_revenue_annual"] = st.number_input("Annual Revenue ($)", 0, 500_000_000, 5_000_000, 100_000, key="mk_rev")
            st.session_state["make_opex_annual"] = st.number_input("Annual OPEX ($)", 0, 500_000_000, 3_500_000, 100_000, key="mk_opex")
        with col2:
            st.caption("Revenue = Selling Price × Volume")
            st.caption("OPEX = TCO annual cost from supplier analysis")

    with tab2:
        if st.button("🔧 Run CAPEX Analysis", use_container_width=True, type="primary"):
            capex_input = CapexInput(
                land_cost=st.session_state.get("capex_land", 500000),
                building_cost=st.session_state.get("capex_building", 2000000),
                machinery_cost=st.session_state.get("capex_machinery", 5000000),
                installation_pct=st.session_state.get("capex_install_pct", 0.10),
                engineering_pct=st.session_state.get("capex_eng_pct", 0.05),
                contingency_pct=st.session_state.get("capex_contingency", 0.10),
                pre_operative_expenses=st.session_state.get("capex_preop", 200000),
                initial_working_capital=st.session_state.get("capex_wc_init", 500000),
                project_life_years=st.session_state.get("capex_life", 10),
                debt_pct=st.session_state.get("capex_debt_pct", 0.60),
                interest_rate=st.session_state.get("capex_interest", 0.08),
                debt_tenure_years=st.session_state.get("capex_tenure", 7),
                corporate_tax_rate=st.session_state.get("capex_tax", 0.25),
                salvage_value_pct=st.session_state.get("capex_salvage", 0.10),
                country=st.session_state.get("capex_country", "India"),
            )
            with st.spinner("Running CAPEX model..."):
                result = CapexEngine.calculate(
                    capex_input,
                    annual_revenue=st.session_state.get("make_revenue_annual", 5000000),
                    annual_opex=st.session_state.get("make_opex_annual", 3500000),
                    volume=st.session_state.get("volume_per_year", 1000000),
                    wacc=st.session_state.get("wacc", 0.10),
                )
                st.session_state["capex_result"] = result

        cr = st.session_state.get("capex_result")
        if not cr:
            st.info("Configure CAPEX inputs and click Run.")
            return

        # KPI Cards
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Project IRR", f"{cr.project_irr:.1%}")
        col2.metric("Equity IRR", f"{cr.equity_irr:.1%}")
        col3.metric("Payback", f"{cr.payback_period_years:.1f} yrs")
        col4.metric("NPV @ WACC", f"${cr.npv_at_wacc:,.0f}")
        col5.metric("Avg DSCR", f"{cr.dscr_avg:.2f}x")

        st.metric("Levelized Mfg Cost/Unit", f"${cr.levelized_mfg_cost_per_unit:.4f}")

        # Cashflow chart
        cf_df = pd.DataFrame(cr.annual_cashflow_table)
        fig_cf = go.Figure()
        fig_cf.add_trace(go.Bar(x=cf_df["year"], y=cf_df["ebitda"], name="EBITDA", marker_color="#2ECC71"))
        fig_cf.add_trace(go.Bar(x=cf_df["year"], y=cf_df["debt_service"], name="Debt Service", marker_color="#E74C3C"))
        fig_cf.add_trace(go.Scatter(x=cf_df["year"], y=cf_df["cumulative_cf"], name="Cumulative CF", line=dict(color="#F39C12", width=3)))
        fig_cf.update_layout(title="Annual Cashflow", barmode="group", yaxis_title="USD", height=450)
        st.plotly_chart(fig_cf, use_container_width=True)

        # DSCR chart
        fig_dscr = go.Figure()
        fig_dscr.add_trace(go.Bar(x=cf_df["year"], y=cf_df["dscr"], name="DSCR", marker_color="#3498DB"))
        fig_dscr.add_hline(y=1.3, line_dash="dash", line_color="red", annotation_text="Min DSCR (1.3x)")
        fig_dscr.update_layout(title="Debt Service Coverage Ratio", yaxis_title="DSCR", height=350)
        st.plotly_chart(fig_dscr, use_container_width=True)

        st.subheader("Annual Cashflow Table")
        st.dataframe(cf_df.style.format({
            col: "${:,.0f}" for col in cf_df.columns if col not in ("year", "dscr")
        } | {"dscr": "{:.2f}x"}), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7c: CAPACITY ECONOMICS PAGE
# ═══════════════════════════════════════════════════════════════════

def page_capacity():
    st.header(" Capacity Economics")

    col1, col2, col3 = st.columns(3)
    with col1:
        cap_max = st.number_input("Max Capacity (units/yr)", 10_000, 50_000_000, 1_500_000, 50_000, key="cap_mx")
        cap_ramp1 = st.slider("Year 1 Ramp %", 20, 100, 60, 5, key="cap_r1") / 100
        cap_ramp2 = st.slider("Year 2 Ramp %", 20, 100, 80, 5, key="cap_r2") / 100
        cap_ramp3 = st.slider("Year 3+ %", 50, 100, 100, 5, key="cap_r3") / 100
    with col2:
        cap_shifts = st.selectbox("Shifts", [1, 2, 3], index=1, key="cap_sh")
        cap_hrs = st.number_input("Hours/Shift", 4.0, 12.0, 8.0, 0.5, key="cap_hr")
        cap_days = st.number_input("Days/Year", 200, 365, 300, 5, key="cap_dy")
    with col3:
        cap_ot_prem = st.slider("Overtime Premium %", 0, 200, 50, 10, key="cap_otp") / 100
        cap_ot_thresh = st.slider("OT Threshold %", 50, 100, 85, 5, key="cap_ott") / 100
        cap_idle = st.number_input("Idle Cost ($/hr)", 0.0, 500.0, 50.0, 10.0, key="cap_idle_v")
        demand_growth = st.number_input("Demand Growth %", -20.0, 50.0, 5.0, 1.0, key="cap_dg") / 100

    if st.button(" Run Capacity Analysis", use_container_width=True, type="primary"):
        cap_input = CapacityInput(
            max_capacity_units_per_year=cap_max,
            ramp_year1_pct=cap_ramp1,
            ramp_year2_pct=cap_ramp2,
            ramp_year3_pct=cap_ramp3,
            num_shifts=cap_shifts,
            hours_per_shift=cap_hrs,
            days_per_year=cap_days,
            overtime_premium_pct=cap_ot_prem,
            overtime_threshold_pct=cap_ot_thresh,
            idle_cost_per_hour=cap_idle,
        )

        # Get base unit cost from TCO result if available
        result = st.session_state.get("result")
        base_cost = result.suppliers[0].tco_per_unit_usd if result and result.suppliers else 0.50

        with st.spinner("Modelling capacity..."):
            cap_result = CapacityEngine.calculate(
                cap_input, st.session_state.get("volume_per_year", 1000000),
                st.session_state.get("project_years", 5), base_cost, demand_growth,
            )
            st.session_state["cap_result"] = cap_result

    cr = st.session_state.get("cap_result")
    if not cr:
        st.info("Configure and run capacity analysis.")
        return

    # KPIs
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Idle Cost", f"${cr.idle_cost_total:,.0f}")
    col2.metric("Total Overtime Cost", f"${cr.overtime_cost_total:,.0f}")
    col3.metric("Bottleneck Year", f"Year {cr.bottleneck_year}" if cr.bottleneck_year else "None")

    df_cap = pd.DataFrame(cr.yearly_utilization)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_cap["year"], y=df_cap["demand"], name="Demand", marker_color="#3498DB"))
    fig.add_trace(go.Bar(x=df_cap["year"], y=df_cap["effective_capacity"], name="Eff. Capacity", marker_color="#95A5A6"))
    fig.add_trace(go.Scatter(x=df_cap["year"], y=df_cap["utilization_pct"], name="Utilization %", yaxis="y2",
                             line=dict(color="#E74C3C", width=3), mode="lines+markers"))
    fig.update_layout(title="Capacity vs Demand", barmode="group", yaxis_title="Units",
                      yaxis2=dict(title="Utilization %", overlaying="y", side="right", range=[0, 110]), height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Unit cost uplift
    df_up = pd.DataFrame(cr.effective_unit_cost_uplift)
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=df_up["year"], y=df_up["unit_cost_uplift"], name="Cost Uplift", marker_color="#F39C12"))
    fig2.update_layout(title="Unit Cost Uplift from Under-Utilization", yaxis_title="$/Unit", height=350)
    st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(df_cap, use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7d: REVENUE & PROFIT PAGE
# ═══════════════════════════════════════════════════════════════════

def page_revenue():
    st.header(" Revenue & Profit Model")

    col1, col2, col3 = st.columns(3)
    with col1:
        selling_price = st.number_input("Selling Price ($/unit)", 0.01, 1000.0, 1.50, 0.01, key="rev_sp")
        price_erosion = st.number_input("Price Erosion %/yr", 0.0, 30.0, 2.0, 0.5, key="rev_pe") / 100
        demand_growth = st.number_input("Demand Growth %/yr", -20.0, 50.0, 5.0, 1.0, key="rev_dg") / 100
    with col2:
        fixed_selling = st.number_input("Fixed Selling Expenses ($/yr)", 0, 10_000_000, 100_000, 10_000, key="rev_fse")
        var_selling = st.number_input("Variable Selling %", 0.0, 30.0, 3.0, 0.5, key="rev_vs") / 100
        fixed_costs = st.number_input("Other Fixed Costs ($/yr)", 0, 50_000_000, 200_000, 10_000, key="rev_fc")
    with col3:
        dep_annual = st.number_input("Depreciation ($/yr)", 0, 50_000_000, 0, 10_000, key="rev_dep")
        interest_annual = st.number_input("Interest ($/yr)", 0, 20_000_000, 0, 10_000, key="rev_int")
        tax_rate = st.number_input("Tax Rate %", 0.0, 50.0, 25.0, 1.0, key="rev_tax") / 100

    if st.button(" Run Revenue Model", use_container_width=True, type="primary"):
        result = st.session_state.get("result")
        tco = result.suppliers[0].tco_per_unit_usd if result and result.suppliers else 0.50

        rev_input = RevenueInput(
            selling_price_per_unit=selling_price, price_erosion_pct=price_erosion,
            demand_growth_pct=demand_growth, fixed_selling_expenses=fixed_selling,
            variable_selling_pct=var_selling,
        )
        with st.spinner("Building P&L..."):
            rev_result = RevenueEngine.calculate(
                rev_input, st.session_state.get("volume_per_year", 1000000),
                tco, fixed_costs, st.session_state.get("project_years", 5),
                dep_annual, interest_annual, tax_rate,
            )
            st.session_state["rev_result"] = rev_result

    rr = st.session_state.get("rev_result")
    if not rr:
        st.info("Configure revenue inputs and run.")
        return

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Breakeven Volume", f"{rr.breakeven_volume:,}")
    col2.metric("Avg CM %", f"{rr.avg_contribution_margin:.1f}%")
    col3.metric("Avg EBITDA %", f"{rr.avg_ebitda_margin:.1f}%")
    col4.metric("Year 1 Net Profit", f"${rr.yearly_pnl[0]['net_profit']:,.0f}" if rr.yearly_pnl else "N/A")

    df_pnl = pd.DataFrame(rr.yearly_pnl)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df_pnl["year"], y=df_pnl["revenue"], name="Revenue", marker_color="#2ECC71"))
    fig.add_trace(go.Bar(x=df_pnl["year"], y=df_pnl["cogs"], name="COGS", marker_color="#E74C3C"))
    fig.add_trace(go.Scatter(x=df_pnl["year"], y=df_pnl["net_profit"], name="Net Profit",
                             line=dict(color="#F39C12", width=3), mode="lines+markers"))
    fig.update_layout(title="Revenue vs COGS & Net Profit", barmode="group", yaxis_title="USD", height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Waterfall for year 1
    if rr.yearly_pnl:
        yr1 = rr.yearly_pnl[0]
        wf_cats = ["Revenue", "COGS", "Var. Selling", "Fixed Selling", "Fixed Costs", "Depreciation", "Interest", "Tax", "Net Profit"]
        wf_vals = [yr1["revenue"], -yr1["cogs"], -(yr1["revenue"] * st.session_state.get("rev_vs", 0.03)),
                   -st.session_state.get("rev_fse", 100000), -st.session_state.get("rev_fc", 200000),
                   -st.session_state.get("rev_dep", 0), -st.session_state.get("rev_int", 0),
                   -yr1["tax"], yr1["net_profit"]]
        wf_measures = ["absolute"] + ["relative"] * 7 + ["total"]
        fig_wf = go.Figure(go.Waterfall(x=wf_cats, y=wf_vals, measure=wf_measures,
                                        connector={"line": {"color": "rgb(63,63,63)"}},
                                        text=[f"${v:,.0f}" for v in wf_vals], textposition="outside"))
        fig_wf.update_layout(title="Year 1 P&L Waterfall", yaxis_title="USD", height=450)
        st.plotly_chart(fig_wf, use_container_width=True)

    # Cumulative cashflow
    fig_cum = go.Figure()
    fig_cum.add_trace(go.Scatter(x=list(range(1, len(rr.cumulative_cashflow) + 1)), y=rr.cumulative_cashflow,
                                 fill="tozeroy", line=dict(color="#3498DB", width=2)))
    fig_cum.add_hline(y=0, line_dash="dash", line_color="red")
    fig_cum.update_layout(title="Cumulative Cashflow", xaxis_title="Year", yaxis_title="USD", height=350)
    st.plotly_chart(fig_cum, use_container_width=True)

    st.dataframe(df_pnl.style.format({
        col: "${:,.0f}" for col in df_pnl.columns if col not in ("year", "volume", "price", "contribution_margin_pct", "ebitda_margin_pct")
    } | {"price": "${:.4f}", "contribution_margin_pct": "{:.1f}%", "ebitda_margin_pct": "{:.1f}%"}),
        use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7e: MONTE CARLO PAGE
# ═══════════════════════════════════════════════════════════════════

def page_monte_carlo():
    st.header(" Monte Carlo Simulation")

    result = st.session_state.get("result")
    if not result or not result.suppliers:
        st.warning("Run base TCO calculation first from the Results page.")
        return

    st.subheader("Distribution Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_sims = st.number_input("Simulations", 500, 20000, 5000, 500, key="mc_n")
        resin_cv = st.slider("Resin Price CoV", 0.05, 0.50, 0.15, 0.05, key="mc_rcv")
        fx_std = st.slider("FX Std %", 0.02, 0.30, 0.10, 0.02, key="mc_fx")
    with col2:
        demand_min = st.slider("Demand Min %", 0.40, 1.0, 0.70, 0.05, key="mc_dmin")
        demand_max = st.slider("Demand Max %", 1.0, 2.0, 1.30, 0.05, key="mc_dmax")
        freight_min = st.slider("Freight Min %", 0.50, 1.0, 0.80, 0.05, key="mc_fmin")
    with col3:
        freight_max = st.slider("Freight Max %", 1.0, 2.0, 1.40, 0.05, key="mc_fmax")
        scrap_a = st.number_input("Scrap Beta α", 0.5, 10.0, 2.0, 0.5, key="mc_sa")
        scrap_b = st.number_input("Scrap Beta β", 5.0, 100.0, 50.0, 5.0, key="mc_sb")

    if st.button(" Run Monte Carlo (may take 30-60s)", use_container_width=True, type="primary"):
        mc_config = MonteCarloConfig(
            num_simulations=n_sims, resin_price_cv=resin_cv, fx_rate_std_pct=fx_std,
            demand_min_pct=demand_min, demand_mode_pct=1.0, demand_max_pct=demand_max,
            freight_min_pct=freight_min, freight_max_pct=freight_max,
            scrap_alpha=scrap_a, scrap_beta=scrap_b,
        )

        # Build supplier inputs from session state
        suppliers = [build_supplier_input(i) for i in range(st.session_state.num_suppliers)]
        co2_per_unit = st.session_state.get("co2_factor", 2.0) * st.session_state.get("sup_0_usage_kg", 0.05)
        project = ProjectInput(
            project_name=st.session_state.project_name, product_name=st.session_state.product_name,
            volume_per_year=st.session_state.volume_per_year, project_years=st.session_state.project_years,
            suppliers=suppliers,
            inflation=InflationInput(
                material_escalation_pct=st.session_state.get("mat_esc", 0.03),
                labor_escalation_pct=st.session_state.get("lab_esc", 0.04),
                energy_escalation_pct=st.session_state.get("eng_esc", 0.03),
                freight_escalation_pct=st.session_state.get("frt_esc", 0.02),
            ),
            carbon=CarbonInput(co2_per_unit_kg=co2_per_unit,
                               carbon_price_per_ton=st.session_state.get("carbon_price", 50),
                               cbam_applicable=st.session_state.get("cbam", False)),
            financial=FinancialInput(wacc=st.session_state.get("wacc", 0.10),
                                    working_capital_days=st.session_state.get("wc_days", 60),
                                    payment_terms_days=st.session_state.get("payment_terms", 30)),
        )
        with st.spinner(f"Running {n_sims:,} simulations..."):
            np.random.seed(42)
            mc_results = MonteCarloEngine.run_simulation(suppliers, project, mc_config)
            st.session_state["mc_results"] = mc_results

    mc = st.session_state.get("mc_results")
    if not mc:
        return

    # Summary KPIs
    st.subheader("Simulation Results")
    cols = st.columns(len(mc))
    for idx, mr in enumerate(mc):
        with cols[idx]:
            st.markdown(f"**{mr.supplier_name}**")
            st.metric("P50 (Median)", f"${mr.tco_p50:.4f}/unit")
            st.metric("P10 – P90 Range", f"${mr.tco_p10:.4f} – ${mr.tco_p90:.4f}")
            st.metric("Prob Cheapest", f"{mr.prob_cheapest:.0%}")
            st.metric("Risk-Adj NPV", f"${mr.risk_adjusted_npv:,.0f}")

    # Histogram overlay
    fig_hist = go.Figure()
    colors = ["#2ECC71", "#3498DB", "#E74C3C", "#F39C12", "#9B59B6"]
    for idx, mr in enumerate(mc):
        # Subsample for plotting speed
        data = mr.histogram_data[:2000] if len(mr.histogram_data) > 2000 else mr.histogram_data
        fig_hist.add_trace(go.Histogram(x=data, name=mr.supplier_name,
                                        opacity=0.6, nbinsx=60,
                                        marker_color=colors[idx % len(colors)]))
    fig_hist.update_layout(title="TCO/Unit Distribution", barmode="overlay",
                           xaxis_title="TCO per Unit (USD)", yaxis_title="Frequency", height=500)
    st.plotly_chart(fig_hist, use_container_width=True)

    # Probability box plot
    fig_box = go.Figure()
    for idx, mr in enumerate(mc):
        fig_box.add_trace(go.Box(y=mr.histogram_data[:2000], name=mr.supplier_name,
                                 marker_color=colors[idx % len(colors)]))
    fig_box.update_layout(title="TCO Distribution by Supplier", yaxis_title="TCO/Unit (USD)", height=400)
    st.plotly_chart(fig_box, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7f: STRATEGY SCENARIOS PAGE
# ═══════════════════════════════════════════════════════════════════

def page_strategy():
    st.header(" Strategy Scenarios")

    result = st.session_state.get("result")
    if not result or not result.suppliers:
        st.warning("Run base TCO calculation first.")
        return

    st.subheader("Scenario Builder")
    st.markdown("Compare strategic sourcing options: geo arbitrage, make-vs-buy, nearshoring, automation.")

    # Quick scenarios
    base_best = next((s for s in result.suppliers if s.supplier_name == result.recommended_supplier), result.suppliers[0])

    scenarios_data: list[dict] = []
    scenarios_data.append({
        "scenario": "🏆 Current Best (Baseline)",
        "tco_per_unit": base_best.tco_per_unit_usd,
        "npv": base_best.npv_tco_usd,
        "risk": "Baseline",
        "description": f"{base_best.supplier_name} ({base_best.country})",
    })

    # Build what-if scenarios from existing suppliers
    for sup in result.suppliers:
        if sup.supplier_name != base_best.supplier_name:
            delta = ((sup.tco_per_unit_usd - base_best.tco_per_unit_usd) / base_best.tco_per_unit_usd) * 100
            scenarios_data.append({
                "scenario": f"📍 Source from {sup.country}",
                "tco_per_unit": sup.tco_per_unit_usd,
                "npv": sup.npv_tco_usd,
                "risk": f"{delta:+.1f}% vs baseline",
                "description": f"{sup.supplier_name}",
            })

    # Make-vs-Buy scenario
    cr = st.session_state.get("capex_result")
    if cr:
        scenarios_data.append({
            "scenario": " In-House (Make)",
            "tco_per_unit": cr.levelized_mfg_cost_per_unit,
            "npv": cr.npv_at_wacc,
            "risk": f"IRR={cr.project_irr:.1%}, Payback={cr.payback_period_years:.1f}yr",
            "description": "Full CAPEX investment",
        })

    # Automation scenario (20% labor reduction, 15% capex increase)
    auto_tco = base_best.tco_per_unit_usd
    labor_share = sum(i.per_unit_cost for i in base_best.cost_tree if i.category == "Labor") / auto_tco if auto_tco > 0 else 0
    auto_saving = labor_share * 0.20
    auto_tco_adj = auto_tco * (1 - auto_saving + 0.02)  # net: less labor, more depreciation
    scenarios_data.append({
        "scenario": " Automation Investment",
        "tco_per_unit": auto_tco_adj,
        "npv": auto_tco_adj * result.volume_per_year * result.project_years * 0.8,
        "risk": f"{((auto_tco_adj - auto_tco) / auto_tco * 100):+.1f}% vs baseline",
        "description": "20% labor reduction, 2% capex overhead",
    })

    # Resin substitution scenario
    resin_share = sum(i.per_unit_cost for i in base_best.cost_tree if i.category == "Material") / auto_tco if auto_tco > 0 else 0
    sub_tco = auto_tco * (1 - resin_share * 0.10)  # 10% cheaper resin
    scenarios_data.append({
        "scenario": " Resin Substitution",
        "tco_per_unit": sub_tco,
        "npv": sub_tco * result.volume_per_year * result.project_years * 0.8,
        "risk": f"{((sub_tco - auto_tco) / auto_tco * 100):+.1f}% vs baseline",
        "description": "Switch to 10% cheaper alternative resin",
    })

    df_scen = pd.DataFrame(scenarios_data)
    st.dataframe(df_scen.style.format({"tco_per_unit": "${:.4f}", "npv": "${:,.0f}"}),
                 use_container_width=True, hide_index=True)

    # Scenario comparison bar chart
    fig = go.Figure()
    colors_scen = ["#28A745" if i == 0 else "#3498DB" for i in range(len(df_scen))]
    fig.add_trace(go.Bar(x=df_scen["scenario"], y=df_scen["tco_per_unit"],
                         marker_color=colors_scen,
                         text=[f"${t:.4f}" for t in df_scen["tco_per_unit"]], textposition="auto"))
    fig.add_hline(y=base_best.tco_per_unit_usd, line_dash="dash", line_color="red",
                  annotation_text="Baseline")
    fig.update_layout(title="Strategy Scenario Comparison", yaxis_title="TCO/Unit (USD)", height=450)
    st.plotly_chart(fig, use_container_width=True)

    # Tornado: what moves TCO the most across scenarios
    if result.sensitivity:
        st.subheader("Key Cost Drivers (Sensitivity)")
        top5 = result.sensitivity[:5]
        fig_t = go.Figure()
        params = [s.parameter for s in reversed(top5)]
        swings = [s.swing for s in reversed(top5)]
        fig_t.add_trace(go.Bar(y=params, x=swings, orientation="h", marker_color="#E74C3C",
                               text=[f"${s:.5f}" for s in swings], textposition="auto"))
        fig_t.update_layout(title="Top 5 TCO Drivers (Swing)", xaxis_title="USD/Unit Swing", height=350)
        st.plotly_chart(fig_t, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 7g: BOARD-LEVEL DASHBOARD
# ═══════════════════════════════════════════════════════════════════

def page_board():
    st.header("Dashboard – Executive Summary")

    result = st.session_state.get("result")
    if not result or not result.suppliers:
        st.warning("Run base TCO calculation first from the Results page.")
        return

    best_sup = next((s for s in result.suppliers if s.supplier_name == result.recommended_supplier), result.suppliers[0])

    # ── 1. Executive KPIs ──
    st.subheader("Key Investment Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric(" Volume/Year", f"{result.volume_per_year:,}")
    col2.metric(" Recommended", best_sup.supplier_name)
    col3.metric(" TCO/Unit", f"${best_sup.tco_per_unit_usd:.4f}")
    col4.metric(" Annual TCO", f"${best_sup.annual_tco_usd:,.0f}")
    col5.metric(" NPV Savings", f"${result.total_savings_vs_worst:,.0f}")

    cr = st.session_state.get("capex_result")
    if cr:
        st.divider()
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(" Make IRR", f"{cr.project_irr:.1%}")
        col2.metric(" Payback", f"{cr.payback_period_years:.1f} yrs")
        col3.metric(" DSCR", f"{cr.dscr_avg:.2f}x")
        col4.metric(" Levelized Cost", f"${cr.levelized_mfg_cost_per_unit:.4f}/unit")

    # ── 2. Cost Tree Waterfall ──
    st.divider()
    st.subheader("Cost Structure Waterfall")
    categories = [item.category for item in best_sup.cost_tree]
    values = [item.per_unit_cost for item in best_sup.cost_tree]
    fig_wf = go.Figure(go.Waterfall(
        x=categories + ["Total TCO"], y=values + [best_sup.tco_per_unit_usd],
        measure=["relative"] * len(values) + ["total"],
        text=[f"${v:.4f}" for v in values] + [f"${best_sup.tco_per_unit_usd:.4f}"],
        textposition="outside",
        connector={"line": {"color": "rgb(63,63,63)"}},
        increasing={"marker": {"color": "#E74C3C"}},
        decreasing={"marker": {"color": "#2ECC71"}},
        totals={"marker": {"color": "#3498DB"}},
    ))
    fig_wf.update_layout(title=f"TCO Waterfall – {best_sup.supplier_name}", yaxis_title="USD/Unit", height=500)
    st.plotly_chart(fig_wf, use_container_width=True)

    # ── 3. ROI Summary ──
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Supplier Scorecard")
        scorecard_data: list[dict] = []
        for sup in result.suppliers:
            risk_pct = sum(i.pct_of_total for i in sup.cost_tree if i.category == "Risk")
            quality_pct = sum(i.pct_of_total for i in sup.cost_tree if i.category == "Quality")
            freight_pct = sum(i.pct_of_total for i in sup.cost_tree if i.category == "Freight")
            cost_score = max(0, 100 - (sup.tco_per_unit_usd / best_sup.tco_per_unit_usd - 1) * 200)
            risk_score = max(0, 100 - risk_pct * 5)
            quality_score = max(0, 100 - quality_pct * 5)
            logistics_score = max(0, 100 - freight_pct * 3)
            overall = cost_score * 0.40 + risk_score * 0.25 + quality_score * 0.20 + logistics_score * 0.15
            scorecard_data.append({
                "Supplier": sup.supplier_name, "Country": sup.country,
                "Cost Score": round(cost_score, 0), "Risk Score": round(risk_score, 0),
                "Quality Score": round(quality_score, 0), "Logistics Score": round(logistics_score, 0),
                "Overall": round(overall, 0), "Warnings": len(sup.warnings),
            })
        df_sc = pd.DataFrame(scorecard_data)
        st.dataframe(df_sc, use_container_width=True, hide_index=True)

    with col2:
        st.subheader("Risk Heatmap")
        risk_categories = ["Supply Disruption", "Quality Escape", "FX Volatility", "Political", "IP Risk"]
        risk_data: list[list[float]] = []
        supplier_names: list[str] = []
        for sup_input_idx in range(st.session_state.get("num_suppliers", 2)):
            try:
                sinp = build_supplier_input(sup_input_idx)
                supplier_names.append(sinp.supplier_name)
                risk_data.append([
                    sinp.risk.supply_disruption_prob * 100,
                    sinp.risk.quality_escape_prob * 100,
                    sinp.risk.fx_volatility_pct * 100,
                    sinp.risk.political_risk_premium_pct * 100,
                    sinp.risk.ip_risk_premium_pct * 100,
                ])
            except Exception:
                continue

        if risk_data:
            fig_hm = go.Figure(data=go.Heatmap(
                z=risk_data, x=risk_categories, y=supplier_names,
                colorscale="RdYlGn_r", text=[[f"{v:.1f}%" for v in row] for row in risk_data],
                texttemplate="%{text}", hovertemplate="Supplier: %{y}<br>Risk: %{x}<br>Level: %{z:.1f}%<extra></extra>",
            ))
            fig_hm.update_layout(title="Risk Heat Map (%)", height=300)
            st.plotly_chart(fig_hm, use_container_width=True)

    # ── 4. Cashflow Chart ──
    st.divider()
    st.subheader("NPV Cashflow Projection")
    wacc = st.session_state.get("wacc", 0.10)
    avg_esc = (st.session_state.get("mat_esc", 0.03) + st.session_state.get("lab_esc", 0.04) +
               st.session_state.get("eng_esc", 0.03) + st.session_state.get("frt_esc", 0.02)) / 4
    years = list(range(1, result.project_years + 1))
    cf_data: dict[str, list[float]] = {}
    for sup in result.suppliers:
        cfs = []
        for yr in years:
            esc_cost = sup.annual_tco_usd * ((1 + avg_esc) ** yr)
            disc_cost = esc_cost / ((1 + wacc) ** yr)
            cfs.append(disc_cost)
        cf_data[sup.supplier_name] = cfs

    fig_cf = go.Figure()
    colors_cf = ["#2ECC71", "#3498DB", "#E74C3C", "#F39C12", "#9B59B6"]
    for idx, (name, cfs) in enumerate(cf_data.items()):
        fig_cf.add_trace(go.Scatter(x=years, y=cfs, mode="lines+markers",
                                    name=name, line=dict(color=colors_cf[idx % len(colors_cf)], width=2)))
    fig_cf.update_layout(title="Discounted Annual TCO by Supplier", xaxis_title="Year",
                         yaxis_title="Discounted Cost (USD)", height=400)
    st.plotly_chart(fig_cf, use_container_width=True)

    # ── 5. Auto-Generated Insights ──
    st.divider()
    st.subheader(" Key Strategic Insights")

    insights: list[str] = []

    # Insight 1: Cost leader
    cost_pcts = {s.supplier_name: s.tco_per_unit_usd for s in result.suppliers}
    if len(cost_pcts) > 1:
        sorted_sups = sorted(cost_pcts.items(), key=lambda x: x[1])
        savings_pct = (sorted_sups[-1][1] - sorted_sups[0][1]) / sorted_sups[-1][1] * 100
        insights.append(
            f"**Cost Leadership:** {sorted_sups[0][0]} delivers {savings_pct:.1f}% lower TCO/unit "
            f"(${sorted_sups[0][1]:.4f}) vs {sorted_sups[-1][0]} (${sorted_sups[-1][1]:.4f}), "
            f"saving ${result.total_savings_vs_worst:,.0f} over the NPV horizon."
        )

    # Insight 2: Biggest cost driver
    if result.sensitivity:
        top_driver = result.sensitivity[0]
        insights.append(
            f"**Top Risk Factor:** {top_driver.parameter} has the highest sensitivity swing "
            f"(${top_driver.swing:.5f}/unit). A {top_driver.parameter} shock could shift annual TCO by "
            f"${top_driver.swing * result.volume_per_year:,.0f}."
        )

    # Insight 3: Make vs Buy
    if cr:
        make_cost = cr.levelized_mfg_cost_per_unit
        buy_cost = best_sup.tco_per_unit_usd
        if make_cost < buy_cost:
            insights.append(
                f"**Make-vs-Buy:** In-house production at ${make_cost:.4f}/unit is {((buy_cost - make_cost) / buy_cost * 100):.1f}% cheaper than buying. "
                f"Project IRR of {cr.project_irr:.1%} with {cr.payback_period_years:.1f}-year payback supports the investment thesis."
            )
        else:
            insights.append(
                f"**Make-vs-Buy:** Outsourcing at ${buy_cost:.4f}/unit beats in-house (${make_cost:.4f}/unit) by "
                f"{((make_cost - buy_cost) / buy_cost * 100):.1f}%. Recommend continuing to source externally."
            )

    # Monte Carlo insight
    mc = st.session_state.get("mc_results")
    if mc and len(mc) > 1:
        best_mc = max(mc, key=lambda m: m.prob_cheapest)
        insights.append(
            f"**Stochastic Analysis:** Under Monte Carlo simulation, {best_mc.supplier_name} has "
            f"{best_mc.prob_cheapest:.0%} probability of being cheapest (P50: ${best_mc.tco_p50:.4f}, "
            f"P90: ${best_mc.tco_p90:.4f})."
        )

    if not insights:
        insights.append("Run all analyses (TCO, CAPEX, Monte Carlo) to generate comprehensive strategic insights.")

    for i, insight in enumerate(insights, 1):
        st.markdown(f"{i}. {insight}")

    # ── 6. Export ──
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        all_rows = []
        for sup in result.suppliers:
            for item in sup.cost_tree:
                all_rows.append({"Supplier": sup.supplier_name, "Country": sup.country,
                                 "Category": item.category, "Annual ($)": item.annual_cost,
                                 "Per Unit ($)": item.per_unit_cost, "% Total": item.pct_of_total})
        export_df = pd.DataFrame(all_rows)
        st.download_button(" Export Full Cost Tree (CSV)", export_df.to_csv(index=False),
                           "board_cost_tree.csv", "text/csv", use_container_width=True)
    with col2:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Cost Tree")
            df_sc.to_excel(writer, index=False, sheet_name="Scorecard")
            if result.sensitivity:
                pd.DataFrame([s.model_dump() for s in result.sensitivity]).to_excel(writer, index=False, sheet_name="Sensitivity")
        buf.seek(0)
        st.download_button(" Export Board Pack (Excel)", buf.getvalue(), "board_pack.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 8: MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    if not check_auth():
        return
    init_state()
    page = sidebar()

    page_map = {
        " Project Setup": page_project_setup,
        " Product & Material": page_product_material,
        " Suppliers": page_suppliers,
        " Freight & Duties": page_freight_duties,
        " Tooling & Risk": page_tooling_risk,
        " Results Dashboard": page_results,
        " Scenario Compare": page_scenario,
        " Sensitivity": page_sensitivity,
        " Make vs Buy (CAPEX)": page_capex,
        " Capacity Economics": page_capacity,
        " Revenue & Profit": page_revenue,
        " Monte Carlo": page_monte_carlo,
        " Strategy Scenarios": page_strategy,
        " Dashboard": page_board,
    }
    page_map.get(page, page_project_setup)()


if __name__ == "__main__":
    main()