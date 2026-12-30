"""Typed configuration loader for the Hong Kong A&E Surge Prediction Engine."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field

HKT = ZoneInfo("Asia/Hong_Kong")


class ApiEndpoints(BaseModel):
    ha_ae_v2_json: str
    ha_ae_v1_json: str
    hko_rhrread_json: str
    hko_warnsum_json: str
    epd_aqhi_json: str
    epd_aqhi_rss_xml: str
    chp_flu_express_csv: str


class ClusterConfig(BaseModel):
    cluster_code: str
    cluster_name: str
    region: str
    insured_member_share: float = Field(gt=0.0, le=1.0)
    private_clinic_density: float = Field(gt=0.0)


class HospitalConfig(BaseModel):
    hospital_code: str
    hospital_name: str
    short_name: str
    aliases: list[str]
    cluster_code: str
    district: str
    region: str
    lat: float
    lon: float
    hko_station: str
    aqhi_station: str
    roadside_aqhi_station: str | None = None
    acute_bed_tier: str
    baseline_wait_hours: float = Field(gt=0.0)
    elderly_share_pct: float = Field(gt=0.0, le=100.0)
    private_diversion_elasticity: float = Field(gt=0.0)


class SpilloverEdge(BaseModel):
    source: str
    target: str
    weight: float = Field(gt=0.0, le=1.0)
    edge_type: str
    corridor: str


class ActuarialDefaults(BaseModel):
    insured_portfolio_lives: int = Field(default=100000, gt=0)
    baseline_daily_outpatient_incidence_per_10k: float = Field(default=14.5, gt=0.0)
    private_gp_unit_cost_hkd: float = Field(default=520.0, gt=0.0)
    private_hospital_opd_unit_cost_hkd: float = Field(default=2400.0, gt=0.0)
    telemedicine_unit_cost_hkd: float = Field(default=340.0, gt=0.0)
    channel_split_gp: float = Field(default=0.58, ge=0.0, le=1.0)
    channel_split_private_opd: float = Field(default=0.24, ge=0.0, le=1.0)
    channel_split_telemedicine: float = Field(default=0.18, ge=0.0, le=1.0)
    max_diversion_uplift_pct: float = Field(default=48.0, gt=0.0)
    telemedicine_deflection_rate: float = Field(default=0.30, ge=0.0, le=1.0)


class TopologyConfig(BaseModel):
    timezone: str = "Asia/Hong_Kong"
    snapshot_interval_minutes: int = 30
    surge_threshold_moderate_hours: float = 3.0
    surge_threshold_critical_hours: float = 6.0
    spillover_trigger_hours: float = 4.0
    api_endpoints: ApiEndpoints
    clusters: list[ClusterConfig]
    hospitals: list[HospitalConfig]
    spillover_edges: list[SpilloverEdge]
    actuarial_defaults: ActuarialDefaults

    def hospital_by_code(self) -> dict[str, HospitalConfig]:
        return {h.hospital_code: h for h in self.hospitals}

    def alias_to_code(self) -> dict[str, str]:
        mapping: dict[str, str] = {}
        for h in self.hospitals:
            mapping[h.hospital_code.lower()] = h.hospital_code
            mapping[h.hospital_name.lower().strip()] = h.hospital_code
            mapping[h.short_name.lower().strip()] = h.hospital_code
            for alias in h.aliases:
                mapping[alias.lower().strip()] = h.hospital_code
        return mapping

    def cluster_by_code(self) -> dict[str, ClusterConfig]:
        return {c.cluster_code: c for c in self.clusters}


def get_project_root() -> Path:
    """Resolve the repository root directory."""
    here = Path(__file__).resolve()
    for parent in [here.parent.parent.parent, Path.cwd()]:
        if (parent / "config" / "hospital_topology.yaml").exists():
            return parent
    return here.parent.parent.parent


class ProjectPaths(BaseModel):
    root: Path
    config_file: Path
    sql_dir: Path
    data_raw_dir: Path
    data_bootstrap_dir: Path
    data_warehouse_dir: Path
    duckdb_path: Path
    data_powerbi_dir: Path
    models_dir: Path
    docs_dir: Path
    docs_data_dir: Path

    @classmethod
    def from_root(cls, root: Path | None = None) -> ProjectPaths:
        base = (root or get_project_root()).resolve()
        return cls(
            root=base,
            config_file=base / "config" / "hospital_topology.yaml",
            sql_dir=base / "sql",
            data_raw_dir=base / "data" / "raw",
            data_bootstrap_dir=base / "data" / "bootstrap",
            data_warehouse_dir=base / "data" / "warehouse",
            duckdb_path=base / "data" / "warehouse" / "hk_ae_surge.duckdb",
            data_powerbi_dir=base / "data" / "powerbi",
            models_dir=base / "models" / "artifacts",
            docs_dir=base / "docs",
            docs_data_dir=base / "docs" / "data",
        )

    def ensure_dirs(self) -> None:
        for d in (
            self.data_raw_dir,
            self.data_bootstrap_dir,
            self.data_warehouse_dir,
            self.data_powerbi_dir,
            self.models_dir,
            self.docs_dir,
            self.docs_data_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=4)
def load_topology(config_path: Path | None = None) -> TopologyConfig:
    path = config_path or ProjectPaths.from_root().config_file
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return TopologyConfig.model_validate(raw)
