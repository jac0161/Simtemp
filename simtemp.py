from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd


@dataclass
class ModelParams:
    # Refrigeration
    t_set_c: float = 30.0
    cooling_max_w: float = 10_000.0
    hysteresis_c: float = 2.0
    control_substeps_per_hour: int = 6
    min_on_time_min: float = 15.0
    min_off_time_min: float = 15.0

    # Container thermal properties (initial values, calibrate with real data)
    # Typical for 40' reefer with 5x100kW inverters + 630kVA transformer + MV cells
    ua_w_per_k: float = 55.0
    c_th_j_per_k: float = 2_000_000.0

    # Solar gain via sol-air temperature (ISO 13791 / ASHRAE approach)
    # T_sol_air = T_amb + alpha * GHI * solar_shading_factor / h_ext
    # Q_env = UA_ins * (T_sol_air - T_int)
    alpha: float = 0.65
    solar_shading_factor: float = 0.85

    # Wind-driven exterior convection
    use_wind_convection: bool = True
    a_ext_m2: float = 130.0
    h_ext_natural_w_m2k: float = 8.0
    k_wind_w_m2k_per_ms: float = 4.0

    # Ventilation
    use_ventilation: bool = False
    ventilation_flow_m3h: float = 680.0  # Standard flow rate [m³/h]
    # UA_vent = rho_air * cp_air * Q_vol = 1.2 kg/m³ * 1005 J/(kg·K) * (Q_m3h/3600) [W/K]

    # Initial indoor temperature
    t_init_c: float = 30.0

    # Inverter nominal power (used if no hourly inverter power column is provided)
    inverter_nominal_power_w: float = 12_000.0

    # Standby heat emitted by inverter when there is no PV production (W)
    inverter_standby_heat_w: float = 50.0


@dataclass
class ColumnMap:
    time: str
    t_amb_c: str
    ghi_w_m2: str
    dni_w_m2: Optional[str]
    beam_hor_w_m2: Optional[str]
    wind_m_s: Optional[str]
    p_inv_w: Optional[str]
    eta_inv_pct: str


def _find_first_match(columns: list[str], candidates: list[str]) -> Optional[str]:
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]

    for c in columns:
        cl = c.lower()
        if any(token in cl for token in candidates):
            return c
    return None


def infer_column_map(df: pd.DataFrame) -> ColumnMap:
    cols = list(df.columns)

    time_col = _find_first_match(cols, ["fecha", "datetime", "date", "time", "timestamp"])
    t_amb_col = _find_first_match(cols, ["tamb", "ta", "t_amb", "ambient", "temp"])
    ghi_col = _find_first_match(cols, ["globhor", "globinc", "ghi", "g(i)", "globrad", "irradiance", "radiation"])
    dni_col = _find_first_match(cols, ["dni", "direct normal", "bn", "bni"])
    beam_hor_col = _find_first_match(cols, ["beamhor", "beam horizontal", "b_hor"])
    wind_col = _find_first_match(cols, ["windvel", "windspeed", "wind_vel", "wind", "viento"])
    p_inv_col = _find_first_match(cols, ["e_grid", "earray", "p_inv", "inverter power", "pinv", "p_ac", "ac power", "pac"])
    eta_col = _find_first_match(cols, ["effinvr", "effinvb", "eta", "efficiency", "eff", "inv_eff", "rendimiento"])

    missing = []
    if time_col is None:
        missing.append("time")
    if t_amb_col is None:
        missing.append("t_amb_c")
    if ghi_col is None:
        missing.append("ghi_w_m2")
    if eta_col is None:
        missing.append("eta_inv_pct")

    if missing:
        raise ValueError(
            "No se pudieron inferir columnas obligatorias: "
            + ", ".join(missing)
            + ". Usa --columns-json para mapearlas manualmente."
        )

    return ColumnMap(
        time=time_col,
        t_amb_c=t_amb_col,
        ghi_w_m2=ghi_col,
        dni_w_m2=dni_col,
        beam_hor_w_m2=beam_hor_col,
        wind_m_s=wind_col,
        p_inv_w=p_inv_col,
        eta_inv_pct=eta_col,
    )


def load_input_dataframe(input_path: Path) -> pd.DataFrame:
    text_head = input_path.read_text(encoding="latin-1", errors="ignore").splitlines()
    is_pvsyst = any("PVSYST" in line.upper() for line in text_head[:5])

    if not is_pvsyst:
        return pd.read_csv(input_path)

    header_idx = None
    for i, line in enumerate(text_head):
        first = line.split(";")[0].strip().lower()
        if first == "fecha":
            header_idx = i
            break

    if header_idx is None:
        raise ValueError("No se encontro la fila de cabecera 'fecha' en el CSV de PVsyst.")

    # PVsyst has an extra units row immediately after header.
    return pd.read_csv(
        input_path,
        sep=";",
        decimal=",",
        encoding="latin-1",
        skiprows=header_idx,
        header=0,
        skipinitialspace=True,
        skip_blank_lines=True,
        on_bad_lines="skip",
    ).iloc[1:].reset_index(drop=True)


def load_params(params_path: Optional[Path]) -> ModelParams:
    if params_path is None:
        return ModelParams()
    raw = json.loads(params_path.read_text(encoding="utf-8"))
    base = asdict(ModelParams())
    base.update(raw)
    return ModelParams(**base)


def load_column_map(columns_json: Optional[Path], df: pd.DataFrame) -> ColumnMap:
    if columns_json is None:
        return infer_column_map(df)
    raw = json.loads(columns_json.read_text(encoding="utf-8"))
    return ColumnMap(**raw)


def prepare_hourly_dataframe(df_raw: pd.DataFrame, cmap: ColumnMap) -> pd.DataFrame:
    df = df_raw.copy()
    # PVsyst hourly export commonly uses dd/mm/yy HH:MM.
    # Parse explicitly first to avoid locale-dependent ambiguities/warnings.
    ts = pd.to_datetime(df[cmap.time], format="%d/%m/%y %H:%M", errors="coerce")
    if ts.notna().sum() == 0:
        ts = pd.to_datetime(df[cmap.time], format="%d/%m/%Y %H:%M", errors="coerce")
    if ts.notna().sum() == 0:
        ts = pd.to_datetime(df[cmap.time], errors="coerce", dayfirst=True)
    df[cmap.time] = ts
    df = df.dropna(subset=[cmap.time]).sort_values(cmap.time)
    df = df.set_index(cmap.time)

    keep = [cmap.t_amb_c, cmap.ghi_w_m2, cmap.eta_inv_pct]
    if cmap.dni_w_m2 is not None:
        keep.append(cmap.dni_w_m2)
    if cmap.beam_hor_w_m2 is not None:
        keep.append(cmap.beam_hor_w_m2)
    if cmap.wind_m_s is not None:
        keep.append(cmap.wind_m_s)
    if cmap.p_inv_w is not None:
        keep.append(cmap.p_inv_w)

    df = df[keep].copy()

    # PVsyst often stores numbers as strings with comma decimal separator.
    # Normalize all selected numeric columns before conversion to avoid NaNs.
    for col in keep:
        s = df[col]
        if not pd.api.types.is_numeric_dtype(s):
            s = s.astype(str).str.replace(",", ".", regex=False)
            s = s.str.replace(" ", "", regex=False)
        df[col] = pd.to_numeric(s, errors="coerce")

    # Convert to strict hourly series and fill small gaps.
    df = df.resample("1h").mean()
    df = df.interpolate(method="time", limit=3).ffill().bfill()

    df = df.rename(
        columns={
            cmap.t_amb_c: "t_amb_c",
            cmap.ghi_w_m2: "ghi_w_m2",
            cmap.eta_inv_pct: "eta_inv_pct",
        }
    )
    if cmap.p_inv_w is not None:
        df = df.rename(columns={cmap.p_inv_w: "p_inv_w"})
    else:
        df["p_inv_w"] = np.nan
    if cmap.dni_w_m2 is not None:
        df = df.rename(columns={cmap.dni_w_m2: "dni_w_m2"})
    else:
        df["dni_w_m2"] = np.nan
    if cmap.beam_hor_w_m2 is not None:
        df = df.rename(columns={cmap.beam_hor_w_m2: "beam_hor_w_m2"})
    else:
        df["beam_hor_w_m2"] = np.nan
    if cmap.wind_m_s is not None:
        df = df.rename(columns={cmap.wind_m_s: "wind_m_s"})
    else:
        df["wind_m_s"] = np.nan

    # PVsyst columns E_Grid/EArray are usually in kW; convert to W for thermal balance.
    p_valid = df["p_inv_w"].dropna()
    if not p_valid.empty and p_valid.abs().quantile(0.99) < 100.0:
        df["p_inv_w"] = df["p_inv_w"] * 1000.0
    return df


def simulate(df: pd.DataFrame, p: ModelParams) -> pd.DataFrame:
    dt_s = 3600.0
    n_sub = max(1, int(p.control_substeps_per_hour))
    dt_sub_s = dt_s / n_sub
    n = len(df)

    t_int_cool = np.empty(n)
    t_int_no_cool = np.empty(n)
    q_env_cool = np.empty(n)
    q_env_no_cool = np.empty(n)
    q_solar = np.empty(n)
    q_solar_dir = np.empty(n)
    q_solar_dif = np.empty(n)
    q_inv = np.empty(n)
    q_inf = np.zeros(n)
    q_vent = np.zeros(n)
    q_total_in_cool = np.empty(n)
    q_total_in_no_cool = np.empty(n)
    q_cool = np.empty(n)
    comp_start_events = np.zeros(n)
    comp_on_hour = np.zeros(n)

    t_prev_cool = p.t_init_c
    t_prev_no_cool = p.t_init_c
    compressor_on = False
    time_in_state_s = p.min_off_time_min * 60.0
    min_on_time_s = max(0.0, p.min_on_time_min) * 60.0
    min_off_time_s = max(0.0, p.min_off_time_min) * 60.0

    # Ventilation heat exchange coefficient [W/K]
    # Q_vent = ua_vent * (T_amb - T_int)
    # rho_air = 1.2 kg/m³, cp_air = 1005 J/(kg·K)
    ua_vent = (1.2 * 1005 * p.ventilation_flow_m3h / 3600.0) if p.use_ventilation else 0.0

    for i, row in enumerate(df.itertuples(index=False)):
        t_amb = float(row.t_amb_c)
        ghi = max(0.0, float(row.ghi_w_m2))
        dni = max(0.0, float(row.dni_w_m2)) if not pd.isna(row.dni_w_m2) else 0.0
        beam_hor = max(0.0, float(row.beam_hor_w_m2)) if not pd.isna(row.beam_hor_w_m2) else np.nan
        wind = max(0.0, float(row.wind_m_s)) if not pd.isna(row.wind_m_s) else 0.0
        p_inv_raw = float(row.p_inv_w) if not pd.isna(row.p_inv_w) else p.inverter_nominal_power_w
        p_inv = max(0.0, p_inv_raw)
        eta = np.clip(float(row.eta_inv_pct), 0.0, 100.0)

        # Wind-dependent exterior convection: UA_eff = 1/(1/UA_ins + 1/UA_ext(v))
        if p.use_wind_convection:
            h_ext = p.h_ext_natural_w_m2k + p.k_wind_w_m2k_per_ms * wind
            ua_ext = h_ext * p.a_ext_m2
            ua_eff = 1.0 / (1.0 / p.ua_w_per_k + 1.0 / ua_ext)
        else:
            ua_eff = p.ua_w_per_k

        h_ext_i = p.h_ext_natural_w_m2k + p.k_wind_w_m2k_per_ms * wind if p.use_wind_convection else p.h_ext_natural_w_m2k
        # Hourly external loads are assumed constant inside the hour; control and state evolve in substeps.
        q_solar_i = ua_eff * (p.alpha * ghi * p.solar_shading_factor / h_ext_i)
        q_solar_dir_i = q_solar_i  # kept for reporting; direct/diffuse split not needed with sol-air
        q_solar_dif_i = 0.0
        # Inverter heat: losses when producing, standby heat when idle
        if p_inv > 0.0:
            eta_frac = np.clip(eta / 100.0, 1e-3, 0.9999)
            q_inv_i = p_inv * (1.0 / eta_frac - 1.0)
        else:
            q_inv_i = p.inverter_standby_heat_w

        q_env_i_cool_acc = 0.0
        q_env_i_no_cool_acc = 0.0
        q_in_i_cool_acc = 0.0
        q_in_i_no_cool_acc = 0.0
        q_cool_i_acc = 0.0
        q_vent_i_acc = 0.0
        starts_i = 0.0

        t_store_cool = t_prev_cool
        t_store_no_cool = t_prev_no_cool
        comp_on_hour[i] = 1.0 if compressor_on else 0.0

        for _ in range(n_sub):
            q_env_i_cool = ua_eff * (t_amb - t_prev_cool)
            q_env_i_no_cool = ua_eff * (t_amb - t_prev_no_cool)
            q_inf_i = 0.0

            # Ventilation: sensible heat exchange with outdoor air
            q_vent_i_cool = ua_vent * (t_amb - t_prev_cool)
            q_vent_i_no_cool = ua_vent * (t_amb - t_prev_no_cool)

            q_in_i_cool = q_env_i_cool + q_solar_i + q_inv_i + q_inf_i + q_vent_i_cool
            q_in_i_no_cool = q_env_i_no_cool + q_solar_i + q_inv_i + q_inf_i + q_vent_i_no_cool

            # ON/OFF refrigeration control with hysteresis:
            # - Turn ON at T >= setpoint + hysteresis
            # - Turn OFF at T <= setpoint
            if compressor_on and (time_in_state_s >= min_on_time_s) and t_prev_cool <= p.t_set_c:
                compressor_on = False
                time_in_state_s = 0.0
            elif (not compressor_on) and (time_in_state_s >= min_off_time_s) and t_prev_cool >= p.t_set_c + p.hysteresis_c:
                compressor_on = True
                time_in_state_s = 0.0
                starts_i += 1.0

            q_cool_i = p.cooling_max_w if compressor_on else 0.0

            t_next_cool = t_prev_cool + (dt_sub_s / p.c_th_j_per_k) * (q_in_i_cool - q_cool_i)
            t_next_no_cool = t_prev_no_cool + (dt_sub_s / p.c_th_j_per_k) * q_in_i_no_cool

            q_env_i_cool_acc += q_env_i_cool
            q_env_i_no_cool_acc += q_env_i_no_cool
            q_in_i_cool_acc += q_in_i_cool
            q_in_i_no_cool_acc += q_in_i_no_cool
            q_cool_i_acc += q_cool_i
            q_vent_i_acc += q_vent_i_cool

            t_prev_cool = t_next_cool
            t_prev_no_cool = t_next_no_cool
            time_in_state_s += dt_sub_s

        t_int_cool[i] = t_store_cool
        t_int_no_cool[i] = t_store_no_cool
        q_env_cool[i] = q_env_i_cool_acc / n_sub
        q_env_no_cool[i] = q_env_i_no_cool_acc / n_sub
        q_solar[i] = q_solar_i
        q_solar_dir[i] = q_solar_dir_i
        q_solar_dif[i] = q_solar_dif_i
        q_inv[i] = q_inv_i
        q_inf[i] = 0.0
        q_vent[i] = q_vent_i_acc / n_sub
        q_total_in_cool[i] = q_in_i_cool_acc / n_sub
        q_total_in_no_cool[i] = q_in_i_no_cool_acc / n_sub
        q_cool[i] = q_cool_i_acc / n_sub
        comp_start_events[i] = starts_i

    out = df.copy()
    out["t_int_c"] = t_int_cool
    out["t_int_with_cooling_c"] = t_int_cool
    out["t_int_without_cooling_c"] = t_int_no_cool
    out["q_env_w"] = q_env_cool
    out["q_env_with_cooling_w"] = q_env_cool
    out["q_env_without_cooling_w"] = q_env_no_cool
    out["q_solar_w"] = q_solar
    out["q_solar_direct_w"] = q_solar_dir
    out["q_solar_diffuse_w"] = q_solar_dif
    out["q_inv_w"] = q_inv
    out["q_inf_w"] = q_inf
    out["q_vent_w"] = q_vent
    out["q_total_in_w"] = q_total_in_cool
    out["q_total_in_with_cooling_w"] = q_total_in_cool
    out["q_total_in_without_cooling_w"] = q_total_in_no_cool
    out["q_cool_w"] = q_cool
    out["compressor_on"] = (out["q_cool_w"] > 1.0).astype(int)
    out["compressor_on_hour_start"] = comp_on_hour.astype(int)
    out["compressor_start_events"] = comp_start_events
    out["unsupplied_w"] = np.maximum(0.0, out["q_total_in_with_cooling_w"] - out["q_cool_w"])
    return out


def annual_report(out: pd.DataFrame, p: ModelParams) -> str:
    hours = len(out)
    outside_setpoint_with_cooling = int((out["t_int_with_cooling_c"] > p.t_set_c + p.hysteresis_c).sum())
    outside_setpoint_without_cooling = int((out["t_int_without_cooling_c"] > p.t_set_c + p.hysteresis_c).sum())
    comp_starts = int(out["compressor_start_events"].sum()) if "compressor_start_events" in out.columns else int((out["compressor_on"].diff() == 1).sum())

    e_cool_kwh = out["q_cool_w"].sum() / 1000.0
    e_inv_kwh = out["q_inv_w"].sum() / 1000.0
    e_solar_kwh = out["q_solar_w"].sum() / 1000.0
    e_solar_dir_kwh = out["q_solar_direct_w"].sum() / 1000.0
    e_solar_dif_kwh = out["q_solar_diffuse_w"].sum() / 1000.0
    e_env_kwh = out["q_env_w"].clip(lower=0).sum() / 1000.0
    e_vent_kwh = out["q_vent_w"].clip(lower=0).sum() / 1000.0 if "q_vent_w" in out.columns else 0.0
    full_load_equivalent_hours = e_cool_kwh / (p.cooling_max_w / 1000.0) if p.cooling_max_w > 0 else 0.0

    vent_str = (
        f"SI — caudal {p.ventilation_flow_m3h:.0f} m3/h"
        f" (UA_vent ~ {1.2 * 1005 * p.ventilation_flow_m3h / 3600.0:.1f} W/K)"
        if p.use_ventilation else "NO"
    )

    lines = [
        "=== RESUMEN ANUAL ===",
        f"Horas simuladas: {hours}",
        "Fuente interna de calor considerada: solo inversor",
        "Fuentes externas consideradas siempre: ambiente + radiacion solar (incluye directa)",
        f"Ventilacion: {vent_str}",
        "Infiltracion: 0",
        f"Control frigorifico: ON/OFF con consigna {p.t_set_c:.1f} C e histeresis {p.hysteresis_c:.1f} C",
        f"Subpasos internos de control por hora: {max(1, int(p.control_substeps_per_hour))}",
        f"Anti-ciclado compresor: ON minimo {p.min_on_time_min:.1f} min, OFF minimo {p.min_off_time_min:.1f} min",
        f"T media interior (con equipo): {out['t_int_with_cooling_c'].mean():.2f} C",
        f"T maxima interior (con equipo): {out['t_int_with_cooling_c'].max():.2f} C",
        f"T minima interior (con equipo): {out['t_int_with_cooling_c'].min():.2f} C",
        f"Horas > consigna+histeresis (con equipo): {outside_setpoint_with_cooling}",
        f"T media interior (sin equipo): {out['t_int_without_cooling_c'].mean():.2f} C",
        f"T maxima interior (sin equipo): {out['t_int_without_cooling_c'].max():.2f} C",
        f"T minima interior (sin equipo): {out['t_int_without_cooling_c'].min():.2f} C",
        f"Horas > consigna+histeresis (sin equipo): {outside_setpoint_without_cooling}",
        f"Horas equivalentes a plena carga ({p.cooling_max_w/1000.0:.1f} kW): {full_load_equivalent_hours:.1f}",
        f"Arranques del compresor (anual): {comp_starts}",
        f"Horas > 45 C (con equipo): {(out['t_int_with_cooling_c'] > 45.0).sum()}",
        f"Horas > 60 C (con equipo): {(out['t_int_with_cooling_c'] > 60.0).sum()}",
        f"Horas > 45 C (sin equipo): {(out['t_int_without_cooling_c'] > 45.0).sum()}",
        f"Horas > 60 C (sin equipo): {(out['t_int_without_cooling_c'] > 60.0).sum()}",
        f"Energia frigorifica anual: {e_cool_kwh:.1f} kWh",
        f"Carga anual inversor: {e_inv_kwh:.1f} kWh",
        f"Carga anual solar: {e_solar_kwh:.1f} kWh",
        f"Carga anual solar directa: {e_solar_dir_kwh:.1f} kWh",
        f"Carga anual solar difusa: {e_solar_dif_kwh:.1f} kWh",
        f"Carga anual ambiente positiva: {e_env_kwh:.1f} kWh",
        f"Carga anual ventilacion positiva: {e_vent_kwh:.1f} kWh",
    ]
    return "\n".join(lines)


def significant_metrics(out: pd.DataFrame) -> dict[str, float]:
    starts = int(out["compressor_start_events"].sum()) if "compressor_start_events" in out.columns else int(((out["compressor_on"].diff() == 1)).sum())
    return {
        "hours_gt_45_with_cooling": float((out["t_int_with_cooling_c"] > 45.0).sum()),
        "hours_gt_60_with_cooling": float((out["t_int_with_cooling_c"] > 60.0).sum()),
        "hours_gt_45_without_cooling": float((out["t_int_without_cooling_c"] > 45.0).sum()),
        "hours_gt_60_without_cooling": float((out["t_int_without_cooling_c"] > 60.0).sum()),
        "max_with_cooling_c": float(out["t_int_with_cooling_c"].max()),
        "max_without_cooling_c": float(out["t_int_without_cooling_c"].max()),
        "mean_with_cooling_c": float(out["t_int_with_cooling_c"].mean()),
        "mean_without_cooling_c": float(out["t_int_without_cooling_c"].mean()),
        "compressor_starts": float(starts),
    }


def hottest_day_series(out: pd.DataFrame) -> pd.DataFrame:
    daily_peak = out["t_amb_c"].resample("1D").max()
    hottest_day = daily_peak.idxmax()
    mask = out.index.date == hottest_day.date()
    return out.loc[mask]


def create_temperature_overview_figure(out: pd.DataFrame, p: ModelParams):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(out.index, out["t_int_with_cooling_c"], label="T interior con equipo")
    ax.plot(out.index, out["t_int_without_cooling_c"], label="T interior sin equipo", alpha=0.8)
    ax.plot(out.index, out["t_amb_c"], label="T ambiente", alpha=0.7)
    ax.axhline(p.t_set_c, linestyle="--", label="Consigna")
    ax.axhline(p.t_set_c + p.hysteresis_c, linestyle=":", label="Consigna + histeresis")
    ax.set_ylabel("Temperatura (C)")
    ax.set_title("Temperaturas anuales")
    ax.legend()
    fig.tight_layout()
    return fig


def create_power_figure(out: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(out.index, out["q_cool_w"] / 1000.0, label="Frio (kW)")
    ax.plot(out.index, out["q_total_in_with_cooling_w"] / 1000.0, label="Carga total entrada (kW)", alpha=0.7)
    ax.set_ylabel("Potencia (kW)")
    ax.set_title("Carga termica vs potencia frigorifica")
    ax.legend()
    fig.tight_layout()
    return fig


def create_histogram_figure(out: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(12, 5))
    bins = np.arange(
        np.floor(min(out["t_int_with_cooling_c"].min(), out["t_int_without_cooling_c"].min())) - 1,
        np.ceil(max(out["t_int_with_cooling_c"].max(), out["t_int_without_cooling_c"].max())) + 2,
        1.0,
    )
    ax.hist(out["t_int_with_cooling_c"], bins=bins, alpha=0.55, label="Con refrigeracion")
    ax.hist(out["t_int_without_cooling_c"], bins=bins, alpha=0.55, label="Sin refrigeracion")
    ax.set_xlabel("Temperatura interior (C)")
    ax.set_ylabel("Frecuencia horaria")
    ax.set_title("Histograma anual de temperaturas interiores")
    ax.legend()
    fig.tight_layout()
    return fig


def create_hottest_day_figure(out: pd.DataFrame):
    day_df = hottest_day_series(out)
    max_int_with = float(day_df["t_int_with_cooling_c"].max())
    max_int_without = float(day_df["t_int_without_cooling_c"].max())
    max_amb = float(day_df["t_amb_c"].max())
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(day_df.index, day_df["t_int_with_cooling_c"], marker="o", label="Con refrigeracion")
    ax.plot(day_df.index, day_df["t_int_without_cooling_c"], marker="o", label="Sin refrigeracion")
    ax.plot(day_df.index, day_df["t_amb_c"], marker="o", label="Ambiente", alpha=0.7)
    ax.set_xlabel("Hora")
    ax.set_ylabel("Temperatura (C)")
    ax.set_title(f"Dia mas caliente por ambiente: {day_df.index[0].date().isoformat()}")
    ax.text(
        0.02,
        0.98,
        (
            f"Max interior (con): {max_int_with:.2f} C\n"
            f"Max interior (sin): {max_int_without:.2f} C\n"
            f"Max ambiente: {max_amb:.2f} C"
        ),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.6"},
    )
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def export_pdf_report(pdf_path: Path, out: pd.DataFrame, p: ModelParams, source_name: str = "") -> None:
    metrics = significant_metrics(out)
    report_text = annual_report(out, p)
    with PdfPages(pdf_path) as pdf:
        fig_summary = plt.figure(figsize=(8.27, 11.69))
        text = [
            "Informe de simulacion termica contenedor reefer 40'",
            f"Origen de datos: {source_name or 'N/A'}",
            "",
            "Indicadores significativos:",
            f"- Horas > 45 C (con refrigeracion): {int(metrics['hours_gt_45_with_cooling'])}",
            f"- Horas > 60 C (con refrigeracion): {int(metrics['hours_gt_60_with_cooling'])}",
            f"- Horas > 45 C (sin refrigeracion): {int(metrics['hours_gt_45_without_cooling'])}",
            f"- Horas > 60 C (sin refrigeracion): {int(metrics['hours_gt_60_without_cooling'])}",
            "",
            report_text,
        ]
        fig_summary.text(0.05, 0.98, "\n".join(text), va="top", ha="left", fontsize=9, family="monospace")
        fig_summary.tight_layout()
        pdf.savefig(fig_summary)
        plt.close(fig_summary)

        fig1 = create_temperature_overview_figure(out, p)
        pdf.savefig(fig1)
        plt.close(fig1)

        fig2 = create_histogram_figure(out)
        pdf.savefig(fig2)
        plt.close(fig2)

        fig3 = create_hottest_day_figure(out)
        pdf.savefig(fig3)
        plt.close(fig3)

        fig4 = create_power_figure(out)
        pdf.savefig(fig4)
        plt.close(fig4)


def export_methodology_pdf(
    pdf_path: Path,
    p: ModelParams,
    cmap: ColumnMap,
    source_name: str = "",
) -> None:
    def add_text_page(pdf_obj: PdfPages, title: str, lines: list[str]) -> None:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.text(0.06, 0.97, title, va="top", ha="left", fontsize=14, weight="bold")
        fig.text(0.06, 0.93, "\n".join(lines), va="top", ha="left", fontsize=9, family="monospace")
        fig.tight_layout()
        pdf_obj.savefig(fig)
        plt.close(fig)

    with PdfPages(pdf_path) as pdf:
        add_text_page(
            pdf,
            "Reporte academico del metodo de calculo",
            [
                "Sistema: Simulador termico horario de contenedor reefer 40 ft",
                f"Fuente de datos: {source_name or 'N/A'}",
                "",
                "1) Objetivo",
                "- Estimar temperatura interior con y sin refrigeracion para 8760 horas.",
                "- Integrar cargas por ambiente, radiacion solar e inversor.",
                "- Evaluar desempeno de control ON/OFF con histeresis y anti-ciclado.",
                "",
                "2) Alcance del modelo",
                "- Modelo de un nodo termico lumped capacitance (aire + masa interna efectiva).",
                "- Paso externo de datos: 1 hora. Integracion interna: subpasos por hora.",
                "- No incluye humedad, infiltracion, transferencia por producto, ni calefaccion.",
                "- Ventilacion configurable con caudal estandar 680 m3/h (activable por parametro).",
                "",
                "3) Variables de entrada obligatorias",
                f"- Tiempo: {cmap.time}",
                f"- Temperatura ambiente: {cmap.t_amb_c}",
                f"- Irradiancia global horizontal: {cmap.ghi_w_m2}",
                f"- Eficiencia inversor (%): {cmap.eta_inv_pct}",
                "Variables opcionales:",
                f"- Viento: {cmap.wind_m_s}",
                f"- Potencia inversor: {cmap.p_inv_w}",
                f"- Beam horizontal: {cmap.beam_hor_w_m2}",
            ],
        )

        add_text_page(
            pdf,
            "Formulacion fisica del balance termico",
            [
                "4) Ecuacion diferencial base",
                "C_th * dT_int/dt = Q_env + Q_solar + Q_inv + Q_inf - Q_cool",
                "",
                "5) Intercambio con ambiente",
                "Q_env = UA_eff * (T_amb - T_int)",
                "UA_eff = 1 / (1/UA_ins + 1/UA_ext)",
                "UA_ext = h_ext * A_ext",
                "h_ext = h_natural + k_wind * v_wind",
                "",
                "6) Radiacion solar por temperatura sol-aire",
                "T_sol_air = T_amb + alpha * GHI * f_sombra / h_ext",
                "Q_solar = UA_eff * (T_sol_air - T_amb)",
                "Q_solar = UA_eff * alpha * GHI * f_sombra / h_ext",
                "",
                "7) Carga termica del inversor",
                "Si hay potencia AC medida o nominal P_inv:",
                "Q_inv = P_inv * (1/eta - 1)",
                "Si P_inv = 0: Q_inv = calor stand-by",
                "",
                "8) Ventilacion (opcional)",
                "Q_vent = UA_vent * (T_amb - T_int)",
                "UA_vent = rho_air * cp_air * Q_vol",
                "  rho_air = 1.2 kg/m3, cp_air = 1005 J/(kg K)",
                "  Caudal estandar: 680 m3/h => UA_vent ~ 228 W/K",
                "",
                "9) Refrigeracion",
                "Control ON/OFF con histeresis:",
                "- Enciende si T_int >= T_set + hyst y se cumple tiempo OFF minimo",
                "- Apaga si T_int <= T_set y se cumple tiempo ON minimo",
                "Q_cool = Q_max cuando ON, 0 cuando OFF",
            ],
        )

        add_text_page(
            pdf,
            "Discretizacion numerica y algoritmo",
            [
                "10) Integracion temporal",
                "- Paso horario externo: dt = 3600 s",
                f"- Subpasos internos configurados: {max(1, int(p.control_substeps_per_hour))}",
                "- dt_sub = dt / n_sub",
                "",
                "11) Actualizacion por subpaso",
                "T_next = T_prev + (dt_sub/C_th) * (Q_in - Q_cool)",
                "Q_in = Q_env + Q_solar + Q_inv + Q_vent  (Q_vent=0 si ventilacion desactivada)",
                "",
                "12) Acumulacion para salida horaria",
                "- Temperaturas guardadas al inicio de la hora",
                "- Potencias horarias reportadas como promedio de subpasos",
                "- Arranques de compresor contados como eventos en subpasos",
                "",
                "12) Preproceso de datos",
                "- Parseo de fecha PVsyst con formato explicito dd/mm/yy HH:MM",
                "- Normalizacion de coma decimal a punto en columnas numericas",
                "- Re-muestreo a 1h y relleno de huecos cortos por interpolacion temporal",
                "",
                "13) Conversion de potencia inversor",
                "- Si p99(abs(P_inv)) < 100 se asume kW y se convierte a W",
                "",
                "14) Parametros termicos de referencia",
                f"- UA_ins = {p.ua_w_per_k:.2f} W/K",
                f"- C_th = {p.c_th_j_per_k:.2f} J/K",
                f"- alpha = {p.alpha:.3f}",
                f"- factor sombreado = {p.solar_shading_factor:.3f}",
                "- Nota: para contenedor amarillo se recomienda alpha en torno a 0.60-0.70",
            ],
        )

        add_text_page(
            pdf,
            "Hipotesis, limitaciones y trazabilidad",
            [
                "15) Hipotesis principales",
                "- Nodo termico unico: sin gradientes espaciales internos.",
                "- Propiedades termicas constantes en el tiempo.",
                "- Sin humedad ni calor latente.",
                "- Sin infiltracion/ventilacion (Q_inf = 0 por configuracion).",
                "",
                "16) Limitaciones de representatividad",
                "- No modela control modulante ni compresor inverter variable.",
                "- No incorpora masa termica distribuida por capas/producto.",
                "- No considera intercambio radiativo cielo/suelo explicito.",
                "",
                "17) Indicadores de salida recomendados",
                "- Tmax, Tmin, Tmedia con y sin refrigeracion",
                "- Horas sobre umbral (45 C y 60 C)",
                "- Horas equivalentes a plena carga frigorifica",
                "- Arranques anuales del compresor",
                "- Energia anual de cargas: solar, ambiente, inversor",
                "",
                "18) Reproducibilidad",
                "- Este reporte describe ecuaciones y secuencia de calculo exactas",
                "  implementadas en el codigo fuente del simulador.",
                "- Cambios en parametros o columnas de entrada deben documentarse",
                "  junto con el archivo de salida horario para auditoria tecnica.",
            ],
        )


def save_plots(out: pd.DataFrame, output_dir: Path, p: ModelParams) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig = create_temperature_overview_figure(out, p)
    fig.savefig(output_dir / "temperaturas.png", dpi=150)
    plt.close(fig)

    fig = create_power_figure(out)
    fig.savefig(output_dir / "potencias.png", dpi=150)
    plt.close(fig)

    fig = create_histogram_figure(out)
    fig.savefig(output_dir / "histograma_temperaturas.png", dpi=150)
    plt.close(fig)

    fig = create_hottest_day_figure(out)
    fig.savefig(output_dir / "dia_mas_caliente.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulador horario de temperatura interior de contenedor reefer 40'."
    )
    parser.add_argument("--input", required=True, type=Path, help="CSV de entrada (PVsyst + inversor)")
    parser.add_argument("--output", default=Path("output"), type=Path, help="Carpeta de salida")
    parser.add_argument("--params", type=Path, default=None, help="JSON opcional con parametros del modelo")
    parser.add_argument(
        "--inverter-power-w",
        type=float,
        default=None,
        help="Potencia nominal del inversor en W (por defecto 12000 W)",
    )
    parser.add_argument(
        "--columns-json",
        type=Path,
        default=None,
        help="JSON opcional para mapear columnas: time, t_amb_c, ghi_w_m2, dni_w_m2, beam_hor_w_m2, p_inv_w, eta_inv_pct",
    )
    parser.add_argument(
        "--pdf-report",
        action="store_true",
        help="Exporta tambien un informe PDF con graficas y metricas significativas",
    )
    parser.add_argument(
        "--pdf-method-report",
        action="store_true",
        help="Exporta un PDF academico con el metodo de calculo completo",
    )
    args = parser.parse_args()

    raw = load_input_dataframe(args.input)
    cmap = load_column_map(args.columns_json, raw)
    params = load_params(args.params)
    if args.inverter_power_w is not None:
        params.inverter_nominal_power_w = args.inverter_power_w

    df = prepare_hourly_dataframe(raw, cmap)
    out = simulate(df, params)

    args.output.mkdir(parents=True, exist_ok=True)
    out_csv = args.output / "sim_resultados_horarios.csv"
    out.to_csv(out_csv, index=True)

    report = annual_report(out, params)
    (args.output / "resumen_anual.txt").write_text(report + "\n", encoding="utf-8")
    metrics = significant_metrics(out)
    metrics_lines = [f"{k}: {v}" for k, v in metrics.items()]
    (args.output / "metricas_significativas.txt").write_text("\n".join(metrics_lines) + "\n", encoding="utf-8")

    save_plots(out, args.output, params)
    if args.pdf_report:
        export_pdf_report(args.output / "informe_simtemp.pdf", out, params, source_name=str(args.input))
    if args.pdf_method_report:
        export_methodology_pdf(
            args.output / "reporte_metodo_calculo_simtemp.pdf",
            params,
            cmap,
            source_name=str(args.input),
        )

    print(report)
    print(f"\nArchivo horario: {out_csv}")


if __name__ == "__main__":
    main()
