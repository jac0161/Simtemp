from __future__ import annotations

import argparse
import itertools
from dataclasses import asdict
from pathlib import Path

import pandas as pd

import simtemp


def run_sensitivity(input_csv: Path, output_csv: Path, top_n: int = 20) -> pd.DataFrame:
    raw = simtemp.load_input_dataframe(input_csv)
    cmap = simtemp.infer_column_map(raw)
    hourly = simtemp.prepare_hourly_dataframe(raw, cmap)

    base = simtemp.ModelParams()

    ua_values = [45.0, 55.0, 65.0, 75.0]
    cth_values = [2_000_000.0, 5_000_000.0, 10_000_000.0]
    alpha_values = [0.45, 0.55, 0.65]
    shading_values = [0.75, 0.85, 0.95]

    rows = []
    combos = itertools.product(ua_values, cth_values, alpha_values, shading_values)

    for ua, cth, alpha, shading in combos:
        p_dict = asdict(base)
        p_dict.update(
            {
                "ua_w_per_k": ua,
                "c_th_j_per_k": cth,
                "alpha": alpha,
                "solar_shading_factor": shading,
            }
        )
        params = simtemp.ModelParams(**p_dict)

        out = simtemp.simulate(hourly, params)
        m = simtemp.significant_metrics(out)

        # Penalize critical overheating with cooling first, then without cooling.
        score = (
            10.0 * m["hours_gt_60_with_cooling"]
            + 1.0 * m["hours_gt_45_with_cooling"]
            + 0.25 * m["hours_gt_60_without_cooling"]
            + 0.05 * m["hours_gt_45_without_cooling"]
        )

        rows.append(
            {
                "score": score,
                "ua_w_per_k": ua,
                "c_th_j_per_k": cth,
                "alpha": alpha,
                "solar_shading_factor": shading,
                "hours_gt_45_with_cooling": m["hours_gt_45_with_cooling"],
                "hours_gt_60_with_cooling": m["hours_gt_60_with_cooling"],
                "hours_gt_45_without_cooling": m["hours_gt_45_without_cooling"],
                "hours_gt_60_without_cooling": m["hours_gt_60_without_cooling"],
                "max_with_cooling_c": m["max_with_cooling_c"],
                "max_without_cooling_c": m["max_without_cooling_c"],
            }
        )

    df = pd.DataFrame(rows).sort_values("score").reset_index(drop=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    print("Top combinaciones por menor riesgo termico:")
    print(df.head(top_n).to_string(index=False))
    print(f"\nCSV de sensibilidad: {output_csv}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Analisis de sensibilidad para calibracion termica de Simtemp")
    parser.add_argument("--input", required=True, type=Path, help="CSV de PVsyst")
    parser.add_argument("--output", default=Path("output/sensibilidad_calibracion.csv"), type=Path)
    parser.add_argument("--top", default=20, type=int, help="Numero de filas top a mostrar")
    args = parser.parse_args()

    run_sensitivity(args.input, args.output, top_n=args.top)


if __name__ == "__main__":
    main()
