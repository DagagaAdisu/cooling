import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

KAGGLE_DATASET = "daveaddison0/coffee-temperature-from-sit-lounge"

# Reference ambient midpoints from the SIT Group 5 experiment notes
TAMB1_AVG = (np.mean([25.6, 25.7, 26.4, 26.1, 26.0]) + 17.3) / 2.0  # 21.63 °C
TAMB2_AVG = (27.4 + 14.7) / 2.0  # 21.05 °C

# Documented Trial 1 transcription outliers excluded from the cleaned fit
TRIAL1_OUTLIER_TIMES = [11.0, 12.0]


def cooling_model(t: np.ndarray, a: float, k: float, tamb: float) -> np.ndarray:
    return tamb + a * np.exp(-k * t)


def fit_trial(df: pd.DataFrame, tamb: float, label: str) -> dict:
    t = df["time_min"].to_numpy(dtype=float)
    temp = df["temperature_C"].to_numpy(dtype=float)

    popt, _ = curve_fit(
        lambda t_val, a, k: cooling_model(t_val, a, k, tamb),
        t,
        temp,
        p0=[temp[0] - tamb, 0.03],
        bounds=([0.0, 1e-6], [200.0, 2.0]),
    )
    a_fit, k_fit = float(popt[0]), float(popt[1])
    pred = cooling_model(t, a_fit, k_fit, tamb)

    ss_res = float(np.sum((temp - pred) ** 2))
    ss_tot = float(np.sum((temp - np.mean(temp)) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((temp - pred) ** 2)))
    tau = 1.0 / k_fit
    t_half = np.log(2.0) / k_fit
    rate_at_5 = -k_fit * a_fit * np.exp(-k_fit * 5.0)
    t_to_55 = -np.log((55.0 - tamb) / a_fit) / k_fit if (55.0 - tamb) > 0 else np.nan

    return {
        "Dataset": label,
        "n": len(t),
        "Tamb_avg_C": tamb,
        "A_C": a_fit,
        "k_per_min": k_fit,
        "tau_min": tau,
        "t_half_min": t_half,
        "R2": r2,
        "RMSE_C": rmse,
        "dTdt_t5_C_per_min": rate_at_5,
        "t_to_55C_min": t_to_55,
        "t": t,
        "temp": temp,
        "a_fit": a_fit,
        "k_fit": k_fit,
        "tamb": tamb,
    }


def resolve_csv_paths(data_dir: Path, download_kaggle: bool) -> tuple[Path, Path]:
    t1_path = data_dir / "trial1_raw_data.csv"
    t2_path = data_dir / "trial2_raw_data.csv"

    if download_kaggle and (not t1_path.exists() or not t2_path.exists()):
        import kagglehub

        dl_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET))
        t1_path = dl_dir / "trial1_raw_data.csv"
        t2_path = dl_dir / "trial2_raw_data.csv"

    if not t1_path.exists() or not t2_path.exists():
        raise FileNotFoundError(
            f"Missing CSV files in {data_dir}. Download them from "
            f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} or pass --download-kaggle."
        )
    return t1_path, t2_path


def plot_comparison(fit1_clean: dict, fit2: dict, out_path: Path) -> None:
    t_grid = np.linspace(0.0, 30.0, 300)

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)

    # Trial 1 (cleaned)
    axes[0].scatter(fit1_clean["t"], fit1_clean["temp"], color="tab:blue", alpha=0.85, label="Measured (Cleaned)")
    axes[0].plot(
        t_grid,
        cooling_model(t_grid, fit1_clean["a_fit"], fit1_clean["k_fit"], fit1_clean["tamb"]),
        color="navy",
        linewidth=2.0,
        label=f"Fit: {fit1_clean['tamb']:.2f} + {fit1_clean['a_fit']:.2f}·exp(-{fit1_clean['k_fit']:.4f}t)",
    )
    axes[0].set_title("Trial 1: First Container (Unfixed Probe)")
    axes[0].set_xlabel("Time t (min)")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].set_ylim(34, 70)
    axes[0].grid(True, linestyle="--", alpha=0.5)
    axes[0].legend(loc="upper right", fontsize=8.5)
    axes[0].text(
        0.04,
        0.06,
        f"k = {fit1_clean['k_per_min']:.5f} min⁻¹\n"
        f"R² = {fit1_clean['R2']:.4f}\n"
        f"RMSE = {fit1_clean['RMSE_C']:.2f} °C\n"
        f"T_amb,avg = {fit1_clean['Tamb_avg_C']:.2f} °C",
        transform=axes[0].transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="lightgray"),
    )

    # Trial 2 (container 2)
    axes[1].scatter(fit2["t"], fit2["temp"], color="tab:orange", alpha=0.85, label="Measured (Container 2)")
    axes[1].plot(
        t_grid,
        cooling_model(t_grid, fit2["a_fit"], fit2["k_fit"], fit2["tamb"]),
        color="darkred",
        linewidth=2.0,
        label=f"Fit: {fit2['tamb']:.2f} + {fit2['a_fit']:.2f}·exp(-{fit2['k_fit']:.4f}t)",
    )
    axes[1].set_title("Trial 2: Second Container (Stabilized Probe)")
    axes[1].set_xlabel("Time t (min)")
    axes[1].grid(True, linestyle="--", alpha=0.5)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].text(
        0.04,
        0.06,
        f"k = {fit2['k_per_min']:.5f} min⁻¹\n"
        f"R² = {fit2['R2']:.4f}\n"
        f"RMSE = {fit2['RMSE_C']:.2f} °C\n"
        f"T_amb,avg = {fit2['Tamb_avg_C']:.2f} °C",
        transform=axes[1].transAxes,
        fontsize=8.5,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.88, edgecolor="lightgray"),
    )

    fig.suptitle("Newton's Law of Cooling: Trial 1 vs. Trial 2", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Ethiopian coffee cooling trials from CSV.")
    parser.add_argument("--data-dir", type=Path, default=Path("."), help="Directory containing the CSV files.")
    parser.add_argument("--out", type=Path, default=Path("cooling_comparison.png"), help="Output PNG path.")
    parser.add_argument("--download-kaggle", action="store_true", help="Download CSVs via kagglehub if missing.")
    args = parser.parse_args()

    t1_path, t2_path = resolve_csv_paths(args.data_dir, args.download_kaggle)
    df1_raw = pd.read_csv(t1_path).sort_values("time_min").reset_index(drop=True)
    df2_raw = pd.read_csv(t2_path).sort_values("time_min").reset_index(drop=True)

    df1_clean = df1_raw[~df1_raw["time_min"].isin(TRIAL1_OUTLIER_TIMES)].reset_index(drop=True)

    fit1_raw = fit_trial(df1_raw, TAMB1_AVG, "Trial 1 (Raw)")
    fit1_clean = fit_trial(df1_clean, TAMB1_AVG, "Trial 1 (Cleaned)")
    fit2 = fit_trial(df2_raw, TAMB2_AVG, "Trial 2 (Container 2)")

    summary = pd.DataFrame(
        [
            {k: v for k, v in r.items() if k not in {"t", "temp", "a_fit", "k_fit", "tamb"}}
            for r in (fit1_raw, fit1_clean, fit2)
        ]
    )
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.5f}" if abs(x) < 0.1 else f"{x:.2f}"))

    plot_comparison(fit1_clean, fit2, args.out)
    print(f"\nSaved plot to {args.out}")


if __name__ == "__main__":
    main()
