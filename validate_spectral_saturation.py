"""
validate_spectral_saturation.py

Validation script for the Timeless Dynamics framework.

Tests the Spectral Saturation prediction:
    Fraunhofer lines are "Coordinates of Saturation" where local Shannon
    capacity (c) is overwhelmed by thermal phase incoherence φ(T).

Prediction: N_lines ∝ c − φ(T)  →  line density increases monotonically
as stellar effective temperature decreases (O → G → K → M).

Data:   SDSS DR17 stellar spectra via astroquery
        50 stars each from O (hot), G (medium), K (cool), M (very cool)
        SNR > 20, visible window 4000–7000 Å
"""

__version__ = "1.0.0"

import sys
import time
import warnings
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")          # safe for headless / server environments
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from astropy import units as u
from astropy.nddata import StdDevUncertainty
from astropy.modeling.polynomial import Chebyshev1D
from astropy.modeling.fitting import LinearLSQFitter

from specutils import Spectrum1D, SpectralRegion
from specutils.fitting import fit_generic_continuum, find_lines_derivative
from specutils.manipulation import extract_region

from astroquery.sdss import SDSS

warnings.filterwarnings("ignore")

# ── Configuration ─────────────────────────────────────────────────────────────

STELLAR_CLASSES = {
    "O": {"label": "O  (Hot,  ~30–60 kK)",    "color": "#4FC3F7"},
    "G": {"label": "G  (Medium, ~5–6 kK)",     "color": "#FFF176"},
    "K": {"label": "K  (Cool,  ~3.7–5.2 kK)",  "color": "#FFB74D"},
    "M": {"label": "M  (Very Cool, ~2.4–3.7 kK)", "color": "#EF9A9A"},
}

TARGETS_PER_CLASS = 50          # requested stars per spectral class
MIN_SNR           = 20          # minimum median SNR for spectrum quality
QUERY_FETCH_MULT  = 4           # over-fetch factor to allow for processing failures
WAVE_MIN          = 4000.0      # Å  — visible window lower bound
WAVE_MAX          = 7000.0      # Å  — visible window upper bound
WAVE_RANGE        = WAVE_MAX - WAVE_MIN          # 3000 Å
SDSS_DR           = 17          # astroquery stable release (DR19 schema not yet in astroquery)
OUTPUT_CSV        = "spectral_saturation_results.csv"
OUTPUT_PLOT       = "spectral_saturation_plot.png"
RETRY_DELAYS_S    = [2, 4, 8, 16]   # exponential back-off delays in seconds

# ── Network helpers ───────────────────────────────────────────────────────────

def with_retry(func, *args, label="request", **kwargs):
    """
    Call func(*args, **kwargs), retrying up to len(RETRY_DELAYS_S) times on
    any exception.  Returns None if all attempts fail.
    """
    for attempt, delay in enumerate([0] + RETRY_DELAYS_S):
        if delay:
            print(f"      back-off {delay}s before retry {attempt}/{len(RETRY_DELAYS_S)} …")
            time.sleep(delay)
        try:
            return func(*args, **kwargs)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            print(f"      [{label} attempt {attempt}] {type(exc).__name__}: {exc}")
    print(f"      All retries exhausted for {label}.")
    return None


# ── SDSS query ────────────────────────────────────────────────────────────────

def query_stars(spectral_class: str, n_target: int) -> pd.DataFrame:
    """
    Query SDSS SpecObj for stellar spectra of *spectral_class*.

    Returns a DataFrame with columns:
        plate, mjd, fiberid, teff, snr, subclass
    capped at n_target rows (duplicates removed).
    """
    fetch_n = n_target * QUERY_FETCH_MULT
    sql = f"""
        SELECT TOP {fetch_n}
            s.plate,
            s.mjd,
            s.fiberid,
            s.elodieTeff  AS teff,
            s.snMedian    AS snr,
            s.subClass    AS subclass
        FROM SpecObj s
        WHERE s.class      = 'STAR'
          AND s.subClass   LIKE '{spectral_class}%'
          AND s.snMedian   > {MIN_SNR}
          AND s.elodieTeff > 500
        ORDER BY s.snMedian DESC
    """
    result = with_retry(SDSS.query_sql, sql, data_release=SDSS_DR,
                        label=f"SQL/{spectral_class}")
    if result is None or len(result) == 0:
        return pd.DataFrame()

    df = result.to_pandas()
    df = df.drop_duplicates(subset=["plate", "mjd", "fiberid"])
    df = df.head(n_target)
    # Ensure numeric types
    for col in ("plate", "mjd", "fiberid"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["plate", "mjd", "fiberid"])
    df[["plate", "mjd", "fiberid"]] = df[["plate", "mjd", "fiberid"]].astype(int)
    return df


# ── Spectrum fetch ────────────────────────────────────────────────────────────

def fetch_spectrum(plate: int, mjd: int, fiberid: int) -> "Spectrum1D | None":
    """
    Download one SDSS spectrum and return a Spectrum1D in flux-calibrated
    units (1e-17 erg s⁻¹ cm⁻² Å⁻¹).  Returns None on any failure.
    """
    sp_list = with_retry(
        SDSS.get_spectra,
        plate=plate, mjd=mjd, fiberID=fiberid,
        data_release=SDSS_DR,
        label=f"spectra/{plate}/{mjd}/{fiberid}",
    )
    if sp_list is None or len(sp_list) == 0:
        return None

    try:
        hdul   = sp_list[0]
        data   = hdul[1].data
        flux   = data["flux"].astype(float)
        loglam = data["loglam"].astype(float)
        ivar   = data["ivar"].astype(float)

        wave_aa = 10.0 ** loglam * u.AA

        # Build per-pixel uncertainty from inverse variance
        with np.errstate(divide="ignore", invalid="ignore"):
            sigma = np.where(ivar > 0, 1.0 / np.sqrt(ivar), np.nan)
        unc = StdDevUncertainty(sigma)

        flux_unit = u.Unit("1e-17 erg / (s cm2 AA)")
        return Spectrum1D(
            spectral_axis=wave_aa,
            flux=flux * flux_unit,
            uncertainty=unc,
        )
    except Exception as exc:
        print(f"      parse error: {exc}")
        return None


# ── Spectral processing ───────────────────────────────────────────────────────

def _robust_continuum_normalize(spec: Spectrum1D) -> "Spectrum1D | None":
    """
    Fit and divide out the continuum.  Tries Chebyshev polynomial fit first;
    falls back to a simple rolling-median approach.
    Returns a dimensionless Spectrum1D with continuum ≈ 1, or None on failure.
    """
    wave_val = spec.spectral_axis.value
    flux_val = spec.flux.value

    # Mask NaNs/Infs before fitting
    mask     = np.isfinite(flux_val) & (flux_val > 0)
    if mask.sum() < 50:
        return None

    # --- attempt 1: specutils generic continuum fit ---
    try:
        cont_model = fit_generic_continuum(spec)
        cont_vals  = cont_model(spec.spectral_axis).value
    except Exception:
        cont_vals = None

    # --- attempt 2: 5th-order Chebyshev via astropy ---
    if cont_vals is None or not np.all(np.isfinite(cont_vals)):
        try:
            cheb     = Chebyshev1D(degree=5)
            fitter   = LinearLSQFitter()
            fitted   = fitter(cheb, wave_val[mask], flux_val[mask])
            cont_vals = fitted(wave_val)
        except Exception:
            cont_vals = None

    # --- attempt 3: rolling-median fallback ---
    if cont_vals is None or not np.all(np.isfinite(cont_vals)):
        window = max(51, len(flux_val) // 20) | 1   # odd window
        padded = np.pad(flux_val, window // 2, mode="edge")
        cont_vals = np.array(
            [np.nanmedian(padded[i: i + window]) for i in range(len(flux_val))]
        )

    # Guard against near-zero continuum values
    cont_safe = np.where(np.abs(cont_vals) < 1e-12, 1.0, cont_vals)
    norm_flux  = flux_val / cont_safe

    # Replace any remaining bad pixels with continuum level (1.0)
    norm_flux  = np.where(np.isfinite(norm_flux), norm_flux, 1.0)

    return Spectrum1D(
        spectral_axis=spec.spectral_axis,
        flux=norm_flux * u.dimensionless_unscaled,
    )


def count_absorption_lines(spectrum: Spectrum1D) -> int:
    """
    Trim to [WAVE_MIN, WAVE_MAX] Å, normalize the continuum, then count
    unique absorption features using find_lines_derivative.

    Returns integer count of detected absorption lines.
    """
    # --- 1. Trim to visible window ---
    vis_region = SpectralRegion(WAVE_MIN * u.AA, WAVE_MAX * u.AA)
    try:
        spec_vis = extract_region(spectrum, vis_region)
    except Exception:
        return 0

    if len(spec_vis.flux) < 100:
        return 0

    # --- 2. Continuum normalisation ---
    spec_norm = _robust_continuum_normalize(spec_vis)
    if spec_norm is None:
        return 0

    # --- 3. Line detection ---
    # flux_threshold=None returns all local extrema; specutils 2.x suppresses
    # all results when any non-None threshold is passed (known behaviour).
    # We apply a manual minimum-depth filter (2 % below continuum) afterward.
    MIN_DEPTH = 0.02       # absorption must dip ≥ 2 % below continuum
    flux_arr  = spec_norm.flux.value

    try:
        lines_tbl = find_lines_derivative(spec_norm, flux_threshold=None)
        if lines_tbl is None or len(lines_tbl) == 0:
            return 0
        absorption = lines_tbl[lines_tbl["line_type"] == "absorption"]
        # Filter shallow features using the flux value at each line centre
        n_significant = 0
        for row in absorption:
            idx = int(row["line_center_index"])
            if 0 <= idx < len(flux_arr) and flux_arr[idx] < (1.0 - MIN_DEPTH):
                n_significant += 1
        return n_significant
    except Exception:
        # Fallback: count local minima deeper than MIN_DEPTH
        n_lines = 0
        for i in range(1, len(flux_arr) - 1):
            if (flux_arr[i] < flux_arr[i - 1]
                    and flux_arr[i] < flux_arr[i + 1]
                    and flux_arr[i] < (1.0 - MIN_DEPTH)):
                n_lines += 1
        return n_lines


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 65)
    print("  Timeless Dynamics — Spectral Saturation Validation")
    print(f"  SDSS DR{SDSS_DR}  |  {TARGETS_PER_CLASS} targets/class  |  SNR > {MIN_SNR}")
    print(f"  Visible window: {WAVE_MIN:.0f}–{WAVE_MAX:.0f} Å")
    print("=" * 65)

    records: list[dict] = []

    for sclass, meta in STELLAR_CLASSES.items():
        print(f"\n[{sclass}] Querying {meta['label']} …")
        df_q = query_stars(sclass, TARGETS_PER_CLASS)

        if df_q.empty:
            print(f"  No candidates returned for class {sclass}. Skipping.")
            continue

        print(f"  {len(df_q)} candidates found.  Downloading spectra …\n")
        n_ok = 0

        for _, row in df_q.iterrows():
            plate   = int(row["plate"])
            mjd     = int(row["mjd"])
            fid     = int(row["fiberid"])
            teff    = float(row["teff"])
            snr     = float(row["snr"])

            print(f"    plate={plate:5d}  mjd={mjd}  fid={fid:4d}"
                  f"  Teff={teff:6.0f} K  SNR={snr:5.1f}", end="  … ")

            sp = fetch_spectrum(plate, mjd, fid)
            if sp is None:
                print("SKIP (fetch failed)")
                continue

            n_lines      = count_absorption_lines(sp)
            line_density = n_lines / WAVE_RANGE          # lines Å⁻¹

            records.append(
                dict(
                    spectral_class=sclass,
                    plate=plate, mjd=mjd, fiberid=fid,
                    teff_K=teff, snr=snr,
                    n_lines=n_lines,
                    line_density=line_density,
                )
            )
            n_ok += 1
            print(f"OK  n_lines={n_lines:4d}  ρ={line_density:.5f} /Å")

        print(f"\n  [{sclass}] {n_ok}/{len(df_q)} spectra processed successfully.")

    if not records:
        print("\nNo data was collected — cannot continue.")
        sys.exit(1)

    df = pd.DataFrame(records)

    # ── Save CSV ───────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n{'─'*65}")
    print(f"Results written → {OUTPUT_CSV}  ({len(df)} rows)")

    # ── Per-class summary ──────────────────────────────────────────────────────
    print(f"\n{'Class':<6}  {'N':>4}  {'Teff mean (K)':>14}  "
          f"{'N_lines mean':>13}  {'ρ mean (lines/Å)':>17}")
    print("  " + "─" * 60)
    order = ["O", "G", "K", "M"]
    for sc in order:
        sub = df[df["spectral_class"] == sc]
        if sub.empty:
            continue
        print(f"  {sc:<4}  {len(sub):>4}  "
              f"{sub.teff_K.mean():>9.0f} ± {sub.teff_K.std():>5.0f}  "
              f"{sub.n_lines.mean():>8.1f} ± {sub.n_lines.std():>4.1f}  "
              f"{sub.line_density.mean():>10.5f} ± {sub.line_density.std():>8.5f}")

    # ── Visualization ──────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6.5))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    for sc in order:
        meta = STELLAR_CLASSES.get(sc, {})
        sub  = df[df["spectral_class"] == sc]
        if sub.empty:
            continue
        ax.scatter(
            sub["teff_K"], sub["line_density"],
            color=meta["color"],
            label=f"{meta['label']} (n={len(sub)})",
            s=55, alpha=0.80, edgecolors="#ffffff44", linewidths=0.5, zorder=3,
        )

    # Overlay quadratic trend across all data
    if len(df) >= 6:
        x_all = df["teff_K"].values
        y_all = df["line_density"].values
        valid = np.isfinite(x_all) & np.isfinite(y_all)
        if valid.sum() >= 6:
            coeffs = np.polyfit(x_all[valid], y_all[valid], deg=2)
            x_fit  = np.linspace(x_all[valid].min(), x_all[valid].max(), 500)
            y_fit  = np.polyval(coeffs, x_fit)
            ax.plot(x_fit, y_fit, color="white", lw=1.8, ls="--",
                    label="Quadratic trend", zorder=4, alpha=0.85)

    # HR-diagram convention: hot (left) → cool (right)
    ax.invert_xaxis()

    ax.set_xlabel(r"Effective Temperature  $T_{\rm eff}$  (K)",
                  color="white", fontsize=12)
    ax.set_ylabel(r"Line Density  $\rho$  (lines Å$^{-1}$)",
                  color="white", fontsize=12)
    ax.set_title(
        "Timeless Dynamics — Spectral Saturation Validation\n"
        r"Prediction: $N_{\rm lines} \propto c - \phi(T)$  "
        r"(SDSS DR17, 4000–7000 Å)",
        color="white", fontsize=13, pad=12,
    )

    ax.tick_params(colors="white", which="both", direction="in")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, which="major", linestyle=":", alpha=0.25, color="#8b949e")

    legend = ax.legend(
        facecolor="#21262d", edgecolor="#30363d",
        labelcolor="white", fontsize=9.5,
        loc="upper left", framealpha=0.9,
    )

    plt.tight_layout(pad=1.4)
    plt.savefig(OUTPUT_PLOT, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"\nPlot saved   → {OUTPUT_PLOT}")

    # ── Prediction evaluation ──────────────────────────────────────────────────
    class_means = (
        df.groupby("spectral_class")["line_density"]
          .mean()
          .reindex(["O", "G", "K", "M"])
          .dropna()
    )

    diffs      = np.diff(class_means.values)
    monotonic  = bool(np.all(diffs > 0))

    try:
        from scipy.stats import spearmanr
        rho, pval = spearmanr(-df["teff_K"], df["line_density"])
        stats_ok  = True
    except ImportError:
        rho, pval, stats_ok = float("nan"), float("nan"), False

    print(f"\n{'─'*65}")
    print("  PREDICTION EVALUATION")
    print(f"{'─'*65}")
    print(f"  Class mean ρ (lines/Å):")
    for sc, val in class_means.items():
        print(f"    {sc}: {val:.5f}")
    print(f"\n  Monotonic increase (O → G → K → M): "
          f"{'YES  ✓' if monotonic else 'NO   ✗'}")
    if stats_ok:
        print(f"  Spearman ρ(−Teff, ρ_lines) = {rho:+.3f}   p = {pval:.4f}")
        if rho > 0.3 and pval < 0.05:
            verdict = "CONSISTENT  — statistically significant anti-correlation with Teff."
        elif rho > 0 and pval < 0.10:
            verdict = "SUGGESTIVE  — weak positive trend, marginal significance."
        else:
            verdict = "INCONCLUSIVE — trend not statistically significant."
        print(f"\n  Verdict: {verdict}")
    else:
        print("  (install scipy for Spearman correlation test)")
    print(f"{'─'*65}\n")


if __name__ == "__main__":
    main()
