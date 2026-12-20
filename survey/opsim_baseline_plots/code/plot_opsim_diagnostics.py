"""Survey-strategy diagnostics for the OpSim ``baseline_v5.0.0`` 10-year sim.

Writes one multi-page PDF: a summary page, then sky coverage in Alt/Az and
RA/Dec, the airmass distribution, rotator-telescope-position and
visit-to-visit rotator motion, and the visit count per night.

Run as::

    python survey/opsim_baseline_plots/code/plot_opsim_diagnostics.py
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages

from rubinwork.common import study_run

from load_opsim import DEFAULT_DB, load_observations


def _description_page(pdf, data, db_path):
    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.08, 0.92, "OpSim baseline_v5.0.0: survey-strategy diagnostics",
              fontsize=14, weight="bold")
    n_nights = data["night"].max() - data["night"].min() + 1
    text = (
        f"Source: {db_path}\n"
        f"{len(data)} visits over {n_nights:.0f} nights (10-year baseline).\n\n"
        "Panels: Alt/Az sky coverage, airmass histogram, RA/Dec sky coverage,\n"
        "rotator-telescope-position histogram, visit-to-visit rotator motion,\n"
        "and the visit count per night.\n\n"
        f"Median airmass: {data['airmass'].median():.3f} (dimensionless).\n"
        f"Median |rotator motion| between visits: "
        f"{np.nanmedian(np.abs(data['delta_rotTelPos'])):.2f} deg."
    )
    fig.text(0.08, 0.80, text, fontsize=10, va="top")
    pdf.savefig(fig)
    plt.close(fig)


def plot_altaz(data, pdf):
    fig, ax = plt.subplots(figsize=(7, 6))
    h = ax.hexbin(data["azimuth"], data["altitude"], gridsize=60)
    ax.set_xlabel("azimuth [deg]")
    ax.set_ylabel("altitude [deg]")
    ax.set_title("OpSim baseline_v5.0.0: visit sky coverage in Alt/Az")
    fig.colorbar(h, ax=ax, label="visits per bin")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_airmass(data, pdf):
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(data["airmass"], bins=100)
    ax.set_xlabel("airmass (dimensionless)")
    ax.set_ylabel("visits")
    ax.set_title("OpSim baseline_v5.0.0: airmass distribution")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_radec(data, pdf):
    fig, ax = plt.subplots(figsize=(7, 6))
    h = ax.hexbin(data["fieldRA"], data["fieldDec"], vmax=1000.0, gridsize=80)
    ax.set_xlabel("field RA [deg]")
    ax.set_ylabel("field Dec [deg]")
    ax.set_title("OpSim baseline_v5.0.0: visit sky coverage in RA/Dec")
    fig.colorbar(h, ax=ax, label="visits per bin (capped at 1000)")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_rotator(data, pdf):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].hist(data["rotTelPosf"], bins=100)
    axes[0].set_xlabel("rotator telescope position [deg]")
    axes[0].set_ylabel("visits")
    axes[0].set_title("rotator position")

    axes[1].hist(data["delta_rotTelPos"].dropna(), bins=100)
    axes[1].set_xlabel("rotator motion since last visit [deg]")
    axes[1].set_ylabel("visits")
    axes[1].set_yscale("log")
    axes[1].set_title("rotator motion")

    fig.suptitle("OpSim baseline_v5.0.0: rotator telescope position")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def plot_cadence(data, pdf):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(data["night"], bins=100)
    ax.set_xlabel("night number")
    ax.set_ylabel("visits")
    ax.set_title("OpSim baseline_v5.0.0: visits per night over 10 years")
    fig.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)


def summarize(data):
    """Print the numbers behind the plots."""
    print(f"visits: {len(data)}")
    print(f"nights: {data['night'].min():.0f} to {data['night'].max():.0f}")
    print(f"median airmass: {data['airmass'].median():.3f} (dimensionless)")
    print(f"median altitude: {data['altitude'].median():.2f} deg")
    print(f"median |rotator motion|: "
          f"{np.nanmedian(np.abs(data['delta_rotTelPos'])):.2f} deg")
    frac_big_move = (np.abs(data["delta_rotTelPos"]) > 90.0).mean()
    print(f"fraction of visits with |rotator motion| > 90 deg: "
          f"{frac_big_move:.3f} (dimensionless)")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=DEFAULT_DB, help="OpSim sqlite path")
    ap.add_argument("--label", default="opsim_diagnostics",
                    help="study_run label, also the PDF file name")
    args = ap.parse_args()

    data = load_observations(args.db)
    summarize(data)

    run = study_run("survey/opsim_baseline_plots", args.label)
    pdf_path = run.path / f"{args.label}.pdf"
    with PdfPages(pdf_path) as pdf:
        _description_page(pdf, data, args.db)
        plot_altaz(data, pdf)
        plot_airmass(data, pdf)
        plot_radec(data, pdf)
        plot_rotator(data, pdf)
        plot_cadence(data, pdf)
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    main()
