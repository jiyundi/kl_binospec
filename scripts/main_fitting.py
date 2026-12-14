#!/usr/bin/env python3
"""Fit real Binospec slit observations with the Nautilus sampler.

The script performs the following steps:

1. Load data from dictionaries packed from observation.
2. Plot the stored asymmetric line profiles.
3. Run the Nautilus sampler.
4. Save posterior summaries.
5. Plot the best-fitting model and posterior distributions.

Examples
--------
Standard run:

    python main_fitting.py --slit-id 1 --run 1

Short test run:

    python main_fitting.py --slit-id 1 --test

Parallel run:

    python main_fitting.py --slit-id 1 --parallel
"""

import os

# Set this before importing NumPy and other numerical libraries.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from collections import Counter
import json
import time
from pathlib import Path

import galsim
import joblib
import numpy as np
import yaml

from core.fitting_result_utils import complete_flattened_fit_params
from core.make_config_dic import make_config_dic
from core.plot_corner import plot_corner
from core.post_fitting import plot_obs_fit_res
from core.find_post_mode import weighted_kde_mode
from core.find_post_median import weighted_median

from klm.line_profile_extraction import plot_lpf_diagnostics
from klm.nautilus_sampler import NautilusSampler
from klm.parameters import Parameters

# This setup must be called before importing matplotlib.pyplot.
from klm.safe_plot import setup

setup()

import matplotlib.pyplot as plt


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.serif": ["Helvetica", "Arial", "DejaVu Sans"],
    }
)





# ===========================================================================
# Main workflow
# ===========================================================================

# -----------------------------------------------------------------------
# 0. Parse command-line arguments
# -----------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description="Fit a real Binospec slit observation."
)

parser.add_argument(
    "--slit-id",
    "--slitID",
    dest="slit_id",
    type=int,
    default=18,
    help="Real slit index. Default: 1",
)

parser.add_argument(
    "--run",
    type=int,
    default=1,
    help="Run number. Default: 1",
)

parser.add_argument(
    "--test",
    action="store_true",
    help="Run a short test and skip final plots.",
)

parser.add_argument(
    "--parallel",
    action="store_true",
    help="Enable parallel sampling.",
)

parser.add_argument(
    "--job-script",
    type=Path,
    help="Slurm script for walltime fallback; defaults to KL_JOB_SCRIPT.",
)

parser.add_argument(
    "--skip_spec",
    nargs="*",
    type=int,
    default=[],
    help="Original zero-based PKL spectrum indices to exclude. Usage example: --skip_spec 0 2 5",
)

args = parser.parse_args()

slit_id    = args.slit_id
run_number = args.run
is_test    = args.test
use_parallel = args.parallel
skip_spec_idx = args.skip_spec


# -----------------------------------------------------------------------
# Paths: edit these directly when necessary
# -----------------------------------------------------------------------

pkl_folder = Path("binospec_pkl_new/pkl")
use_what_line_proflie = "meta" #"analytic", 

fiducial_yaml = Path(
    "../config/binospec_fid_params.yaml"
)

fitting_yaml = Path(
    "../config/binospec_fitting_params.yaml"
)

output_root = Path(".")
slit_folder = output_root / f"Slit_{slit_id:03d}"
run_folder = slit_folder / f"run0.{run_number:02d}"
diagnostic_folder = slit_folder / "diagnostics"

slit_folder.mkdir(parents=True, exist_ok=True)
run_folder.mkdir(parents=True, exist_ok=True)
diagnostic_folder.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------
# 1. Load real observation
# -----------------------------------------------------------------------

print()
print(
    f"Fitting Slit {slit_id:03d} "
    "............................................................."
)
print("Current time:", time.ctime())

data_info_path = pkl_folder / f"slit_{slit_id:03d}.pkl"

try:
    with data_info_path.open("rb") as file:
        data_info = joblib.load(file)
except FileNotFoundError:
    print("\033[43mWARNING:\033[0m " + f"PKL file not found at {data_info_path}. Skipped.")
    import sys; sys.exit(0)

# Remove specified spec by original PKL indices.
# Now we test if skip_spec_idx has illegal values
original_spec = data_info["spec"]
invalid_indices = sorted(set(skip_spec_idx) - set(range(len(original_spec))))
if invalid_indices:
    raise ValueError(f"Invalid original spectrum indices: {invalid_indices}")

# Remove the specified spectra
skip_spec_set = set(skip_spec_idx)
data_info["spec"] = [spec for i, spec in enumerate(original_spec)
                     if i not in skip_spec_set]

# Test if skip_spec_idx has excluded all spectra
if not data_info["spec"]:
    raise ValueError("All spectra were excluded; at least one is required.")

# Print the info
for idx in sorted(skip_spec_set):
    print(f"Excluded original PKL spectrum index {idx}.")

# Historic error: par_fit -> fid_params. Rename for clarity.
if "par_fit" in data_info:
    data_info["fid_params"] = Parameters._unflatten(data_info.pop("par_fit"))

# Recover wcs(galsim.wcs) from ap_wcs
ap_wcs = data_info['image']['meta']['ap_wcs']
data_info['image']['meta']['wcs'] = galsim.AstropyWCS(wcs=ap_wcs)

# -----------------------------------------------------------------------
# 1.1 Plot the asymmetric line profiles stored in the PKL
# -----------------------------------------------------------------------
for spec_idx, spectrum in enumerate(data_info["spec"]):
    line_profile = spectrum["meta"].get("line_profile")
    required = ("amp_raw", "mean", "std_left", "std_right", "bkg")
    if (not isinstance(line_profile, (tuple, list))
            or len(line_profile) != 2
            or not all(isinstance(component, dict)
                       and component.get("background_fitted")
                       and all(key in component for key in required)
                       for component in line_profile)):
        raise ValueError(
            f"Spectrum {spec_idx} has an old or incomplete line_profile in "
            f"{data_info_path}; regenerate this PKL with data_prep/main.py."
        )

    lpf = tuple(
        np.stack([component[key] for component in line_profile], axis=1)
        for key in required[:4]
    )
    print(f"Plotting the stored line profile for spec_idx {spec_idx}...")
    plot_lpf_diagnostics(
        lpf, spectrum["data"], spectrum["mask"],
        wavelength=spectrum["meta"]["lambda_grid"],
        line=spectrum["meta"]["line_species"], # Just meaning ONE line (e.g. Hb, O2, or other)
        row_background=line_profile[0]["bkg"],
        filename=str(
            diagnostic_folder / f"LPF_slit{slit_id:03d}_line{spec_idx}.png"
        ),
    )

# -----------------------------------------------------------------------
# 2. Load the fitting configuration
# -----------------------------------------------------------------------

with fiducial_yaml.open("r", encoding="utf-8") as file:
    fiducial_params = yaml.safe_load(file)

with fitting_yaml.open("r", encoding="utf-8") as file:
    fitting_params = yaml.safe_load(file)

# Based on the data spec list (requested and removed by user, if any),
# rewrite triplet-specific fitting parameters (e.g. I01_spec1, I01_spec2, I01_spec3).
line_counts = Counter(spec["meta"]["line_species"] for spec in data_info["spec"])
if "line_params" in fitting_params:

    # Take out the line_params ready to rewrite
    line_template = fitting_params.pop("line_params")

    # For each emission line:
    for line, count in line_counts.items():

        # Find the number of spectra for this line (e.g. 2 for Hb) and 
        # rewrite the fitting parameters for this line
        fitting_params[f"{line}_params"] = {
            name: setting for name, setting in line_template.items()
            if not ("_spec" in name and name.rsplit("_spec", 1)[-1].isdigit()
                    and int(name.rsplit("_spec", 1)[-1]) > count)
        }

# This variable will find emission lines from spectra (after removal, if any)
line_species = [
    spectrum["meta"]["line_species"]
    for spectrum in data_info["spec"]
]

config_dict = make_config_dic(
    line_species,
    fitting_params,
    fiducial_params,
    log10_Mstar=data_info["galaxy"]["log10_Mstar"],
    log10_Mstar_err=data_info["galaxy"]["log10_Mstar_err"],
    use_what_line_proflie=use_what_line_proflie,
)

nautilus_sampler = NautilusSampler(
    data_info,
    config_dict,
    not is_test,
)

print("\nSampler priors:")

for parameter, prior in nautilus_sampler.config.params.prior.items():
    if isinstance(prior, list):
        print(f"  {parameter}: {prior}")
    else: 
        print(f"  {parameter}: loc = {10**prior.kwds['loc']:.1f} (norm),", 
              f"scale = {10**prior.kwds['scale']:.2f} (norm log10)")

# -----------------------------------------------------------------------
# 3. Run the Nautilus sampler
# -----------------------------------------------------------------------

print("\nStarting Nautilus sampling.")

start_time = time.perf_counter()

sampler = nautilus_sampler.run(
    output_dir=str(run_folder),
    test_run=is_test,
    run_num=run_number,
    parallel=use_parallel,
    job_script=args.job_script or os.environ.get("KL_JOB_SCRIPT"),
)

if sampler is None or (not is_test and not nautilus_sampler.last_run_complete):
    print("Nautilus stopped before convergence; resubmit the same slit and run to continue.")
    raise SystemExit(0)

points, log_weights, log_likelihoods = sampler.posterior()

elapsed_time = time.perf_counter() - start_time

print(f"Total fitting time: {elapsed_time:.1f} s")

# -----------------------------------------------------------------------
# 4. Save the highest-weight posterior samples
# -----------------------------------------------------------------------

# Shift log weights before exponentiation for numerical stability.
sample_weights = np.exp(
    log_weights - np.max(log_weights)
)

output_samples = np.column_stack(
    (
        sample_weights,
        log_likelihoods,
        points,
    )
)

# Save samples in the top 5% by posterior weight.
weight_threshold = np.percentile(
    sample_weights,
    95,
)

high_weight_mask = sample_weights >= weight_threshold
selected_samples = output_samples[high_weight_mask]

posterior_header = (
    "weight logl "
    + " ".join(nautilus_sampler.config.params.names)
)

posterior_path = slit_folder / "post.txt"

np.savetxt(
    posterior_path,
    selected_samples,
    header=posterior_header,
    comments="",
)

print(
    f"Saved {selected_samples.shape[0]} of "
    f"{output_samples.shape[0]} posterior samples to "
    f"{posterior_path}."
)

# -----------------------------------------------------------------------
# 5. Calculate and save posterior summaries
# -----------------------------------------------------------------------

if not is_test:
    parameter_names = nautilus_sampler.config.params.names

    # Maximum-likelihood point.
    maximum_likelihood_point = points[
        np.argmax(log_likelihoods)
    ]

    maximum_likelihood_dict = dict(
        zip(parameter_names, maximum_likelihood_point)
    )

    # Normalize posterior weights.
    posterior_weights = sample_weights / sample_weights.sum()

    # Weighted marginal median of each parameter.
    median_point = np.array(
        [
            weighted_median(
                points[:, parameter_index],
                posterior_weights,
            )
            for parameter_index in range(points.shape[1])
        ]
    )

    median_dict = dict(
        zip(parameter_names, median_point)
    )

    # Weighted marginal KDE mode of each parameter.
    #
    # This is a collection of one-dimensional marginal modes. It is not
    # necessarily the joint posterior mode.
    mode_point = np.array(
        [
            weighted_kde_mode(
                points[:, parameter_index],
                posterior_weights,
            )
            for parameter_index in range(points.shape[1])
        ]
    )

    mode_dict = dict(
        zip(parameter_names, mode_point)
    )

    output_summary = {
        "fid_params": fiducial_params,
        "fitting_params": fitting_params,
        "maximum_likelihood": {
            "point": {
                key: float(value)
                for key, value in maximum_likelihood_dict.items()
            },
            "log_likelihood": float(
                np.max(log_likelihoods)
            ),
        },
        "posterior_median": {
            "point": {
                key: float(value)
                for key, value in median_dict.items()
            },
        },
        "posterior_marginal_mode": {
            "point": {
                key: float(value)
                for key, value in mode_dict.items()
            },
        },
    }

    best_fit_path = slit_folder / "best_fit.json"

    with best_fit_path.open("w", encoding="utf-8") as file:
        json.dump(
            output_summary,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Saved posterior summary to {best_fit_path}.")

# -----------------------------------------------------------------------
# 6. Plot a representative posterior model
# -----------------------------------------------------------------------

if not is_test:
    print(
        "Plotting posterior marginal-mode comparison with "
        "the observed spectrum/image."
    )

    fitting_params_flat = Parameters._flatten(
        fitting_params,
        level=1,
    )

    fitting_parameter_template = complete_flattened_fit_params(
        fitting_params_flat,
        line_species=(
            nautilus_sampler
            .config
            .galaxy_params
            .line_species
        ),
    )

    representative_fit_dict = (
        nautilus_sampler.params.gen_param_dict(
            fitting_parameter_template.keys(),
            mode_dict.values(),
        )
    )

    plot_obs_fit_res(
        data_info,
        nautilus_sampler,
        representative_fit_dict,
        fitting_params,
        slit_id,
        save_path=str(slit_folder),
    )

    print("Model-comparison plotting done.")

else:
    print(
        "Model-comparison plotting skipped because this is "
        "a test run."
    )

# -----------------------------------------------------------------------
# 7. Plot the posterior corner diagram
# -----------------------------------------------------------------------

if not is_test:
    plot_corner(
        [str(posterior_path)],
        [f"#{slit_id}"],
        contour_color="dimgray",
        read_latex_from=fitting_params,
        corner_name=str(slit_folder / "corner_all.png"),
    )

    print("Corner plotting done.")

else:
    print(
        "Corner plotting skipped because this is a test run."
    )

print("Run finished.")
