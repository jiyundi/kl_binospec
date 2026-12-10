import warnings
import numpy as np
import astropy.units as u
from scipy.optimize import curve_fit


def two_half_gaussians(x, amp, mu, sigma_left, sigma_right):
    """Evaluate a split Gaussian using wavelength values in angstroms."""
    sigma = np.where(x < mu, sigma_left, sigma_right)
    return amp * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def asymmetric_doublet(x,
                       amp1, mu1, sigma1_left, sigma1_right,
                       amp2, dmu, sigma2_left, sigma2_right):
    """Evaluate an asymmetric doublet with mu2 = mu1 + dmu."""
    mu2 = mu1 + dmu

    return (
        two_half_gaussians(
            x, amp1, mu1, sigma1_left, sigma1_right
        )
        + two_half_gaussians(
            x, amp2, mu2, sigma2_left, sigma2_right
        )
    )


def _as_angstrom_values(value):
    """Convert a wavelength quantity to angstroms or accept values in angstroms."""
    if isinstance(value, u.Quantity):
        return value.to_value(u.Angstrom)
    return np.asarray(value, dtype=float)


def _average_neighboring_rows(data, wave, y):
    """Interpolate up to three adjacent rows onto row y's grid and average."""
    row_indices = range(max(0, y - 1), min(data.shape[0], y + 2))
    x_reference = wave[y]
    interpolated_rows = []

    for row in row_indices:
        wave_row = wave[row]
        flux_row = data[row]
        valid = np.isfinite(wave_row) & np.isfinite(flux_row)
        if np.count_nonzero(valid) < 2:
            continue

        wave_valid = wave_row[valid]
        flux_valid = flux_row[valid]
        # Sort the wavelengths before dropping duplicates for interpolation.
        order = np.argsort(wave_valid)
        wave_valid, unique_idx = np.unique(wave_valid[order], return_index=True)
        flux_valid = flux_valid[order][unique_idx]
        interpolated_rows.append(
            np.interp(x_reference, wave_valid, flux_valid, left=np.nan, right=np.nan)
        )

    if not interpolated_rows:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(interpolated_rows, axis=0)


def fit_asymmetric_line_profiles(
        data, wavelength, line, doublets=("O2",),
        sigma_bounds_pix=(1.0, 20.0),
        separation_bounds_pix=(4.0, 12.0), initial_sigma_pix=3.0,
        mask=None, return_background=False):
    """Fit a line and constant background to each three-row averaged spectrum.

    Each row's fit uses its own wavelength grid and the masked mean of that
    row and its two neighbors. At the slit edges, only available rows are
    averaged. If ``return_background`` is true, append the fitted backgrounds
    to the usual (amp, center, left width, right width) result. Wavelengths
    and widths are returned as angstrom quantities. True mask pixels are used.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be a two-dimensional array with shape (ny, nx)")
    ny, nx = data.shape
    wave = _as_angstrom_values(wavelength)
    if wave.shape != data.shape:
        raise ValueError("wavelength must have the same shape (ny, nx) as data")
    if mask is None:
        mask = np.ones(data.shape, dtype=bool)
    else:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != data.shape:
            raise ValueError("mask must have the same shape (ny, nx) as data")

    delta_lambda = np.nanmedian(np.abs(np.diff(wave, axis=1)))
    if not np.isfinite(delta_lambda) or delta_lambda <= 0:
        raise ValueError("Cannot determine a finite, positive wavelength spacing")
    min_sigma, max_sigma = np.asarray(sigma_bounds_pix) * delta_lambda
    min_separation, max_separation = np.asarray(separation_bounds_pix) * delta_lambda
    sigma0 = initial_sigma_pix * delta_lambda
    if min_sigma <= 0 or max_sigma <= min_sigma:
        raise ValueError("sigma_bounds_pix must be positive and strictly increasing")
    if min_separation <= 0 or max_separation <= min_separation:
        raise ValueError("separation_bounds_pix must be positive and strictly increasing")

    use_doublet = line in doublets
    line_function = asymmetric_doublet if use_doublet else two_half_gaussians
    def fit_function(x, *parameters):
        return line_function(x, *parameters[:-1]) + parameters[-1]

    amp = np.full((ny, 2), np.nan)
    center = np.full((ny, 2), np.nan)
    sigma_left = np.full((ny, 2), np.nan)
    sigma_right = np.full((ny, 2), np.nan)
    backgrounds = np.full(ny, np.nan)
    masked_data = np.where(mask, data, np.nan)

    for y in range(ny):
        valid = mask[y] & np.isfinite(data[y]) & np.isfinite(wave[y])
        n_parameters = 9 if use_doublet else 5
        if np.count_nonzero(valid) <= n_parameters:
            continue
        x = wave[y, valid]
        order = np.argsort(x)
        x = x[order]

        # Fit the masked three-row average on the current row's wavelength grid.
        averaged = _average_neighboring_rows(masked_data, wave, y)
        if averaged is None:
            continue
        fit_flux = averaged[valid][order]
        if not np.all(np.isfinite(fit_flux)):
            continue

        # The median supplies a starting value, never a fixed subtraction:
        # broad doublet wings can cover more than half of the crop.
        initial_background = np.median(fit_flux)
        initial_signal = fit_flux - initial_background
        wave_min, wave_max = x[0], x[-1]
        center_margin = 2.0 * delta_lambda
        center_low, center_high = wave_min + center_margin, wave_max - center_margin
        if center_low >= center_high:
            continue

        if not use_doublet:
            peak = np.argmax(initial_signal)
            p0 = [max(initial_signal[peak], 1e-3),
                  np.clip(x[peak], center_low, center_high), sigma0, sigma0]
            lower = [0.0, center_low, min_sigma, min_sigma]
            upper = [2*max(initial_signal[peak], 1e-3), center_high, max_sigma, max_sigma]
        else:
            peak1 = np.argmax(initial_signal)
            remaining = initial_signal.copy()
            remaining[np.abs(x - x[peak1]) < min_separation] = -np.inf
            if not np.any(np.isfinite(remaining)):
                continue
            blue, red = sorted((peak1, np.argmax(remaining)))
            mu1_high = center_high - min_separation
            if center_low >= mu1_high:
                continue
            p0 = [max(initial_signal[blue], 1e-3),
                  np.clip(x[blue], center_low, mu1_high), sigma0, sigma0,
                  max(initial_signal[red], 1e-3),
                  np.clip(x[red] - x[blue], min_separation, max_separation),
                  sigma0, sigma0]
            lower = [0.0, center_low, min_sigma, min_sigma,
                     0.0, min_separation, min_sigma, min_sigma]
            upper = [2*max(initial_signal[blue], 1e-3), mu1_high, max_sigma, max_sigma,
                     2*max(initial_signal[red ], 1e-3), max_separation, max_sigma, max_sigma]

        initial_line = np.clip(np.asarray(p0), np.asarray(lower) + 1e-10,
                               np.asarray(upper) - 1e-10)

        # Limit background/wing degeneracy in faint rows using the low-flux
        # pixels, while allowing the line-dominated median to be much higher.
        flux_median = np.median(fit_flux)
        low_flux = fit_flux[fit_flux <= flux_median]
        low_scatter = max(np.std(low_flux), np.finfo(float).eps)
        background_low = np.quantile(fit_flux, 0.2) - 1.5 * low_scatter
        background_high = flux_median
        if background_high - background_low <= 1e-8:
            continue
        initial_background = np.clip(initial_background,
                                     background_low + 1e-10,
                                     background_high - 1e-10)
        initial_parameters = np.r_[initial_line, initial_background]
        bounds = ([*lower, background_low], [*upper, background_high])

        # The averaged spectrum supplies both the initial guess and the fit data.
        try:
            fitted, _ = curve_fit(
                fit_function, x, fit_flux, p0=initial_parameters,
                bounds=bounds, maxfev=20000)
        except (RuntimeError, ValueError, FloatingPointError):
            continue

        if not use_doublet:
            a, mu, left, right, background = fitted
            amp[y] = [a, 0.0]
            center[y] = [mu, np.nan]
            sigma_left[y] = [left, 0.0]
            sigma_right[y] = [right, 0.0]
        else:
            a1, mu1, left1, right1, a2, dmu, left2, right2, background = fitted
            mu2 = mu1 + dmu
            if mu2 > center_high:
                continue
            amp[y] = [a1, a2]
            center[y] = [mu1, mu2]
            sigma_left[y] = [left1, left2]
            sigma_right[y] = [right1, right2]
        backgrounds[y] = background

    result = (amp, center * u.Angstrom,
              sigma_left * u.Angstrom, sigma_right * u.Angstrom)
    return (*result, backgrounds) if return_background else result


def _reconstruct_profiles(wave, amp, mu, sigma_left, sigma_right, valid_fit):
    """Evaluate each valid peak on its own row's wavelength grid."""
    restored = np.full(wave.shape, np.nan, dtype=float)
    min_sigma = np.finfo(float).eps
    for y, wavelengths in enumerate(wave):
        valid_wave = np.isfinite(wavelengths)
        peaks = np.flatnonzero(valid_fit[y])
        if not valid_wave.any() or not peaks.size:
            continue

        model = np.zeros(wavelengths.shape, dtype=float)
        for peak in peaks:
            model[valid_wave] += two_half_gaussians(
                wavelengths[valid_wave], amp[y, peak], mu[y, peak],
                max(sigma_left[y, peak], min_sigma),
                max(sigma_right[y, peak], min_sigma),
            )
        restored[y] = model
    return restored


def _profile_residuals(data, restored, spec_var, row_background=None):
    """Subtract the fitted row background, or the legacy global median."""
    if row_background is None:
        background = np.nanmedian(data)
        background_label = f"bkg: {background:.1f} (global)"
    else:
        row_background = np.asarray(row_background, dtype=float)
        if row_background.shape != (data.shape[0],):
            raise ValueError("row_background must have one value per spatial row")
        background = row_background[:, None]
        background_label = "fitted bkg per row"
    residual = (data - background) - restored
    if spec_var is None:
        return residual, residual, f"Data - bkg - restored\n({background_label})"

    valid_var = np.isfinite(spec_var) & (spec_var > 0)
    spec_err = np.full(data.shape, np.nan)
    spec_err[valid_var] = np.sqrt(spec_var[valid_var])
    title = r"(Data - bkg - restored) / $\sqrt{\rm var}$"
    return residual, residual / spec_err, f"{title}\n({background_label})"


def plot_lpf_diagnostics(
        LPFs,
        spec_data,
        spec_mask,
        wavelength,
        line,
        spec_var=None,
        doublets=("O2",),
        filename="test_LPF_A.jpg",
        plot_with=None, label_of_plot_with=None, plot_with_color='red',
        row_background=None
    ):
    """Reconstruct line profiles, save diagnostic plots, and return residuals.

    LPFs is the tuple (amp, mu, sigma_left, sigma_right), with each array
    shaped (ny, 2). Plain wavelength, center, and width arrays are in angstroms.
    The wavelength grid and spec_mask must match spec_data. True mask entries
    mark valid data. If spec_var is given, the residual panel shows the
    residual divided by the square root of the variance.

    Returns
    -------
    restored : ndarray, shape (ny, nx)
        Reconstructed emission lines without a background.
    residual : ndarray, shape (ny, nx)
        Data minus the fitted row background (or legacy global median)
        and reconstructed lines.
        The returned residual is in flux units.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.axes_grid1 import make_axes_locatable

    Amp, Mu, sigma_l, sigma_r = LPFs

    Amp = np.asarray(Amp, dtype=float)
    Mu = _as_angstrom_values(Mu)
    sigma_l = _as_angstrom_values(sigma_l)
    sigma_r = _as_angstrom_values(sigma_r)
    wave = _as_angstrom_values(wavelength)

    spec_data = np.asarray(spec_data, dtype=float)
    spec_mask = np.asarray(spec_mask, dtype=bool)

    if spec_data.ndim != 2:
        raise ValueError("spec_data must be a two-dimensional array")

    ny, nx = spec_data.shape

    if spec_mask.shape != (ny, nx):
        raise ValueError("spec_mask must have the same shape as spec_data")

    if wave.shape != (ny, nx):
        raise ValueError(
            "wavelength must have the same shape (ny, nx) as spec_data"
        )

    for name, parameter in (
        ("Amp", Amp),
        ("Mu", Mu),
        ("sigma_l", sigma_l),
        ("sigma_r", sigma_r),
    ):
        if parameter.shape != (ny, 2):
            raise ValueError(
                f"{name} must have shape ({ny}, 2), "
                f"got {parameter.shape}"
            )

    if spec_var is not None:
        spec_var = np.asarray(spec_var, dtype=float)

        if spec_var.shape != (ny, nx):
            raise ValueError(
                "spec_var must have the same shape as spec_data"
            )

    use_doublet = line in doublets
    n_lines = 2 if use_doublet else 1
    valid_fit = (
        np.isfinite(Amp) & np.isfinite(Mu)
        & np.isfinite(sigma_l) & np.isfinite(sigma_r)
        & (Amp >= 0) & (sigma_l > 0) & (sigma_r > 0)
    )[:, :n_lines]

    arr = np.where(spec_mask, spec_data, np.nan)
    restored = _reconstruct_profiles(wave, Amp, Mu, sigma_l, sigma_r, valid_fit)
    restored = np.where(spec_mask, restored, np.nan)
    if spec_var is not None:
        spec_var = np.where(spec_mask, spec_var, np.nan)
    residual, residual_for_plot, residual_title = _profile_residuals(
        arr, restored, spec_var, row_background=row_background
    )

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
    panels = [
        (axes[0, 0], arr, "Data", "viridis"),
        (
            axes[0, 1], restored,
            "Asymmetric LPF restored\n(from data, not from velocity model)",
            "viridis",
        ),
        (axes[1, 1], residual_for_plot, residual_title, "coolwarm"),
    ]
    ax_lpf = axes[1, 0]
    divider = make_axes_locatable(ax_lpf)
    ax_sigma = divider.append_axes("left", size="60%", pad=0.02, sharey=ax_lpf)

    all_rows = np.arange(ny)
    y_grid = np.broadcast_to(all_rows[:, None].astype(float), wave.shape)

    for ax_image, image, title, cmap in panels:
        plot_kwargs = {
            "shading": "auto",
            "cmap": cmap,
            "rasterized": True,
        }

        # Center the residual color scale on zero.
        if cmap == "coolwarm":
            finite = image[np.isfinite(image)]

            if finite.size:
                vmax = np.nanpercentile(np.abs(finite), 99)

                if np.isfinite(vmax) and vmax > 0:
                    plot_kwargs.update(vmin=-vmax, vmax=vmax)

        # Plot each pixel at its wavelength, which can vary by spatial row.
        im = ax_image.pcolormesh(
            wave,                        # shape (ny, nx), in angstroms
            y_grid,                      # shape (ny, nx)
            np.ma.masked_invalid(image),
            **plot_kwargs
        )

        ax_image.set_title(title)
        ax_image.set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
        ax_image.set_ylabel("Spatial row")
        ax_image.grid(linestyle=':', color='gray', alpha=1)
        fig.colorbar(im, ax=ax_image)

    # Scale opacity by the largest amplitude across the active peaks.
    amp_used = Amp[:, :n_lines]
    finite_amps = amp_used[np.isfinite(amp_used) & (amp_used >= 0)]
    max_alpha = finite_amps.max() if finite_amps.size else np.nan
    markers = ("|", ".")
    colors = ("blue", "tab:orange")

    for num in range(n_lines):
        valid = valid_fit[:, num]
        ys = all_rows[valid]
        centers = Mu[valid, num]
        amps = Amp[valid, num]
        xerr_left = sigma_l[valid, num]
        xerr_right = sigma_r[valid, num]

        # NaNs break the width curves at rows with invalid fits.
        sigma_left_plot = np.where(valid, sigma_l[:, num], np.nan)
        sigma_right_plot = np.where(valid, sigma_r[:, num], np.nan)
        for side, widths, linestyle in (
            ("left", sigma_left_plot, "--"),
            ("right", sigma_right_plot, "-"),
        ):
            ax_sigma.plot(
                widths, all_rows, color=colors[num], linestyle=linestyle,
                linewidth=1.2, label=rf"L#{num + 1}: {side} $\sigma$",
            )

        if centers.size == 0:
            continue

        if np.isfinite(max_alpha) and max_alpha > 0:
            alphas = np.clip(
                amps / max_alpha,
                0.0,
                1.0,
            )
        else:
            alphas = np.ones_like(amps)

        # Use the highest-amplitude point for the legend entry.
        label_index = int(np.nanargmax(amps))

        points = zip(centers, ys, xerr_left, xerr_right, alphas)
        for i, (center, y, xl, xr, alpha) in enumerate(points):
            ax_lpf.errorbar(
                center,
                y,
                xerr=np.array([[xl], [xr]]),
                alpha=float(alpha),
                fmt=markers[num],
                capsize=5,
                color=colors[num],
                label=f"Line {num + 1}" if i == label_index else None,
            )

    # The overlay is a single profile, shown on the last active peak's rows.
    if plot_with is not None:
        overlay_rows = valid_fit[:, -1]
        overlay_centers, overlay_left, overlay_right = (
            values[overlay_rows].to_value(u.Angstrom) for values in plot_with[1:4]
        )
        ax_lpf.errorbar(
            overlay_centers,
            all_rows[overlay_rows],
            xerr=np.array([overlay_left, overlay_right]),
            fmt='x',
            color=plot_with_color,
            alpha=0.5,
            capsize=5,
            label=label_of_plot_with,
            zorder=-1,
        )

        for side, values, color, linestyle in (
            ("left", overlay_left, plot_with_color, "--"),
            ("right", overlay_right, "magenta", "-"),
        ):
            widths = np.full(ny, np.nan)
            widths[overlay_rows] = values
            ax_sigma.plot(
                widths, all_rows, color=color, alpha=0.5, linestyle=linestyle,
                linewidth=1.5, label=rf"L#{n_lines}: {side} $\sigma$",
            )

    ax_lpf.set_title(
        f"{line}: asymmetric "
        + ("double-line" if use_doublet else "single-line")
        + " fit"
    )
    ax_lpf.set_xlabel(r"Wavelength [$\mathrm{\AA}$]")
    ax_lpf.set_ylabel("Spatial row")
    ax_lpf.set_ylim(-0.5, ny - 0.5)
    ax_lpf.grid(linestyle=':', color='gray', alpha=1)

    # Show shared y tick labels on the leftmost panel.
    ax_lpf.tick_params(axis="y", labelleft=False)

    ax_sigma.set_xlabel(r"$\sigma$ [$\mathrm{\AA}$]")
    ax_sigma.set_ylabel("Spatial row")
    ax_sigma.grid(linestyle=":", color="gray", alpha=1)
    ax_sigma.legend(fontsize=8)

    handles, _ = ax_lpf.get_legend_handles_labels()
    if handles:
        ax_lpf.legend(fontsize=10)

    if np.isfinite(max_alpha) and max_alpha > 0:
        add_colorbar_by_alpha(
            plt,
            fig,
            ax_lpf,
            "blue",
            label="amp",
            bar_low=0,
            bar_high=max_alpha,
        )

    fig.tight_layout()
    fig.savefig(
        filename,
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    return restored, residual


def add_colorbar_by_alpha(plt, fig, ax, color, label="label", bar_low=0, bar_high=1):
    """Add a colorbar with opacity proportional to the value."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgb

    rgb = to_rgb(color)
    cmap = LinearSegmentedColormap.from_list("AlphaMap", [(*rgb, 0), (*rgb, 1)])
    norm = Normalize(vmin=bar_low, vmax=bar_high)
    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    return fig.colorbar(mappable, ax=ax, label=label)


if __name__ == "__main__":
    import joblib
    from pathlib import Path

    slitnum, spec_idx = 18, 6-1
    data_info_path = Path(f"../scripts/binospec_pkl_new/pkl/slit_{slitnum:03d}.pkl")
    diagnostic_folder = Path(f"./")

    try:
        with data_info_path.open("rb") as file:
            data_info = joblib.load(file)
    except FileNotFoundError:
        print("\033[43mWARNING:\033[0m " + f"PKL file not found at {data_info_path}. Skipped.")
        import sys; sys.exit(0)

    spectrum = data_info["spec"][spec_idx]

    # =================================================
    # Option 1: read LPF from data
    # line_profile = spectrum["meta"].get("line_profile")

    # Option 2: redo LPF extraction now and overwrite
    # Erase bad pixels (high flux) behind the mask
    # spectrum_data = np.where(
    #     spectrum["mask"], 
    #     spectrum['data'].copy(), 
    #     np.nanmedian(spectrum['data'][spectrum["mask"]])                  
    # )
    spectrum_data = spectrum['data']

    # Copied from _extract_line_profile() in line_pipeline.py(196)
    full_rows = spectrum['data'].shape[0]
    rows, cols = np.where(spectrum['coverage_mask'])
    row_start = int(rows.min())
    amp, mean, sigma_left, sigma_right, background = fit_asymmetric_line_profiles(
        spectrum_data, 
        spectrum["meta"].get("lambda_grid"), 
        line=spectrum["meta"].get("line_species"), 
        mask=spectrum["mask"], 
        return_background=True
    )

    normalized_amp = amp.copy()
    for component in range(2):
        column = normalized_amp[:, component]
        if np.any(np.isfinite(column)):
            maximum = np.nanmax(column)
            if maximum > 0:
                column /= maximum

    reliable = np.all(np.isfinite(normalized_amp), axis=1)
    normalized_amp[~reliable] = 0.0
    rows = slice(row_start, row_start + spectrum['data'].shape[0])
    profiles = []
    for component in range(2):
        amplitude = np.zeros(full_rows)
        amplitude[rows] = normalized_amp[:, component]
        reliability = np.zeros(full_rows, dtype=bool)
        reliability[rows] = reliable

        center = np.full(full_rows, np.nan) * u.Angstrom
        left_width = np.full(full_rows, np.nan) * u.Angstrom
        right_width = np.full(full_rows, np.nan) * u.Angstrom
        center[rows] = mean[:, component]
        left_width[rows] = sigma_left[:, component]
        right_width[rows] = sigma_right[:, component]

        profiles.append({
            'amp': amplitude,
            'amp_raw': np.pad(amp[:, component],
                                (row_start, full_rows - rows.stop),
                                constant_values=0),
            'mean': center,
            'std_left': left_width,
            'std_right': right_width,
            'reliability': reliability,
            'bkg': np.pad(background,
                            (row_start, full_rows - rows.stop),
                            constant_values=np.nan),
            'background_fitted': True,
        })
    line_profile = tuple(profiles)
    # =================================================
    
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
        line=spectrum["meta"]["line_species"],
        row_background=line_profile[0]["bkg"],
        filename=str(
            diagnostic_folder / f"LPF_slit{slitnum:03d}_line{spec_idx}.png"
        ),
    )
