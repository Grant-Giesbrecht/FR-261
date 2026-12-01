"""
Plot a 2D (pump frequency x pump power) waterfall sweep, as saved by waterfall_triple_sweep.py.

The sweep stores one VNA trace per (pump freq, pump power) point as flat lists. Here they are
regrouped by pump power:

  Fig 1 - one color plot per pump power (VNA freq vs pump freq), shared color scale + colorbar.
  Fig 2 - one slice plot per pump power, with slices taken at several pump frequencies.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from stardust.tome import tome_to_dict
from stardust.units import lin_to_dB
import argparse
from scipy.ndimage import uniform_filter1d


def closest_indices(freq, target):
    """Index into sorted array `freq` of the nearest value for each entry in `target`."""
    freq = np.asarray(freq)
    target = np.asarray(target)

    idx = np.searchsorted(freq, target)
    idx = np.clip(idx, 1, len(freq) - 1)
    left = freq[idx - 1]
    right = freq[idx]
    closer_left = np.abs(target - left) <= np.abs(target - right)
    return np.where(closer_left, idx - 1, idx).tolist()


def get_sample_indices(length, N):
    """
    Return N unique, sorted indices into range(length),
    always including 0 and length-1, spaced as evenly as possible.
    """
    if N <= 1:
        return [0] if N == 1 else []
    if N > length:
        raise ValueError(f"N={N} must not exceed length={length} to guarantee uniqueness")

    idx = np.round(np.linspace(0, length - 1, N)).astype(int)

    # forward pass: resolve any duplicate/non-increasing indices
    for i in range(1, N):
        if idx[i] <= idx[i - 1]:
            idx[i] = idx[i - 1] + 1

    # backward pass: if forward pass pushed last index out of bounds, fix from the end
    if idx[-1] > length - 1:
        idx[-1] = length - 1
        for i in range(N - 2, -1, -1):
            if idx[i] >= idx[i + 1]:
                idx[i] = idx[i + 1] - 1

    return idx


def smooth_2d_moving_average(data: np.ndarray, window_size: int = 5, axis: int = -1) -> np.ndarray:
    """Moving average along `axis` of a 2D array (same shape out)."""
    return uniform_filter1d(data, size=window_size, axis=axis, mode='nearest')


def grid_shape(n):
    """(rows, cols) for n subplots, roughly square, wider than tall."""
    cols = int(np.ceil(np.sqrt(n)))
    return int(np.ceil(n / cols)), cols


def plot_double_waterfall(filename:str, num_slices:int=5, lower_mask_bound:float=None, upper_mask_bound:float=None, alpha:float=1, color_override:tuple=None, rich_show:bool=False, smooth:bool=False, xmax:float=None, slice_list:list=None, savefile:str=None, show_fig:bool=True, power_list:list=None):
    """
    Plot a pump-frequency x pump-power sweep.

    slice_list: pump frequencies (GHz) to slice at in Fig. 2 (overrides num_slices).
    power_list: pump powers (dBm) to show; each snaps to the nearest measured power. Default: all.
    savefile:   [color_plot_path, slice_plot_path] to save PNGs.
    Returns [fig1, fig2] if show_fig is False.
    """
    data_packet = tome_to_dict(filename)
    dataset = data_packet['all_data']

    # Unpack dataset: flat lists, one entry per (pump freq, pump power) point
    all_vna_freq = np.array(dataset['vna_freq'])
    all_pump_freq = np.array(dataset['pump_freq'], dtype=float)
    all_pump_power = np.array(dataset['pump_power'], dtype=float)
    all_s21 = dataset['vna_s21']
    baseline_s21 = dataset['baseline_vna_s21']

    # calculate gain
    baseline_s21_dB = lin_to_dB(np.abs(baseline_s21))
    gain = np.array([lin_to_dB(np.abs(x)) - baseline_s21_dB for x in all_s21])

    if smooth:
        gain = smooth_2d_moving_average(gain, window_size=5, axis=1)

    # Mask data
    if lower_mask_bound is not None:
        gain[gain < lower_mask_bound] = np.nan
    if upper_mask_bound is not None:
        gain[gain > upper_mask_bound] = np.nan

    # Group rows by pump power (rounded to absorb float noise), each group sorted by pump freq
    powers = np.unique(np.round(all_pump_power, 6))
    if power_list is not None:
        powers = np.unique([powers[np.argmin(np.abs(powers - p))] for p in power_list])
    groups = []
    for p in powers:
        rows = np.where(np.isclose(all_pump_power, p, atol=1e-6))[0]
        groups.append(rows[np.argsort(all_pump_freq[rows])])
    n_pow = len(powers)

    # Shared color limits, based on the region up to xmax (if given) for the selected powers
    sel = np.concatenate(groups)
    x_mask = np.ones(gain.shape[1], dtype=bool) if xmax is None else (all_vna_freq[0] <= float(xmax) * 1e9)
    gain_trimmed = gain[sel][:, x_mask]
    if gain_trimmed.size == 0 or np.all(np.isnan(gain_trimmed)):
        zmin, zmax = -5, 20
    else:
        zmin, zmax = np.nanmin(gain_trimmed), np.nanmax(gain_trimmed)

    nrows, ncols = grid_shape(n_pow)

    # ---- Fig 1: one color plot per pump power
    fig1, axes1 = plt.subplots(nrows, ncols, squeeze=False, figsize=(5*ncols, 4*nrows), layout='constrained')
    used1 = []
    mesh = None
    for k, ax in enumerate(axes1.ravel()):
        if k >= n_pow:
            ax.remove()
            continue
        rows = groups[k]
        mesh = ax.pcolormesh(all_vna_freq[rows[0]]/1e9, all_pump_freq[rows], gain[rows], vmin=zmin, vmax=zmax)
        ax.set_xlabel("VNA Frequency (GHz)")
        ax.set_ylabel("Pump Frequency (GHz)")
        ax.set_title(f"$P_p$ = {powers[k]:g} dBm")
        if xmax is not None:
            ax.set_xlim(ax.get_xlim()[0], xmax)
        used1.append(ax)
    cbar = fig1.colorbar(mesh, ax=used1, label='Gain (dB)')
    cbar.mappable.set_clim(zmin, zmax)

    # ---- Fig 2: one slice plot per pump power
    fig2, axes2 = plt.subplots(nrows, ncols, squeeze=False, figsize=(5*ncols, 4*nrows), layout='constrained')
    for k, ax in enumerate(axes2.ravel()):
        if k >= n_pow:
            ax.remove()
            continue
        rows = groups[k]
        fp_here = all_pump_freq[rows]
        if slice_list is not None:
            idx_samples = closest_indices(fp_here, slice_list)
            n_draw = len(idx_samples)
        else:
            n_draw = min(num_slices, len(rows))
            idx_samples = get_sample_indices(len(rows), n_draw)

        colors = cm.magma(np.linspace(0.1, 0.92, max(n_draw, 1)))
        for i, n in enumerate(idx_samples):
            r = rows[n]
            clr = color_override if color_override is not None else colors[i]
            ax.plot(all_vna_freq[r]/1e9, gain[r], color=clr, label=f"$f_p$ = {all_pump_freq[r]:.4g} GHz", alpha=alpha)
        ax.grid(True)
        ax.set_xlabel("Frequency (GHz)")
        ax.set_ylabel("Gain (dB)")
        ax.set_title(f"$P_p$ = {powers[k]:g} dBm")
        ax.legend(fontsize=8)
        if xmax is not None:
            ax.set_xlim(ax.get_xlim()[0], xmax)

    # Save PNG if asked
    if savefile is not None:
        print(f"Saving fig 1 to: {savefile[0]}")
        fig1.savefig(savefile[0])
        print(f"Saving fig 2 to: {savefile[1]}")
        fig2.savefig(savefile[1])

    if show_fig:
        if rich_show:
            import graf.widgets as gw
            gw.rich_show()
        else:
            plt.show()
    else:
        return [fig1, fig2]


def rgb_color(string):
    try:
        r, g, b = map(float, string.split(','))
        if not all(0 <= val <= 1 for val in (r, g, b)):
            raise ValueError
        return (r, g, b)
    except ValueError:
        raise argparse.ArgumentTypeError('Color must be R,G,B with values from 0 to 1')


def main():
    parser = argparse.ArgumentParser(description="Plot a pump freq x pump power waterfall sweep.")
    parser.add_argument('data_file')
    parser.add_argument('-n', '--num-slices', help="Number of slices per pump power in Fig. 2", type=int, default=5)
    parser.add_argument('--slice-list', help="Override auto-slice with these pump frequencies, in GHz.", type=float, nargs="+")
    parser.add_argument('--power-list', help="Only show these pump powers, in dBm (nearest measured).", type=float, nargs="+")
    parser.add_argument('--lower-mask', help="Set lower level for trimming data.", type=float, default=None)
    parser.add_argument('--upper-mask', help="Set upper level for trimming data.", type=float, default=None)
    parser.add_argument('--alpha', help="Set transparency for the line plot data.", type=float, default=1)
    parser.add_argument('--color', help="Force one R,G,B (0-1) color for all slice lines.", type=rgb_color, default=None)
    parser.add_argument('--rich-show', help="Use rich-show.", action='store_true')
    parser.add_argument('--smooth', help="Apply smoothing.", action='store_true')
    parser.add_argument('--xmax', help="trim data to this X (GHz).", type=float)
    args = parser.parse_args()

    plot_double_waterfall(args.data_file, args.num_slices, args.lower_mask, args.upper_mask, args.alpha, args.color,
                          args.rich_show, args.smooth, args.xmax, args.slice_list, power_list=args.power_list)

if __name__ == "__main__":
    main()
