import sys, os 
sys.path.append('C:\\Users\\mkid\\Documents\\GitHub\\python_to_machines\\')
import numpy as np
import matplotlib.pyplot as plt
from scipy import constants as _con
import time
from python_to_machines_installable.CAgilent8722ESVISA import * #The pumps for the TWPA
from python_to_machines_installable.CSwitchControl import *
from python_to_machines_installable.CLakeshore370VISA import *
from python_to_machines_installable.CSRSSim928VISA import *
from python_to_machines_installable.CAgilentE8247CVISA import *
import datetime
from stardust.tome import tome_to_dict
from stardust.units import lin_to_dB
import nebula
import pylogfile as plf
import copy
import argparse
from graf.base import sample_colormap
import graf.widgets as gw
from scipy.ndimage import uniform_filter1d

def closest_indices(freq, target):
    freq = np.asarray(freq)
    target = np.asarray(target)

    # positions where each target value would be inserted to keep freq sorted
    idx = np.searchsorted(freq, target)

    # clip so we can safely look at idx-1 and idx
    idx = np.clip(idx, 1, len(freq) - 1)

    left = freq[idx - 1]
    right = freq[idx]

    # choose whichever neighbor is actually closer
    closer_left = np.abs(target - left) <= np.abs(target - right)
    result = np.where(closer_left, idx - 1, idx)

    return result.tolist()

def get_sample_indices(length, N):
    """
    Return N unique, sorted indices into range(length),
    always including 0 and length-1, spaced as evenly as possible.
    """
    if N <= 1:
        return [0] if N == 1 else []
    if N > length:
        raise ValueError(f"N={N} must be less than length={length} to guarantee uniqueness")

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
    """
    Applies a moving average filter along a specified axis of a 2D numpy array.
    
    Parameters:
        data (np.ndarray): 2D input array.
        window_size (int): Moving average window size.
        axis (int): Axis along which to smooth (default -1, i.e., along columns/time).
        
    Returns:
        np.ndarray: Smoothed 2D array of the same shape.
    """
    return uniform_filter1d(data, size=window_size, axis=axis, mode='nearest')

def plot_double_waterfall(filename:str, num_slices:int=5, lower_mask_bound:float=None, upper_mask_bound:float=None, alpha:float=1, color_override:tuple=None, rich_show:bool=False, smooth:bool=False, xmax:float=None, slice_list:list=None, savefile:str=None, show_fig:bool=True):
    data_packet = tome_to_dict(filename)
    dataset = data_packet['all_data']

    # Unpack dataset
    all_vna_freq = np.array(dataset['vna_freq'])
    all_pump_freq = dataset['pump_freq']
    all_s21 = dataset['vna_s21']
    baseline_s21 = dataset['baseline_vna_s21']

    # calculate gain
    gain = copy.deepcopy(all_s21)
    baseline_s21_dB = lin_to_dB(np.abs(baseline_s21))
    gain = np.array([lin_to_dB(np.abs(x))-baseline_s21_dB for x in all_s21])

    if smooth:
        gain = smooth_2d_moving_average(gain, window_size=5, axis=1)
        # gain = pd.Series(gain).rolling(window=5, center=True).mean()

    # Mask data
    if lower_mask_bound is not None:
        mask = (gain < lower_mask_bound)
        gain[mask] = np.nan
    if upper_mask_bound is not None:
        mask = (gain > upper_mask_bound)
        gain[mask] = np.nan

    # Determine dynamic color limits based on the xmax region
    if xmax is not None:
        # Convert xmax (GHz) to Hz to match all_vna_freq
        xmax_hz = float(xmax) * 1e9  
        
        # Handle 1D vs 2D shapes for all_vna_freq
        if all_vna_freq.ndim == 1:
            x_mask = all_vna_freq <= xmax_hz
            gain_trimmed = gain[:, x_mask]
        else:
            x_mask = all_vna_freq[0] <= xmax_hz
            gain_trimmed = gain[:, x_mask]
            
        # Calculate min/max ignoring NaNs (from your lower/upper masks)
        zmin = np.nanmin(gain_trimmed)
        zmax = np.nanmax(gain_trimmed)
    else:
        # Fallback to defaults or full matrix bounds if xmax is None
        zmin = np.nanmin(gain)
        zmax = np.nanmax(gain)

    # Add a small fallback check in case all values are NaN
    if np.isnan(zmin) or np.isnan(zmax):
        zmin, zmax = -5, 20


    fig1 = plt.figure(1)
    mesh = plt.pcolormesh(all_vna_freq/1e9, all_pump_freq, gain, vmin = zmin, vmax = zmax)
    plt.xlabel("VNA Frequency (GHz)")
    plt.ylabel("Pump Frequency (GHz)")
    cbar = plt.colorbar(mesh, label='Gain (dB)')
    cbar.mappable.set_clim(zmin, zmax)
    if xmax is not None:
        ax = plt.gca()
        lim = ax.get_xlim()
        ax.set_xlim([lim[0], xmax])

    fig2 = plt.figure(2)
    gs2 = fig2.add_gridspec(1, 1)
    ax2a = fig2.add_subplot(gs2[0, 0])

    idx_samples = get_sample_indices(len(all_vna_freq), num_slices)
    if slice_list is not None:
        print()
        idx_samples = closest_indices(np.array(all_pump_freq), slice_list)


    # Compute slices
    cmap = sample_colormap(cmap_name='magma', N=num_slices, trim_in=(1,1))
    for idx, n in enumerate(idx_samples):
        fp = all_pump_freq[n]
        clr = cmap[idx]
        if color_override is not None:
            clr = color_override
        ax2a.plot(all_vna_freq[n]/1e9, gain[n], color=clr, label=f"$f_p$ = {fp} GHz", alpha=alpha)
    ax2a.grid(True)
    ax2a.set_xlabel("Frequency (GHz)")
    ax2a.set_ylabel("Gain (dB)")
    ax2a.legend()
    if xmax is not None:
            ax = plt.gca()
            lim = ax.get_xlim()
            ax.set_xlim([lim[0], xmax])
    
    # Save PNG if asked
    if savefile is not None:
        f0 = savefile[0]
        f1 = savefile[1]
        print(f"Saving fig 1 to: {f0}")
        fig1.savefig(savefile[0])
        print(f"Saving fig 2 to: {f1}")
        fig2.savefig(savefile[1])
    
    if show_fig:
        if rich_show:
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
    raise argparse.ArgumentTypeError(
        'Color must be R,G,B with values from 0 to 255'
    )

def main():

    # Put arg parser here if you want args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_file')
    parser.add_argument('-n', '--num-slices', help="Set number of slices to draw in Fig. 2", type=int, default=5)
    parser.add_argument('--slice-list', help="Override auto-slice with this list, specified in GHz.", type=float, nargs="+")
    parser.add_argument('--lower-mask', help="Set lower level for trimming data.", type=float, default=None)
    parser.add_argument('--upper-mask', help="Set upper level for trimming data.", type=float, default=None)
    parser.add_argument('--alpha', help="Set transparency for the line plot data.", type=float, default=1)
    parser.add_argument('--color', help="Set transparency for the line plot data.", type=rgb_color, default=None)
    parser.add_argument('--rich-show', help="Use rich-show.", action='store_true')
    parser.add_argument('--smooth', help="Apply smoothing.", action='store_true')
    parser.add_argument('--xmax', help="trim data to this X.", type=float)
    parser.add_argument('--save', help="Save to nebula archive.", action='store_true')
    args = parser.parse_args()

    plot_freq_waterfall(args.data_file, args.num_slices, args.lower_mask, args.upper_mask, args.alpha, args.color, args.rich_show, args.smooth, args.xmax, args.slice_list)

if __name__ == "__main__":
    main()