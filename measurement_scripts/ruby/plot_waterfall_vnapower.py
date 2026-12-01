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
import stardust.algorithm as sta
import nebula
import pylogfile as plf
import copy
from scipy.ndimage import uniform_filter1d
import argparse
from graf.base import sample_colormap
import graf.widgets as gw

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

def get_sample_indices(length, N):
    """
    Return N unique, sorted indices into range(length),
    always including 0 and length-1, spaced as evenly as possible.
    """
    if N <= 1:
        return [0] if N == 1 else []
    if N >= length:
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

# def plot_vnapower_waterfall(filename:str, num_slices:int=5, lower_mask_bound:float=None, upper_mask_bound:float=None, alpha:float=1, smooth:bool=False, slice_list:list=None):
#     data_packet = tome_to_dict(filename)
#     dataset = data_packet['all_data']
# 
#     # Unpack dataset
#     all_vna_freq = np.array(dataset['vna_freq'])
#     all_vna_power = dataset['vna_power']
#     all_s21 = dataset['vna_s21']
#     baseline_s21 = dataset['baseline_vna_s21']
# 
#     # calculate gain
#     gain = copy.deepcopy(all_s21)
#     baseline_s21_dB = lin_to_dB(np.abs(baseline_s21))
#     gain = np.array([lin_to_dB(np.abs(x))-baseline_s21_dB for x in all_s21])
# 
#     if smooth:
#         gain = smooth_2d_moving_average(gain, window_size=5, axis=1)
#         # gain = pd.Series(gain).rolling(window=5, center=True).mean()
# 
#     # Mask data
#     if lower_mask_bound is not None:
#         mask = (gain < lower_mask_bound)
#         gain[mask] = np.nan
#     if upper_mask_bound is not None:
#         mask = (gain > upper_mask_bound)
#         gain[mask] = np.nan
#     
#     plt.figure(1)
#     mesh = plt.pcolormesh(all_vna_freq/1e9, all_vna_power, gain)
#     plt.xlabel("VNA Frequency (GHz)")
#     plt.ylabel("VNA Power (dBm)")
#     plt.colorbar(mesh, label='Gain (dB)')
# 
#     fig2 = plt.figure(2)
#     gs2 = fig2.add_gridspec(1, 1)
#     ax2a = fig2.add_subplot(gs2[0, 0])
# 
#     idx_samples = get_sample_indices(len(all_vna_freq), num_slices)
#     if slice_list is not None:
#             # print(f"{all_pump_power}, {slice_list}")
#             idx_samples = sta.closest_indices(np.array(all_vna_power), slice_list)
# 
#     # Compute slices
#     cmap = sample_colormap(cmap_name='magma', N=num_slices, trim_in=(1,1))
#     for idx, n in enumerate(idx_samples):
#         fp = all_vna_power[n]
#         ax2a.plot(all_vna_freq[n]/1e9, gain[n], color=cmap[idx], label=f"$P_p$ = {fp} dBm", alpha=alpha)
#     ax2a.grid(True)
#     ax2a.set_xlabel("Frequency (GHz)")
#     ax2a.set_ylabel("Gain (dB)")
#     ax2a.legend()
#     plt.show()

def plot_vnapower_waterfall(filename:str, num_slices:int=5, lower_mask_bound:float=None, upper_mask_bound:float=None, alpha:float=1, smooth:bool=False, slice_list:list=None):
    data_packet = tome_to_dict(filename)
    dataset = data_packet['all_data']

    # Unpack dataset
    all_vna_freq = np.array(dataset['vna_freq'])
    all_vna_power = dataset['vna_power']
    all_s21 = dataset['vna_s21']
    baseline_s21 = dataset['baseline_vna_s21']
    
    # print(all_vna_freq)
    # print(all_vna_power)
    # print(all_s21)
    # print(baseline_s21)
    
    # calculate gain
    gain = copy.deepcopy(all_s21)
    baseline_s21_dB = lin_to_dB(np.abs(baseline_s21))
    gain = np.array([lin_to_dB(np.abs(x))-baseline_s21_dB for x in all_s21])

    if smooth:
        gain = smooth_2d_moving_average(gain, window_size=5, axis=1)

    # Mask data
    if lower_mask_bound is not None:
        mask = (gain < lower_mask_bound)
        gain[mask] = np.nan
    if upper_mask_bound is not None:
        mask = (gain > upper_mask_bound)
        gain[mask] = np.nan
    
    plt.figure(1)
    mesh = plt.pcolormesh(all_vna_freq/1e9, all_vna_power, gain)
    plt.xlabel("VNA Frequency (GHz)")
    plt.ylabel("VNA Power (dBm)")
    plt.colorbar(mesh, label='Gain (dB)')

    fig2 = plt.figure(2)
    gs2 = fig2.add_gridspec(1, 1)
    ax2a = fig2.add_subplot(gs2[0, 0])

    # Determine frequency axis length and frequency vector
    # Handles both 1D and 2D shapes for all_vna_freq
    freq_axis = all_vna_freq[0] if all_vna_freq.ndim == 2 else all_vna_freq
    num_freq_points = len(freq_axis)

    # Calculate index positions for vertical slices
    if slice_list is not None:
        # Convert user-provided slice frequencies to closest indices
        idx_samples = sta.closest_indices(freq_axis, np.array(slice_list))
    else:
        # Sample across the frequency axis length
        idx_samples = get_sample_indices(num_freq_points, num_slices)

    # Compute vertical slices along the frequency axis
    cmap = sample_colormap(cmap_name='magma', N=len(idx_samples), trim_in=(1,1))
    for idx, n in enumerate(idx_samples):
        # Extract frequency value for the legend label
        freq_val = freq_axis[n] / 1e9  # converted to GHz
        
        # Extract column slice (gain vs power at constant frequency)
        gain_slice = gain[:, n] if gain.ndim == 2 else gain[n]
        
        ax2a.plot(all_vna_power, gain_slice, color=cmap[idx], label=f"$f$ = {freq_val:.3f} GHz", alpha=alpha, linestyle=':', marker='o')

    ax2a.grid(True)
    ax2a.set_xlabel("VNA Power (dBm)")
    ax2a.set_ylabel("Gain (dB)")
    ax2a.legend()
    # plt.show()
    gw.rich_show()


def main():

    # Put arg parser here if you want args
    parser = argparse.ArgumentParser()
    parser.add_argument('data_file')
    parser.add_argument('-n', '--num-slices', help="Set number of slices to draw in Fig. 2", type=int, default=5)
    parser.add_argument('--slice-list', help="Override auto-slice with this list, specified in GHz.", type=float, nargs="+")
    parser.add_argument('--lower-mask', help="Set lower level for trimming data.", type=float, default=None)
    parser.add_argument('--upper-mask', help="Set upper level for trimming data.", type=float, default=None)
    parser.add_argument('--alpha', help="Set transparency for the line plot data.", type=float, default=1)
    parser.add_argument('--smooth', help="Apply smoothing.", action='store_true')
    args = parser.parse_args()

    if args.slice_list is not None:
        slice_list_ = np.array(args.slice_list)*1e9
    else:
        slice_list_ = None
        
    plot_vnapower_waterfall(args.data_file, args.num_slices, args.lower_mask, args.upper_mask, args.alpha, args.smooth, slice_list_)

if __name__ == "__main__":
    main()