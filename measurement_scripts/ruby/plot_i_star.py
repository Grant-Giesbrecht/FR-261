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
from stardust.io import dict_summary
from stardust.units import lin_to_dB
import nebula
import pylogfile as plf
import copy
import argparse
from graf.base import sample_colormap
import graf.widgets as gw
from scipy.ndimage import uniform_filter1d
from colorama import Fore, Style

def nanlen(x):
	
	return np.count_nonzero(~np.isnan(x))

def plot_i_star(filename:str, device_params:dict, max_bias:float=None, max_freq:float=None, y_max:float=1):

	data_packet = tome_to_dict(filename)
	dataset = data_packet['all_data']
	bias_V = np.array(dataset['bias_V'])
	all_s21 = np.array(dataset['vna_s21'])
	all_freq = np.array(dataset['vna_freq'])
	
	fig1 = plt.figure(1)
	gs1 = fig1.add_gridspec(3, 2)
	ax1e = fig1.add_subplot(gs1[0, 0])
	ax1a = fig1.add_subplot(gs1[0, 1])
	ax1b = fig1.add_subplot(gs1[1, 0])
	ax1c = fig1.add_subplot(gs1[1, 1])
	ax1d = fig1.add_subplot(gs1[2, 0])
	ax1f = fig1.add_subplot(gs1[2, 1])
	
	phase_deltas = []
	biases = []
	means = []
	sterrors = []
	
	zero_bias_phase = None
	
	if max_bias is None:
		max_bias = np.max(bias_V)+100 # add number to compensate for any flaoting point errors
	
	for idx, bv in enumerate(bias_V):
		
		# Calculate parameters
		phase_wraped = np.angle(all_s21[idx])
		phase = np.unwrap(phase_wraped)
		s21 = lin_to_dB(np.abs(all_s21[idx]))
		
		# Save phase of zedro bias point
		if idx == 0:
			zero_bias_phase = phase
		
		# Plot data
		f_ = all_freq[idx]
		if (bv <= max_bias):
			ax1e.plot(np.array(f_)/1e6, phase_wraped, linestyle=':', marker='.', label=f"Bias = {bv} V")
			ax1a.plot(np.array(f_)/1e6, phase, linestyle=':', marker='.', label=f"Bias = {bv} V")
			ax1b.plot(np.array(f_)/1e6, s21, linestyle=':', marker='.', label=f"Bias = {bv} V")
		else:
			ax1b.plot(np.array(f_)/1e6, s21, linestyle='--', marker='x', label=f"Bias = {bv} V (Norm.)")
		
		if bv <= max_bias and bv != 0:
			
			phase_delta = zero_bias_phase-phase
			# llc_0 = 34e-3*np.sqrt(120e-12*1e-9)
			llc_0 = device_params['phy_len_m']*np.sqrt(device_params['L_per_m']*device_params['C_per_m'])
			mask = phase_delta <= 0
			phase_delta[mask] = np.nan
			i_star = np.abs(bv)/device_params['bias_resistance'] * np.sqrt(np.pi*f_*llc_0/phase_delta)
			
			ax1c.plot(np.array(f_)/1e6, phase_delta, linestyle=':', marker='.', label=f"Bias = {bv} V")
			print(i_star)
			if max_freq is not None:
				freq_mask = np.array(f_) <=max_freq
				means.append(np.nanmean(i_star[freq_mask]*1e3))
				ax1d.plot(np.array(f_[freq_mask])/1e6, i_star[freq_mask]*1e3, linestyle=':', marker='.', label=f"Bias = {bv} V")
				sterrors.append(np.nanstd(i_star[freq_mask]*1e3) / np.sqrt(nanlen(i_star[freq_mask])))
				
			else:
				ax1d.plot(np.array(f_)/1e6, i_star*1e3, linestyle=':', marker='.', label=f"Bias = {bv} V")
				means.append(np.nanmean(i_star*1e3))
				sterrors.append(np.nanstd(i_star*1e3) / np.sqrt(nanlen(i_star)))
			
			phase_deltas.append(phase_delta)
			biases.append(bv)
	
	print("\nResult Summary:")
	for bs, ms in zip(biases, means):
		print(f"    V={bs} -> I*={ms} mA")
	print(f"Overall mean I*: {np.mean(means)} mA")
	
	ax1f.errorbar(biases, means, yerr=sterrors, linestyle=':', marker='o', capsize=5)
	ax1f.grid()
	ax1f.set_xlabel("Bias voltage (V)")
	ax1f.set_ylabel("$I^*$ Estimate (mA)")
	ax1f.set_ylim([0, y_max])
	
	ax1a.grid()
	ax1a.set_xlabel('Frequency (MHz)')
	ax1a.set_ylabel("Phase (rad)")
	ax1a.legend()
	
	ax1e.grid()
	ax1e.set_xlabel('Frequency (MHz)')
	ax1e.set_ylabel("Phase (rad)")
	ax1e.legend()

	ax1b.grid()
	ax1b.set_xlabel('Frequency (MHz)')
	ax1b.set_ylabel("S21 (dB)")
	ax1b.legend()
	
	ax1c.grid()
	ax1c.set_xlabel('Frequency (MHz)')
	ax1c.set_ylabel("Change in phase (rad)")
	ax1c.legend()
	
	ax1d.grid()
	ax1d.set_xlabel('Frequency (MHz)')
	ax1d.set_ylabel("Istar estimate (mA)")
	ax1d.legend()
	
	return (data_packet, dataset, bias_V, all_s21, all_freq, phase_deltas, biases, means, sterrors, zero_bias_phase)
	
# 	fig2 = plt.figure(2)
# 	gs2 = fig2.add_gridspec(1, 1)
# 	ax2a = fig2.add_subplot(gs2[0, 0])
# 	
# 	ax2a.
# 
# 	llc_0 = 34e-3*np.sqrt(120e-12*1e-9)
# 	llc = np.linspace(0.1, 2, 22)*llc_0
# 	print(f"{Fore.RED}Warning: Using wrong value maybe for phase velocity")
# 
# 	# TODO: Calculate phase relative to zero bias instead of jusst unwrapped phase
# 	# TODO: Plug into formula and sweep LLC until freqs agree
# 
# 	i_star = np.abs(bv) * np.sqrt(np.PI*all_freq*llc_0/phase)



def main():

	# Put arg parser here if you want args
	parser = argparse.ArgumentParser()
	parser.add_argument('data_file')
	parser.add_argument('--max-bias', help="Max bias value to include in the estimate", type=float, default=None)
	parser.add_argument('--max-freq', help="Max freq value to include in the estimate", type=float, default=None)
	parser.add_argument('--y-max', help="Y limit max", type=float, default=1)
	args = parser.parse_args()

	print(f"{Fore.RED}Using fixed device params - please verify they are correct!{Style.RESET_ALL}")
	
	
	# device_params = {'L_per_m':80e-6, "C_per_m":35e-9, "phy_len_m":33.6e-3}
	
	
	device_params = {'L_per_cell':160e-12, "C_per_cell":70e-15, "phy_len_m":33.6e-3, "cell_size_m":2e-6, 'bias_resistance':2240} 
	device_params['L_per_m'] = device_params['L_per_cell']/device_params['cell_size_m']
	device_params['C_per_m'] = device_params['C_per_cell']/device_params['cell_size_m']
	dict_summary(device_params, 2)
	
	vp = 1/np.sqrt(device_params['L_per_m']*device_params['C_per_m'])
	print(f"Vp = {vp/3e8*100} % of speed of light")
	
	(data_packet, dataset, bias_V, all_s21, all_freq, phase_deltas, biases, means, sterrors, zero_bias_phase) = plot_i_star(args.data_file, device_params, args.max_bias, args.max_freq, args.y_max)
	plt.show()

if __name__ == "__main__":
	main()