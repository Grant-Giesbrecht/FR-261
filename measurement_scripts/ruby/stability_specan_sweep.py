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
from stardust.tome import dict_to_tome
from stardust.units import lin_to_dB
import nebula
import pylogfile as plf
from colorama import Fore, Style
import argparse
import stardust.algorithm as sta
from plot_waterfall_pump_power import plot_power_waterfall
from graf import save_graf
from constellation.instrument_control.spectrum_analyzer.drivers.Keysight_N9030B_dvr import *

parser = argparse.ArgumentParser()
parser.add_argument("-n", "--nebula", help="Log data into nebula archive", action='store_true')
args = parser.parse_args()

def merge_lists(*arrays, decimals=9):
	"""
	Merge multiple 1D arrays (e.g. a coarse sweep + one or more fine-resolution
	regions) into a single sorted array with duplicate values removed.

	Parameters
	----------
	*arrays : array_like
		Any number of 1D arrays to merge.
	decimals : int, optional
		Rounding precision used to detect "duplicate" values, since
		floating-point values from different linspace calls that are
		conceptually equal (e.g. 5.0 from both arrays) may differ in the
		last bit. Default 9.

	Returns
	-------
	np.ndarray
		Sorted, de-duplicated union of all input arrays.
	"""
	combined = np.concatenate([np.asarray(a).ravel() for a in arrays])
	combined = np.sort(combined)

	# Round for duplicate detection but keep original (unrounded) values
	rounded = np.round(combined, decimals)
	_, unique_idx = np.unique(rounded, return_index=True)

	return combined[np.sort(unique_idx)]

if args.nebula:
	ARCHIVE = "arch_postdoc_2026"
	file_tags = ["Ruby", "waterfall", "measurement:sweep:pump-power:stability"]
	device_tags = nebula.input_tag(ARCHIVE)
	file_tags = file_tags + device_tags

########################################################################
# SWEEP CONFIGURATION

base_path = os.path.join("F:\\", "Data", "20261130_DualTWPA_No2")


sweep_configuration = {"pump_freq_GHz": 17,
				 "SpecAn_freq_start_end_GHz": [0.5, 20],
				 "SpecAn_ResBW_Hz": 3e6,
				 "device":  {"device_description":"V3R R0C10W4 Lk30 e9.6, and V3R R0C3W4 Lk30 e9.6",
							"chip_code":"xxx.xxx.xxx",
							"cryo_switch_position_code": -0},
				 "pump_power_list_dBm": merge_lists(sta.linstep(-24, -12, 1), sta.linstep(-17, -15, 0.02))}

# sweep_configuration = {"V_bias_V": 0.18,
#                  "pump_freq_GHz": 12.05,
#                  "VNA_freq_start_end_GHz": [0.5, 16],
#                  "VNA_power_dBm": -50,
#                  "VNA_num_points": 1601,
#                  "device": {"device_description":"v7,cos-15-18, Lk=100pH/sq, Standard package",
#                             "chip_code":"000.008.010",
#                             "cryo_switch_position_code": -4},
#                  "pump_power_list_dBm": sta.linstep(-24, -3, 1)}

# sweep_configuration = {"V_bias_V": 0.21,
#                  "pump_freq_list_GHz": np.linspace(12, 14, 5),
#                  "VNA_freq_start_end_GHz": [0.5, 16],
#                  "VNA_power_dBm": -50,
#                  "VNA_num_points": 1601,
#                  "device": {"device_description":"v7,cos-15-18, Lk=90pH/sq, Jordan's package",
#                             "chip_code":"Not-recorded",
#                             "cryo_switch_position_code": -2},
#                  "pump_power_dBm":-14}

########################################################################
# INITIALIZE INSTRUMENTS

tag = 's21'

tempctrl = CLakeshore370VISA(gpib_address = 13)
temp = tempctrl.getTemp(1) #Convert to K 
print("temp is {}".format(temp))

srs1 = CSRSSim928VISA(3, 1)
srs1.SetStat(0)

pump1 = CAgilentE8247CVISA(15) 
pump1.SetStat(0) 
pump1.SetFreq(sweep_configuration['pump_freq_GHz']*1e9)
pump1.SetPow(sweep_configuration['pump_power_list_dBm'][0])

switch = CSwitchControl(verbose = True, comm = "COM12")
time.sleep(2) #Wait for the switch to connect

switch.switch_control(sweep_configuration['device']['cryo_switch_position_code']) #Turn the switch to the line 

log = plf.LogPile()
specan = KeysightN9030B("GPIB0::20::INSTR", log)
specan.set_freq_start(sweep_configuration['SpecAn_freq_start_end_GHz'][0]*1e9)
specan.set_freq_end(sweep_configuration['SpecAn_freq_start_end_GHz'][1]*1e9)
specan.set_res_bandwidth(sweep_configuration['SpecAn_ResBW_Hz'])
specan.set_continuous_trigger(False)

########################################################################
# RUN SWEEP

temp_array = []
all_specan_psd = []
all_specan_freq = []
all_pump_powers = []
timestamps = []

for pump_power_ in sweep_configuration['pump_power_list_dBm']:

	# Return from normal
	pump1.SetStat(0)
	time.sleep(10e-3)

	# Configure pump and re-activate pump and bias
	pump1.SetPow(pump_power_)
	pump1.SetStat(1)
	print(f"Pump power = {pump_power_} dBm. Measuring point...")

	# Record Spec-An sweep
	specan.send_manual_trigger()
	time.sleep(0.1)
	# time.sleep(2)
	td = specan.get_trace_data(1)
	
	# Record temperature
	try:
		temp = tempctrl.getTemp(1) #Convert to K
		print('Temp is {} K'.format(temp))
	except Exception as e:
		print(f"{Fore.RED}ERROR: Failed to query temperature! {Style.RESET_ALL}({e}))")
		print(f"Trying again....")
		time.sleep(2)
		try:
			temp = tempctrl.getTemp(1) #Convert to K 
			print('Temp is {} K'.format(temp))
		except Exception as e:
			print(f"{Fore.RED}ERROR: Failed to query temperature again! {Style.RESET_ALL}({e}))")
			print("Skipping temperature point")
			temp = None

	# Append data
	temp_array.append(temp)
	all_specan_psd.append(td['y'])
	all_specan_freq.append(td['x'])
	all_pump_powers.append(pump_power_)
	timestamps.append(str(datetime.datetime.now()))

pump1.SetStat(0)

########################################################################
# SAVE DATA

today_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
filename_base = f'stability_meas_SpecAn_{today_str}_{tag}'

np.savez(os.path.join(base_path, 'data', f"{filename_base}.npz"), 
	all_data = {'specan_freq': all_specan_freq,
				'all_specan_psd': all_specan_psd,
				'pump_power': all_pump_powers,
				'temp': temp_array,
				"device_info": sweep_configuration['device']}, 
	experimental_config = sweep_configuration)

output_packet = {"all_data":{'specan_freq': all_specan_freq, 'specan_psd': all_specan_psd, 'temp': temp_array, 'timestamps':timestamps, 'pump_power':all_pump_powers}, 
	"experimental_config": sweep_configuration}

data_filename=os.path.join(base_path, 'data', f"{filename_base}.HDF5")
dict_to_tome(output_packet, data_filename)
print(f"Saved data to {data_filename}")

try:
	figs = plot_power_waterfall(data_filename, 6, smooth=True, savefiles=[os.path.join(base_path, 'data', f"{filename_base}_color.png"), os.path.join(base_path, 'data', f"{filename_base}_slices.png")], show_fig=False)
	fig1=figs[0]
	fig2=figs[1]
except Exception as e:
	print(f"Failed to generate plots. ({e})")

if args.nebula:
	try:
		with nebula.session(ARCHIVE, artifact_tags=file_tags, reuse=True) as sess:
			
			with sess.artifact(f"{filename_base}.HDF5") as artif:
				dict_to_tome(output_packet,  artif )
			
			try:
				with sess.artifact(f'{filename_base}_imgplot.GrAF') as artif:
					save_graf(fig1, artif, conditions={"sweep_configuration":sweep_configuration} )
				with sess.artifact(f'{filename_base}_sliceplot.GrAF') as artif:
					save_graf(fig2, artif, conditions={"sweep_configuration":sweep_configuration} )
			except:
				print(f"Failed to save figures to nebula archive.")
	except Exception as e:
		print(f"Failed to save to archive. ({e})")

switch.switch_control(-0)
srs1.SetStat(0)
pump1.SetStat(0)


plt.show()

