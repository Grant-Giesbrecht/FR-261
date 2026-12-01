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
import stardust.algorithm as sta
import nebula
import pylogfile as plf
from colorama import Fore, Style
import argparse
from graf import save_graf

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

from plot_waterfall_pump_freq import plot_freq_waterfall

parser = argparse.ArgumentParser()
parser.add_argument("-n", "--nebula", help="Log data into nebula archive", action='store_true')
args = parser.parse_args()

if args.nebula:
    ARCHIVE = "arch_postdoc_2026"
    file_tags = ["Ruby", "waterfall", "measurement:sweep:pump-freq"]
    device_tags = nebula.input_tag(ARCHIVE)
    file_tags = file_tags + device_tags
    

########################################################################
# SWEEP CONFIGURATION

base_path = os.path.join("F:\\", "Data", "20261130_DualTWPA_No2")

sweep_configuration = {"V_bias_V": 0.48,
                 "pump_freq_list_GHz": merge_lists(sta.linstep(16, 20, 0.1), sta.linstep(17.59, 17.65, 0.01), sta.linstep(17.19, 17.25, 0.01)),
                 "VNA_freq_start_end_GHz": [0.5, 20],
                 "VNA_power_dBm": -50,
                 "VNA_num_points": 1601,
				 "device":  {"device_description":"V3R R0C10W4 Lk30 e9.6, and V3R R0C3W4 Lk30 e9.6",
							"chip_code":"xxx.xxx.xxx",
							"cryo_switch_position_code": -0},
                 "pump_power_dBm":-16}

# sweep_configuration = {"V_bias_V": 0.42,
#                  "pump_freq_list_GHz": merge_lists(sta.linstep(16, 20, 0.1), sta.linstep(17.3, 17.5, 0.02), ),
#                  "VNA_freq_start_end_GHz": [0.5, 20],
#                  "VNA_power_dBm": -50,
#                  "VNA_num_points": 1601,
# 				 "device":  {"device_description":"V3R R0C10W4 Lk30 e9.6, and V3R R0C3W4 Lk30 e9.6",
# 							"chip_code":"xxx.xxx.xxx",
# 							"cryo_switch_position_code": -0},
#                  "pump_power_dBm":-17}

# sweep_configuration = {"V_bias_V": 0.50,
#                  "pump_freq_list_GHz": merge_lists(sta.linstep(16, 20, 0.1), sta.linstep(17.5, 17.7, 0.02)),#, sta.linstep(16.1, 16.5, 0.02)),
#                  "VNA_freq_start_end_GHz": [0.5, 20],
#                  "VNA_power_dBm": -50,
#                  "VNA_num_points": 1601,
# 				 "device":  {"device_description":"V3R R0C10W4 Lk30 e9.6",
# 							"chip_code":"000.010.004",
# 							"cryo_switch_position_code": -0},
#                  "pump_power_dBm":-20}

# sweep_configuration = {"V_bias_V": 0.5,
#                  "pump_freq_list_GHz": sta.linstep(11.9, 13.5, 0.05),
#                  "VNA_freq_start_end_GHz": [0.5, 20],
#                  "VNA_power_dBm": -50,
#                  "VNA_num_points": 1601,
#                  "device": {"device_description":"v6, 21-5-21, Lk35, R4C4W8",
#                             "chip_code":"004.004.008",
#                             "cryo_switch_position_code": -3},
#                  "pump_power_dBm":6}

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
srs1.SetBias(sweep_configuration['V_bias_V'])

vna = CAgilent8722ESVISA(gpib_address = 19, timeout_s=10)

pump1 = CAgilentE8247CVISA(15) 
pump1.SetStat(0) 
pump1.SetPow(sweep_configuration['pump_power_dBm'])


switch = CSwitchControl(verbose = True, comm = "COM12")
time.sleep(2) #Wait for the switch to connect

switch.switch_control(sweep_configuration['device']['cryo_switch_position_code']) #Turn the switch to the line 

########################################################################
# RUN SWEEP

temp_array = []
all_s21 = []
all_vna_freq = []
all_pump_freq = []
timestamps = []

baseline_f, baseline_s21 = vna.survey(sweep_configuration["VNA_freq_start_end_GHz"][0]*1e9, sweep_configuration["VNA_freq_start_end_GHz"][1]*1e9, None, sweep_configuration["VNA_power_dBm"], num_points=sweep_configuration['VNA_num_points'])

for pump_freq_ in sweep_configuration['pump_freq_list_GHz']:

    # Return from normal
    pump1.SetStat(0)
    srs1.SetStat(0)
    time.sleep(10e-3)

    # Configure pump and re-activate pump and bias
    pump1.SetFreq(pump_freq_*1e9)
    pump1.SetStat(1)
    srs1.SetStat(1)
    print(f"Pump Frequeny = {pump_freq_} GHz. Measuring point...")

    # Record VNA Sweep
    f, ref_s21 = vna.survey(sweep_configuration["VNA_freq_start_end_GHz"][0]*1e9, sweep_configuration["VNA_freq_start_end_GHz"][1]*1e9, None, sweep_configuration["VNA_power_dBm"], num_points=sweep_configuration['VNA_num_points'])

    time.sleep(0.1)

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
    all_s21.append(ref_s21)
    all_vna_freq.append(f)
    all_pump_freq.append(pump_freq_)
    timestamps.append(str(datetime.datetime.now()))

########################################################################
# SAVE DATA

today_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
np.savez(os.path.join(base_path, 'data', f'pump_freq_waterfall_{today_str}_{tag}.npz'), 
    all_data = {'vna_freq': all_vna_freq,
                'vna_s21': all_s21,
                'pump_freq': all_pump_freq,
                'temp': temp_array,
                'baseline_vna_freq': baseline_f,
                'baseline_vna_s21': baseline_s21,
                "device_info": sweep_configuration['device']}, 
    experimental_config = sweep_configuration)

output_packet = {"all_data":{'vna_freq': all_vna_freq, 'vna_s21': all_s21, 'temp': temp_array, 'timestamps':timestamps, 'pump_freq':all_pump_freq, 'baseline_vna_freq':baseline_f, 'baseline_vna_s21':baseline_s21}, 
    "experimental_config": sweep_configuration}

dict_to_tome(output_packet, os.path.join(base_path, 'data', f'pump_freq_waterfall_{today_str}_{tag}.HDF5'))

try:
   figs=plot_freq_waterfall(os.path.join(base_path, 'data', f'pump_freq_waterfall_{today_str}_{tag}.HDF5'), 6, smooth=True, savefile=[os.path.join(base_path, 'data', f'pump_freq_waterfall_{today_str}_{tag}_color.png'), os.path.join(base_path, 'data', f'pump_freq_waterfall_{today_str}_{tag}_slices.png')], show_fig=False) 
   
   fig1 = figs[0]
   fig2 = figs[1]
except Exception as e:
    print(f"Failed to plot data: ({e})")
    
if args.nebula:
    try:
        with nebula.session(ARCHIVE, artifact_tags=file_tags, reuse=True) as sess:
            
            with sess.artifact(f'pump_freq_waterfall_{today_str}_{tag}.HDF5') as artif:
                dict_to_tome(output_packet,  artif )
            
            try:
                with sess.artifact(f'pump_freq_waterfall_{today_str}_{tag}_imgplot.GrAF') as artif:
                    save_graf(fig1, artif, conditions={"sweep_configuration":sweep_configuration} )
                with sess.artifact(f'pump_freq_waterfall_{today_str}_{tag}_sliceplot.GrAF') as artif:
                    save_graf(fig2, artif, conditions={"sweep_configuration":sweep_configuration} )
            except:
                print(f"Failed to save figures to nebula archive.")
            
    except Exception as e:
        print(f"Failed to save to archive; using backup save method. ({e})")

switch.switch_control(-0)
srs1.SetStat(0)
pump1.SetStat(0)

plt.show()



