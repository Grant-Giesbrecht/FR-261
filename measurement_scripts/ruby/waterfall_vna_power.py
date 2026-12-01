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

parser = argparse.ArgumentParser()
parser.add_argument("-n", "--nebula", help="Log data into nebula archive", action='store_true')
args = parser.parse_args()

if args.nebula:
    ARCHIVE = "arch_postdoc_2026"
    file_tags = ["Ruby", "waterfall", "measurement:sweep:vna-power", "measurement:compression"]
    device_tags = nebula.input_tag(ARCHIVE)
    file_tags = file_tags + device_tags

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

########################################################################
# SWEEP CONFIGURATION

base_path = os.path.join("F:\\", "Data", "20261002_V6CosLk30_s11test")

# -60 dBm is approx the minimum usable VNA power

sweep_configuration = {"V_bias_V": 0.48,
                 "pump_freq_GHz": 27.8,
                 "VNA_freq_start_end_GHz": [0.5, 20],
                 "pump_power_dBm": -10,
                 "VNA_num_points": 1601,
                 "device":  {"device_description":"v6 cos, Lk30, high-freq",
                            "chip_code":"003.007.008",
                            "cryo_switch_position_code": 0},
                 "vna_power_list_dBm": merge_lists(sta.linstep(-70, -30, 2.5), sta.linstep(-60, -40, 1)),
                 "VNA_power_dBm_baseline":-50}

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

tag = 'compression_point'

tempctrl = CLakeshore370VISA(gpib_address = 13)
temp = tempctrl.getTemp(1) #Convert to K 
print("temp is {}".format(temp))

srs1 = CSRSSim928VISA(3, 1)
srs1.SetStat(0)
srs1.SetBias(sweep_configuration['V_bias_V'])

vna = CAgilent8722ESVISA(gpib_address = 19, timeout_s=10)

pump1 = CAgilentE8247CVISA(15) 
pump1.SetStat(0) 
pump1.SetFreq(sweep_configuration['pump_freq_GHz']*1e9)
pump1.SetPow(sweep_configuration["pump_power_dBm"])


switch = CSwitchControl(verbose = True, comm = "COM12")
time.sleep(2) #Wait for the switch to connect

switch.switch_control(sweep_configuration['device']['cryo_switch_position_code']) #Turn the switch to the line 

########################################################################
# RUN SWEEP

temp_array = []
all_s21 = []
all_vna_freq = []
all_VNA_powers = []
timestamps = []

baseline_f, baseline_s21 = vna.survey(sweep_configuration["VNA_freq_start_end_GHz"][0]*1e9, sweep_configuration["VNA_freq_start_end_GHz"][1]*1e9, None, sweep_configuration["VNA_power_dBm_baseline"], num_points=sweep_configuration['VNA_num_points'])

for vna_power_ in sweep_configuration['vna_power_list_dBm']:

    # Return from normal
    pump1.SetStat(0)
    srs1.SetStat(0)
    time.sleep(10e-3)

    # Configure pump and re-activate pump and bias
    
    pump1.SetStat(1)
    srs1.SetStat(1)
    print(f"VNA power = {vna_power_} dBm. Measuring point...")

    # Record VNA Sweep
    f, ref_s21 = vna.survey(sweep_configuration["VNA_freq_start_end_GHz"][0]*1e9, sweep_configuration["VNA_freq_start_end_GHz"][1]*1e9, None, vna_power_, num_points=sweep_configuration['VNA_num_points'])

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
    all_VNA_powers.append(vna_power_)
    timestamps.append(str(datetime.datetime.now()))

########################################################################
# SAVE DATA

today_str = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
np.savez(os.path.join(base_path, 'data', f'pump_power_waterfall_{today_str}_{tag}.npz'), 
    all_data = {'vna_freq': all_vna_freq,
                'vna_s21': all_s21,
                'vna_power': all_VNA_powers,
                'temp': temp_array,
                'baseline_vna_freq': baseline_f,
                'baseline_vna_s21': baseline_s21,
                "device_info": sweep_configuration['device']}, 
    experimental_config = sweep_configuration)

output_packet = {"all_data":{'vna_freq': all_vna_freq, 'vna_s21': all_s21, 'temp': temp_array, 'timestamps':timestamps, 'vna_power':all_VNA_powers, 'baseline_vna_freq':baseline_f, 'baseline_vna_s21':baseline_s21}, 
    "experimental_config": sweep_configuration}

if args.nebula:
    try:
        with nebula.session(ARCHIVE, artifact_tags=file_tags, reuse=True) as sess:
            
            with sess.artifact(f'vna_power_compression_{today_str}_{tag}.HDF5') as artif:
                dict_to_tome(output_packet,  artif )
            
    except Exception as e:
        print(f"Failed to save to archive; using backup save method. ({e})")

data_filename=os.path.join(base_path, 'data', f'vna_power_waterfall_{today_str}_{tag}.HDF5')
dict_to_tome(output_packet, data_filename)
print(f"Saved data to {data_filename}")

switch.switch_control(-0)
srs1.SetStat(0)
pump1.SetStat(0)

# plot_vnapower_waterfall(data_filename, 6, smooth=True)


