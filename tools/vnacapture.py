from python_to_machines_installable.CAgilent8722ESVISA import * #The pumps for the TWPA
from stardust.units import lin_to_dB
import argparse
import numpy as np
from colorama import Fore, Style
from stardust.tome import dict_to_tome
from graf.base import save_graf
from pathlib import Path
from python_to_machines_installable.CLakeshore370VISA import *
import nebula
import datetime
import subprocess, sys, tempfile, pickle

def plot_vna_mag(data:dict, label:str="", title:str=""):
	''' Helper function to plot the data output from a VNA get_trace_data() call.
	
	Args:
		data (dict): VNA trace data to plot
		label (str): Optional label for data
	
	Returns:
		None
	'''
	plt.plot(np.array(data['x'])/1e9, lin_to_dB(np.abs(data['y'])), label=label)
	
	plt.grid(True)
	plt.xlabel("Frequency [GHz]")
	plt.ylabel("S-Parameters [dB]")
	plt.title(title)
	 


parser = argparse.ArgumentParser()
parser.add_argument("filename", help="Filename base (excluding extension) for each save format.")
parser.add_argument('-g', '--savegraf', help='Save a graf file.', action="store_true")
parser.add_argument('-p', '--savepng', help='Save a png file.', action="store_true")
parser.add_argument('-t', '--savetome', help='Save a HDF/tome file.', action="store_true")
parser.add_argument('-z', '--savenpz', help='Save a NPZ file.', action="store_true")
parser.add_argument('-c', '--capture', help='Run a trigger and capture after.', 
action="store_true")
parser.add_argument('-n', '--nebula', help='Log data into nebula archive', 
action="store_true")
parser.add_argument('-d', '--detach', help='Open plot in a separate process and exit immediately.', action="store_true")
args = parser.parse_args()

if args.nebula:
	ARCHIVE = "arch_postdoc_2026"
	file_tags = ["Ruby", "S-parameters"]
	device_tags = nebula.input_tag(ARCHIVE)
	file_tags = file_tags + device_tags

tempctrl = CLakeshore370VISA(gpib_address = 13)
temp = tempctrl.getTemp(1) #Convert to K 
print("temp is {}".format(temp))

timestamp_ = str(datetime.datetime.now())

vna = CAgilent8722ESVISA(gpib_address = 19, timeout_s=10)
time.sleep(1) #Wait for the switch to connect

# Capture data
if args.capture:
	
	timeout_ = vna.obj.timeout
	vna.obj.timeout = 30000 # 30 seconds
	vna.obj.write("HOLD; SING; WAIT")
	print(f"Running single trigger...", end="", flush=True)
	vna.obj.query("*IDN?")
	vna.obj.timeout = timeout_
	print(f" \tDone.")
wave = vna.get_waveform()

plot_vna_mag(wave, title=f"T={temp} K, ({Path(args.filename).name}.*)")

fn_base = Path(args.filename)

if args.savegraf:
	save_graf(plt.gcf(), fn_base.with_suffix(".graf"), conditions={"temperature_K":temp, "timestamp":timestamp_})
if args.savepng:
	plt.savefig(fn_base.with_suffix(".png"), dpi=300, bbox_inches='tight')
if args.savetome:
	dict_to_tome({"waveform":wave, "temperature_K": temp, "timestamp":timestamp_}, fn_base.with_suffix(".HDF5"))
if args.savenpz:
	np.savez(fn_base.with_suffix(".npz"), waveform=wave, temp_K=temp, timestamp=timestamp_)

if args.nebula:
	try:
		with nebula.session(ARCHIVE, artifact_tags=file_tags, reuse=True) as sess:
			
			if args.savegraf:
				with sess.artifact(fn_base.with_suffix(".graf")) as artif:
					save_graf(plt.gcf(), artif, conditions={"temperature_K":temp, "timestamp":timestamp_} )
			if args.savepng:
				with sess.artifact(fn_base.with_suffix(".png")) as artif:
					plt.savefig(artif, dpi=300, bbox_inches='tight')
			if args.savetome:
				with sess.artifact(fn_base.with_suffix(".tome")) as artif:
					dict_to_tome({"waveform":wave, "temperature_K": temp, "timestamp":timestamp_}, artif)
			if args.savenpz:
				with sess.artifact(fn_base.with_suffix(".npz")) as artif:
					np.savez(artif, waveform=wave, temp_K=temp, timestamp=timestamp_)
	
	except Exception as e:
		print(f"Failed to save to archive; using backup save method. ({e})")

if args.detach:
	tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pkl")
	pickle.dump(plt.gcf(), tmp)
	tmp.close()
	pyw = Path(sys.executable).with_name("pythonw.exe")
	exe = str(pyw) if pyw.exists() else sys.executable
	cmd = f"import pickle, os, matplotlib.pyplot as plt; fig = pickle.load(open(r'{tmp.name}', 'rb')); os.remove(r'{tmp.name}'); plt.show()"
	subprocess.Popen([exe, "-c", cmd], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
else:
	plt.show()
