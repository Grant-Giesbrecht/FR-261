import matplotlib.pyplot as plt
import numpy as np
import pyvisa as pv
from stardust.tome import dict_to_tome
from graf.base import save_graf
from pathlib import Path
import argparse
from python_to_machines_installable.CLakeshore370VISA import *
import nebula
import datetime

parser = argparse.ArgumentParser()
parser.add_argument("filename", help="Filename base (excluding extension) for each save format.")
parser.add_argument('-g', '--savegraf', help='Save a graf file.', action="store_true")
parser.add_argument('-p', '--savepng', help='Save a png file.', action="store_true")
parser.add_argument('-t', '--savetome', help='Save a HDF/tome file.', action="store_true")
parser.add_argument('-n', '--nebula', help='Log data into nebula archive', 
action="store_true")
args = parser.parse_args()

if args.nebula:
	ARCHIVE = "arch_postdoc_2026"
	file_tags = ["Ruby", "TDR"]
	device_tags = nebula.input_tag(ARCHIVE)
	file_tags = file_tags + device_tags

tempctrl = CLakeshore370VISA(gpib_address = 13)
temp = tempctrl.getTemp(1) #Convert to K 
print("temp is {}".format(temp))

timestamp_ = str(datetime.datetime.now())

def plot_tdr(t: np.ndarray, y: np.ndarray, time_scale: float = 1e9, time_unit: str = "ns", y_label: str = "Impedance (Ohms)", title:str="Agilent E5071 TDR Trace"):
	"""Plot the retrieved TDR trace."""
	fig, ax = plt.subplots()
	ax.plot(t * time_scale, y, linewidth=1.5)
	ax.set_xlabel(f"Time ({time_unit})")
	ax.set_ylabel(y_label)
	ax.set_title(title)
	ax.grid(True)
	plt.tight_layout()

def get_tdr(inst, channel: int = 1, timeout_ms: int = 5000, use_odd_index: bool = False):
	"""Fetch TDR X-axis and trace data from an E5071."""
	prev_timeout = inst.timeout
	inst.timeout = timeout_ms
	try:
		inst.write(":FORM:DATA ASC;")
		x_vals = inst.query_ascii_values(
			f":CALC{channel}:SEL:DATA:XAX?", container=np.array
		)
		y_vals = inst.query_ascii_values(
			f":CALC{channel}:SEL:DATA:FDAT?", container=np.array
		)

		n_pts = len(x_vals)
		if len(y_vals) == 2 * n_pts:
			start = 1 if use_odd_index else 0
			y_vals = y_vals[start::2]
		elif len(y_vals) > n_pts:
			y_vals = y_vals[:n_pts]

		return x_vals, y_vals
	finally:
		inst.timeout = prev_timeout

rm = pv.ResourceManager()

with rm.open_resource("GPIB0::17::INSTR", timeout=5000) as inst:
	t, y = get_tdr(inst, channel=1, timeout_ms=5000)
	print(f"Points: {len(t)}, t[0..2]: {t[:3]}, y[0..2]: {y[:3]}")
	
	plot_tdr(t, y, title=f"{args.filename}, T={temp} K")
	
	fn_base = Path(args.filename)

	if args.savegraf:
		save_graf(plt.gcf(), fn_base.with_suffix(".graf"), conditions={"temperature_K":temp, "timestamp":timestamp_})
	if args.savepng:
		plt.savefig(fn_base.with_suffix(".png"), dpi=300, bbox_inches='tight')
	if args.savetome:
		dict_to_tome({"t_S":t, "R_ohms":y, "temperature_K": temp, "timestamp":timestamp_}, fn_base.with_suffix(".HDF5"))
	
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
						dict_to_tome({"t_S":t, "R_ohms":y, "temperature_K": temp, "timestamp":timestamp_}, artif)
		
		except Exception as e:
			print(f"Failed to save to archive; using backup save method. ({e})")
	
	plt.show()