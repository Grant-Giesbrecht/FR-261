import pyvisa as pv
import argparse
import time

parser = argparse.ArgumentParser()
parser.add_argument('-g', '--gpib', help='Specify GPIB board string.', default="GPIB0")
parser.add_argument('-t', '--timeoutms', help='Device timeout.', default=300, type=int)
args = parser.parse_args()

rm = pv.ResourceManager()

gpib_board = args.gpib

found_devices = []

for i in range(1, 31):
	
	print(f"Checking address {gpib_board}::{i}::INSTR")
	
	t_0 = time.perf_counter()
	try:
		t0 = time.perf_counter()
		inst_ = rm.open_resource(f"{gpib_board}::{i}::INSTR", timeout=args.timeoutms)
		t1 = time.perf_counter()
		id_ = inst_.query("*IDN?")
		print("Actual timeout (ms):", inst_.timeout)
		t2 = time.perf_counter()
		print(f"open={t1 - t0:.3f}s, query={t2 - t1:.3f}s")
		
		# Add to list
		found_devices.append({"addr":i, "id":id_.strip()})
		
		inst_.close()
		
	except Exception as e:
		t_1 = time.perf_counter()
		print(f"Address {gpib_board}::{i}::INSTR led to error ({e})")
		print(f"timeout = {t_1 - t_0:.2f}")
		

print(f"Found {len(found_devices)} devices:")

for fd in found_devices:
	
	i = fd['addr']
	id = fd['id']
	
	print(f"\t[{i}]: \tID: {id}")