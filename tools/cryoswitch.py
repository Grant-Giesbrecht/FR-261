from python_to_machines_installable.CSwitchControl import *
import argparse
import numpy as np
from colorama import Fore, Style

parser = argparse.ArgumentParser()
parser.add_argument('--set', help='Set switch position. Accepts arguments 1:6, or 0 for off.', type=int, default=None)
# parser.add_argument('--read', help='Read and report switch position.', action='store_true')
args = parser.parse_args()

if args.set is None:
    print(f"No action provided. Nothing changed.")
elif np.abs(args.set) < 0 or np.abs(args.set) > 6:
    print(f"Invalid argument provided")
else:
    try:
        switch = CSwitchControl(verbose = True, comm = "COM12")
        print(f"Setting switch to position {args.set}...")
        time.sleep(1) #Wait for the switch to connect
        switch.switch_control(-1*np.abs(args.set))
        print(f"Switch position changed")
    except Exception as e:
        print(f"{Fore.RED}Failed to communicate with switch. Aborting.{Style.RESET_ALL}")