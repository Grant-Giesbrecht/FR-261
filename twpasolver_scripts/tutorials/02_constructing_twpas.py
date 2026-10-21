################################################################
# SECTION 02.1:
#
# Let’s start by defining some parameters for the cells of the device. We 
# consider a simple design with step modulation between a certain number of 
# loaded and an unloaded cells. We also define the circuit parameters for a mean
# effective TWPA without modulation, and compare the response of the devices.
#


# NOTE: Both unloaded and loaded cells are super-skinny, super high Z0 
# transmission lines with fingers. The UNLOADED sections have Z0=50 ohms using 
# LONG FINGERS, and the LOADED sections have Z0 > 50 ohms using SHORT FINGERS. 
#
# NOTE: LOADED cells mean higher Z0. This is why the LOADED cells have a lower C.

import matplotlib.pyplot as plt
import numpy as np
from numba import njit

from twpasolver.frequency import Frequencies
from twpasolver.models import TWPA, LCLfBaseCell, StubBaseCell

freqs = np.arange(1e9, 12e9, 2e6)
N_u = 60 # Number of UNLOADED cells per SUPERCELL
N_l = 6 # Number of LOADED cells per SUPERCELL
N_sc = 1000 # Number of SUPERCELLS in the DEVICE (N_u unloaded cells + N_l loaded cells per supercell)
N = N_sc * (N_u + N_l) # Total number of SUB-CELLS (unloaded or laoded cells) in the DEVICE

# Cell capacitances, expressed in F
C_u = 18.81e-15 # Capacitance of an UNLOADED cell
C_l = 7.0e-15 # Capacitance of LOADED cell (it's )
C_eff = (N_u * C_u + N_l * C_l) / (N_u + N_l)

# Cell inductances, expressed in H
L_u = 45.2e-12 # Series inductance along the line, same for UNLOADED and LOADED
L_l = 45.2e-12 # (See above)
L_eff = (N_u * L_u + N_l * L_l) / (N_u + N_l) # MEAN inductance per SUB-CELL

# Finger inductances, expressed in H
L_f_u = 1.02e-9 # Inductance moving along finger (High because this is section with LONG finger)
L_f_l = 0.335e-9 # Inductance moving along finger (Low because this is section with SHORT finger)
L_f_eff = (N_u * L_f_u + N_l * L_f_l) / (N_u + N_l) # MEAN finger inductance per SUB-CELL

# Characteristic inductance
Z_0 = np.sqrt(L_u / C_u) # Impedance of unloaded (Z0=50ohm) section
Z_l = np.sqrt(L_l / C_l) # Impedance of LOADED section (High impedance) section
Z_eff = np.sqrt(L_eff / C_eff)

# Geometric lengths 
l1_u = 102e-6 # Length of UNLOADED or LONG fingers
l1_l = 33.5e-6 # Length fo LOADED or SHORT fingers
l2 = 2e-6 # Unsure, maybe width of finger, ie length of SUB-CELL

################################################################
# SECTION 02.2:
#
# We can now define the models for the cells and TWPAs. The 
# twpasolver.models.TWPA class is derived from twpasolver.models.TwoPortArray, 
# with additional arguments to represent the parameters of the nonlinear 
# response, which will be used to find the phase-matching condition and the gain
# profile in the next tutorial. The LCLfBaseCell model determines the single
# cell response as detailed in Appendix B of 10.1103/PRXQuantum.
#

unloaded = LCLfBaseCell(C=C_u, L=L_u, Lf=L_f_u, N=N_u / 2)
loaded = LCLfBaseCell(C=C_l, L=L_l, Lf=L_f_l, N=N_l)
twpa = TWPA(cells=[unloaded, loaded, unloaded], N=N_sc)

# Effective mean cell and unmodulated TWPA
eff = LCLfBaseCell(C=C_eff, L=L_eff, Lf=L_f_eff, N=N_u + N_l)
twpa_not_loaded = TWPA(cells=[eff], N=N_sc)

twpa.model_dump()

################################################################
# SECTION 02.3:
#
# As usual, we plot the response of the devices, starting from the magnitude of
#  S21. The cell modulation creates a stopband.
#

net = twpa.get_network(freqs)
net_unmodulated = twpa_not_loaded.get_network(freqs)

net.s21.plot_s_db(label="Step modulation", lw=1)
net_unmodulated.s21.plot_s_db(label="No modulation", lw=1)
plt.ylabel("$|S_{21}|$ (dB)")
plt.ylim([-50, 10])
plt.grid()

plt.show()

################################################################
# SECTION 02.4:
#
# Another important aspect of the response of a TWPA is the nonlinear dependence 
# of the phase of S21. The modulation creates a resonance-like profile that 
# restricts the phase matching condition to a controllable range.
#

linear_disp = 2 * np.pi * freqs * np.sqrt(C_eff * L_eff)

plt.plot(freqs * 1e-9, -net.s21.s_rad_unwrap.flatten() / N - linear_disp, label="Step modulation", lw=1)
plt.plot(freqs * 1e-9, -net_unmodulated.s21.s_rad_unwrap.flatten() / N - linear_disp, label="No modulation", lw=1)

plt.xlabel("Frequencies (GHz)")
plt.ylabel("$k^*$ (rad)")
plt.legend()
plt.grid()

plt.show()

################################################################
# SECTION 02.5:
#
# It is also possible to explicitly use the composition of basic circuit
# elements to generate a TWPA. Here’s how to repoduce the LCLfBaseCell model 
# starting from inductors and capacitors.
#

from twpasolver.models import Capacitance, Inductance, compose

L_line_u = Inductance(L=L_u)
fingers_u = compose(Capacitance(C=C_u / 2), Inductance(L=L_f_u), N=2, twoport_parallel=True)
cell_u = compose(L_line_u, fingers_u, N=N_u / 2)

L_line_l = Inductance(L=L_l)
fingers_l = compose(Capacitance(C=C_l / 2), Inductance(L=L_f_l), N=2, twoport_parallel=True)
cell_l = compose(L_line_l, fingers_l, N=N_l)

twpa_from_basic = TWPA(cells=[cell_u, cell_l, cell_u], N=N_sc)

# Plot the nonlinear phase response
plt.plot(freqs * 1e-9, -net.s21.s_rad_unwrap.flatten() / N - linear_disp, label="From LCLfBaseCell", lw=1)
plt.plot( freqs * 1e-9, -twpa_from_basic.get_network(freqs).s21.s_rad_unwrap.flatten() / N - linear_disp, label="From basic components", lw=1, ls="--")

plt.xlabel("Frequencies (GHz)")
plt.ylabel("$k^*$ (rad)")
plt.legend()
plt.grid()

plt.show()

################################################################
# SECTION 02.-1: Addendum
#
# I added this to create the JSON file required for 03.
#

import json
with open('twpa_02.json', 'w') as fh:
	json.dump(twpa.model_dump(), fh)