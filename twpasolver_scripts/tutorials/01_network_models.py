################################################################
# SECTION 01.1:
#
# Let’s start with a simple example of analyzing a capacitor. We will create a
#  capacitor model, compute its response over a frequency range, and plot the
#  S-parameters.
#

import matplotlib.pyplot as plt
import numpy as np

from twpasolver.mathutils import to_dB
from twpasolver.models import Capacitance

# Define frequency range
freqs = np.arange(1e9, 10e9, 1e6)

# Create capacitor
C_val = 1e-12  # 1 pF
C = Capacitance(C=C_val)

# Get network response and plot S11
net = C.get_network(freqs)
net.s11.plot_s_db(label="S11, from skrf.Network", lw=1)

# Get cell response and plot S11
cell = C.get_cell(freqs)
plt.plot(cell.freqs, to_dB(cell.s.S11), label="S11, from TwoPortCell", ls="--", lw=1)
plt.ylabel("S11 (dB)")
plt.legend()
plt.grid()
plt.show()

################################################################
# SECTION 01.2:
#
# Dumping the model to JSON and recovering it
#

C.dump_to_file("Capacitor.json")
C_recovered = Capacitance.from_file("Capacitor.json")
print(C == C_recovered)
C.model_dump()

################################################################
# SECTION 01.3:
#
# Now let’s create an LC resonator by combining an inductor and a capacitor, 
# which returns a OnePortArray, and plotting its frequency response.
#

import matplotlib.pyplot as plt
import numpy as np

from twpasolver.mathutils import to_dB
from twpasolver.models import Capacitance, Inductance, Resistance, compose

# Define frequency range
freqs = np.arange(1e9, 10e9, 2e6)

# Resonance frequency and inductance value
f_res = 5e9
L_val = 1e-9
R_val = 1e-3

# Create series LC resonator
L = Inductance(L=L_val)
C = Capacitance(C=1 / ((f_res * 2 * np.pi) ** 2 * L_val))
R = Resistance(R=R_val)
LCres = compose(L, C, R)

net = LCres.get_network(freqs)
net.s11.plot_s_db(lw=1)
plt.ylabel("S11 (dB)")
plt.grid()
plt.show()

################################################################
# SECTION 01.4:
#
# Finally, we create an array of LC resonators with different resonance 
# frequencies inserted in parallel in a two-port network and observe their 
# combined response.
#

from twpasolver.models import TwoPortArray

# Create array of LC resonators with different resonance frequencies
LCarray = TwoPortArray()
for f_res in np.linspace(2e9, 8e9, 3):
    C = Capacitance(C=1 / ((f_res * 2 * np.pi) ** 2 * L_val))
    LC = compose(L, C, R)
    LC.twoport_parallel = True
    LCarray.append(LC)

# Get network response and plot S21
net = LCarray.get_network(freqs)
net.s21.plot_s_db(lw=1, label="S21")
plt.ylabel("S21 (dB)")
plt.grid()
plt.show()

