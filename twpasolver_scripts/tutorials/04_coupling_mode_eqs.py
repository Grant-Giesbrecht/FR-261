################################################################
# SECTION 04:
#
# This tutorial demonstrates how to use the advanced CMEs models to simulate the
# nonlinear response of a TWPA. We explore extended mode systems that go beyond
# the basic pump-signal-idler configuration to include pump harmonics, frequency
# conversion processes, and higher-order effects.
#
# While the basic 3-wave mixing (3WM) model provides a good starting point for
# TWPA analysis, real devices exhibit more complex behavior due to:
#
#	* Pump harmonics: 2nd, 3rd, and higher harmonics of the pump frequency
#	* Frequency conversion: Processes like pump + signal, pump + idler
#	* Signal/idler harmonics: Higher harmonics of signal and idler modes
#	* Device imperfections: Losses and reflections throughout the transmission line
#
# The twpasolver library handles these effects automatically through its 
# ModeArray system and advanced CME solvers.
#

################################################################
# SECTION 04.1:
#
# First, let’s load a KITWPA model and plot its response. Since we are going to
# consider higher order processes, we will initialize TWPAnalysis with a larger
# frequency span to capture pump harmonics.
#

import logging

import matplotlib.pyplot as plt
import numpy as np

from twpasolver import TWPAnalysis
from twpasolver.logger import log
from twpasolver.mathutils import dBm_to_I

log.setLevel(logging.WARNING)

plt.rcParams["font.size"] = 13.5
plt.rcParams["axes.axisbelow"] = True

twpa_file = "model_cpw_dartwars_13nm_Lk8_5.json"
a = TWPAnalysis(twpa=twpa_file, f_arange=(0.2, 30, 0.5e-3))
a.update_base_data()

optimal_pump = 7.4755
a.data["optimal_pump_freq"] = optimal_pump
ax = a.plot_response(pump_freq=optimal_pump)
for i in range(2):
	ax[i].axvline(2 * optimal_pump, ls="--", c="r")
	ax[i].axvline(3 * optimal_pump, ls="--", c="r")
ax[0].set_ylim(-20, 1)

plt.show()

################################################################
# SECTION 04.2:
#
# Properly describing the nonlinear response of TWPAs requires going beyond the 
# basic CMEs system that considers only pump, signal and idler. twpasolver uses 
# ModeArray objects to automatically build and solve CMEs systems including an 
# arbitrary number of physical modes connected by frequency relationships.
#

from twpasolver.modes_rwa import ModeArrayFactory

mode_labels = ["p", "s", "i", "p2"]
mode_relations = [["i", "p-s"], ["p2", "p+p"]]

mode_array_p2 = ModeArrayFactory.create_custom(
    a.data,
    mode_labels=mode_labels,
    mode_directions=[1, 1, 1, 1],
    relations=mode_relations,
)
mode_array_p2.plot_mode_relations(layout="circular")

################################################################
# SECTION 04.3:
#
# For more realistic simulations, you should consider pump harmonics, frequency 
# conversion processes and signal/idler harmonics. The create_extended_3wm 
# method creates a comprehensive set of modes automatically:
#

mode_array = ModeArrayFactory.create_extended_3wm(
    a.data, n_pump_harmonics=2, n_frequency_conversion=2, n_signal_harmonics=1
)
mode_array.plot_mode_relations(show_frequencies=False)
a.add_mode_array("gain_extended", mode_array)

################################################################
# SECTION 04.4:
#
# You can use the model parameter of the gain analysis function to specify which 
# CME model to use. The library provides four models with increasing complexity:
#

s_arange = np.arange(1, 6.5, 0.05)

res_gain_base = a.gain(signal_freqs=s_arange, Is0=1e-6, pump=optimal_pump)
ax = a.plot_gain()
res_gain_extended = a.gain(
    signal_freqs=s_arange,
    Is0=1e-6,
    pump=optimal_pump,
    model="general_ideal",
    mode_array_config="gain_extended",
)
res_gain_with_loss = a.gain(
    signal_freqs=s_arange,
    Is0=1e-6,
    pump=optimal_pump,
    model="general_loss_only",
    mode_array_config="gain_extended",
)

ax.plot(s_arange, res_gain_extended["gain_db"])
ax.plot(s_arange, res_gain_with_loss["gain_db"])
ax.legend(["basic", "extended, ideal", "extended, with loss"])

plt.show()

################################################################
# SECTION 04.5:
#
# The full model including reflections can reveal fine structure in the gain 
# profile that other models miss. For critical applications requiring 
# quantitative agreement with experiment, this model provides the highest 
# accuracy.
#

s_arange = np.arange(3, 3.5, 0.005)
res_gain_with_reflections_narrow = a.gain(
    signal_freqs=s_arange,
    Is0=1e-6,
    pump=optimal_pump,
    model="general",
    mode_array_config="gain_extended",
)
ax = a.plot_gain()
plt.show()

################################################################
# SECTION 04.6:
#
# Another useful feature of TWPAnalysis is the ability to plot the average currents for each mode as a function of position along the transmission line. This helps identify which processes are most relevant to the simulated response and understand the energy flow between different modes:

a.plot_mode_currents()
plt.show()