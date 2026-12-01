#!/usr/bin/env python3
"""
Plot the temporal evolution of various shock radii for CCSN simulations.
"""

import matplotlib
matplotlib.use("Agg")

from glob import glob

import h5py
import numpy as np
import matplotlib.pyplot as plt


# Get the bounce time from HDF snapshots
fn_list = glob("../Data_??????")

if fn_list:
    fn = sorted(fn_list)[-1]

    with h5py.File(fn, "r") as h5obj:
        time_bounce = h5obj["User"]["UserPara"]["CCSN_BounceTime"]
else:
    time_bounce = -1.0


# Load data
fn = "../Record__CCSN_Properties"

time, rsh_min, rsh_ave_v, rsh_ave_vinv, rsh_max = np.genfromtxt(fn, usecols = [0, 7, 8, 9, 10], unpack = True)

time         *= 1e3  # in ms
rsh_min      /= 1e5  # in km
rsh_ave_v    /= 1e5  # in km
rsh_ave_vinv /= 1e5  # in km
rsh_max      /= 1e5  # in km

if time_bounce > 0:
    time -= time_bounce  # postbounce time

# Plot
fig, axes = plt.subplots()
alpha = 0.8

axes.plot(time, rsh_min,      alpha = alpha, label = "Minimum")
axes.plot(time, rsh_ave_v,    alpha = alpha, label = "Average (Weight=Vol)")
axes.plot(time, rsh_ave_vinv, alpha = alpha, label = "Average (Weight=1/Vol)", ls = "dashed")
axes.plot(time, rsh_max,      alpha = alpha, label = "Maximum")


if time_bounce > 0:
    axes.set_xlabel("Time after Bounce [ms]")
else:
    axes.set_xlabel("Time[ms]")
axes.set_ylabel("Shock Radius [km]")
axes.set_xlim(0, None)
axes.legend()

fig.tight_layout()
plt.savefig("CCSN_Rsh.png", dpi = 200)

plt.close(fig)
