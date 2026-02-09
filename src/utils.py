"""Shared utility functions for the beamforming system."""

import numpy as np

SPEED_OF_LIGHT = 3e8  # m/s


def db2lin(val_db):
    """Convert dB to linear scale."""
    return 10.0 ** (np.asarray(val_db) / 10.0)


def lin2db(val_lin):
    """Convert linear scale to dB."""
    return 10.0 * np.log10(np.asarray(val_lin))


def dbm2watt(val_dbm):
    """Convert dBm to Watts."""
    return 10.0 ** ((np.asarray(val_dbm) - 30.0) / 10.0)


def wrap_angle(angle_rad):
    """Wrap angle(s) to [-pi, pi]."""
    return (np.asarray(angle_rad) + np.pi) % (2.0 * np.pi) - np.pi


def wavelength(fc_ghz):
    """Return wavelength in meters for carrier frequency in GHz."""
    return SPEED_OF_LIGHT / (fc_ghz * 1e9)
