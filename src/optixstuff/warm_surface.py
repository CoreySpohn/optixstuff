"""A surface that glows because it is warm."""

import equinox as eqx
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, require_range
from hwoutils.planck import planck_photon_radiance
from jax import Array
from jax.typing import ArrayLike

from optixstuff.spectral import Transmission

__all__ = ["WarmSurface"]


def _emissivity(value):
    """Keep a table as it is, and make a float array of a number."""
    return value if isinstance(value, Transmission) else as_float_leaf(value)


class WarmSurface(eqx.Module):
    """One warm surface of an instrument or a telescope: a mirror, a filter, a window.

    It shines into the beam as its share of a black body at its temperature. What the
    light then passes and how much of it reaches a pixel is up to whoever holds the
    surface, by where it sits.

    Attributes:
        temperature_K: Temperature in K, one number, above 0.
        emissivity: Radiance of the surface over that of a black body at its
            temperature, between 0 and 1: one number, or a :class:`Transmission` table
            against wavelength, which is 0 outside the table.
    """

    temperature_K: Array = eqx.field(converter=as_float_leaf)
    emissivity: Array | Transmission = eqx.field(converter=_emissivity)

    def __check_init__(self):
        """Refuse a temperature or an emissivity that no surface has."""
        if self.temperature_K.shape != ():
            raise ValueError("temperature_K must be one number")
        require_range("temperature_K", self.temperature_K, 0.0, open_low=True)
        value = self.emissivity
        if isinstance(value, Transmission):
            value = value.transmission
        elif value.shape != ():
            raise ValueError("emissivity must be one number or a Transmission")
        require_range("emissivity", value, 0.0, 1.0)

    def photon_radiance(self, wavelength_nm: ArrayLike) -> Array:
        """Return what the surface emits, in photons/s/m^2/nm/sr.

        Args:
            wavelength_nm: Wavelengths in nm, a number or an array.

        Returns:
            Emissivity times the Planck photon radiance, shaped like ``wavelength_nm``.
        """
        nm = jnp.asarray(wavelength_nm)
        value = self.emissivity
        if isinstance(value, Transmission):
            value = value(nm)
        return value * planck_photon_radiance(nm, self.temperature_K)
