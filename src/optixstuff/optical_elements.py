"""Optical losses against wavelength, for the throughput of a lenslet array."""

import abc
from typing import final

import equinox as eqx
import numpy as np
from hwoutils.leaves import as_float_leaf, require_range
from jax.typing import ArrayLike
from jaxtyping import Array

from optixstuff.spectral import Transmission


class AbstractOpticalElement(eqx.Module):
    """An element that passes a share of the light, by wavelength."""

    @abc.abstractmethod
    def spectral_breaks_nm(self) -> np.ndarray:
        """Return the host wavelength breaks [nm] for this model.

        Returns:
            Break wavelengths in nm as a 1D array; empty when the model declares none.
        """

    @abc.abstractmethod
    def get_throughput(self, wavelength_nm: ArrayLike) -> ArrayLike:
        """Fractional throughput at a given wavelength.

        Args:
            wavelength_nm: Wavelength in nanometers.

        Returns:
            Throughput in [0, 1].
        """


@final
class ConstantThroughput(AbstractOpticalElement):
    """An optical element with wavelength-independent throughput.

    Attributes:
        throughput: Fractional throughput in [0, 1], independent of wavelength.
    """

    throughput: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse what is no share, such as a percentage."""
        require_range("throughput", self.throughput, 0.0, 1.0)

    def get_throughput(self, wavelength_nm: ArrayLike) -> ArrayLike:
        """Return constant throughput, ignoring wavelength.

        Args:
            wavelength_nm: Wavelength in nanometers; ignored.

        Returns:
            The constant throughput.
        """
        return self.throughput

    def spectral_breaks_nm(self) -> np.ndarray:
        """The wavelength dependence is smooth throughout the band.

        Returns:
            An empty array.
        """
        return np.empty(0)


@final
class TransmissiveElement(AbstractOpticalElement):
    """An optical element holding a spectral Transmission.

    Attributes:
        transmission: Spectral Transmission giving the throughput.
    """

    transmission: Transmission

    def spectral_breaks_nm(self) -> np.ndarray:
        """Delegate to the held transmission table.

        Returns:
            Break wavelengths in nm of the held Transmission.
        """
        return self.transmission.spectral_breaks_nm()

    def get_throughput(self, wavelength_nm: ArrayLike) -> ArrayLike:
        """Evaluate the held response at wavelengths in nanometers.

        Args:
            wavelength_nm: Wavelength in nanometers.

        Returns:
            Throughput from the held Transmission, shaped like ``wavelength_nm``.
        """
        return self.transmission(wavelength_nm)
