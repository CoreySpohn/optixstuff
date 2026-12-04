"""The rates and hardware of the shared example for the exposure-time tutorial."""

from types import SimpleNamespace

import numpy as np

import optixstuff as ox
from optixstuff.spectral import Band, Quadrature

PHOTONS_PER_S = {
    "planet": 0.0411,
    "star_leakage": 0.022893,
    "local_zodi": 0.020274,
    "exozodi": 0.062907,
}
N_PIX = 3.8217


def build():
    """Return the detector, band, photon ledger and electron rates of the example."""
    detector = ox.Detector(
        pixel_scale_arcsec=0.01,
        shape=(64, 64),
        qe=0.9,
        dark_current_e_per_pixel_s=3e-5,
        clock_induced_charge_e_per_pixel_frame=1e-3,
    )
    band = Band(525.0, 575.0)
    width_nm = band.high_nm - band.low_nm
    quadrature = Quadrature.build((band,), detector, order=2)
    photon_rates = ox.Rates(
        quadrature,
        "photon",
        n_pix=N_PIX,
        **{
            name: np.full((1, 2), value / width_nm)
            for name, value in PHOTONS_PER_S.items()
        },
    )
    electrons = detector.electrons(photon_rates)
    total = sum(float(getattr(electrons, name)[0]) for name in PHOTONS_PER_S)
    frame_time_s = N_PIX / (6.73 * total)
    return SimpleNamespace(
        detector=detector,
        band=band,
        quadrature=quadrature,
        photon_rates=photon_rates,
        electrons=electrons,
        frame_time_s=frame_time_s,
        post_processing=ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0),
    )
