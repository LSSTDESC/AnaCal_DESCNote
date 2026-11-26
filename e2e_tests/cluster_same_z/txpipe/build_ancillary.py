"""Hand-built inputs of the tangential-shear stages for the cluster test.

    python build_ancillary.py lens      RUN_DIR
        exposures.hdf5    -- one "field centre" at the halo position (the
                             tract centre, RA = Dec = 0), the lens of
                             TXGammaTFieldCenters
        random_cats.hdf5  -- uniform randoms over the source footprint
                             (TXJackknifeCenters needs them)
    python build_ancillary.py metadata  RUN_DIR
        tracer_metadata.hdf5 -- area and per-bin source statistics, copied
                             from the counts in shear_tomography_catalog.hdf5
                             (so it runs after the calibration stages)

RUN_DIR is the TXPipe output directory holding shear_catalog.hdf5.
"""

import sys

import h5py
import numpy as np

HALO = (0.0, 0.0)  # RA, Dec [deg]: the tract centre
N_RANDOM = 100_000


def wrap(ra):
    return (ra + 180.0) % 360.0 - 180.0


def footprint(run_dir):
    """RA (wrapped to [-180, 180)) and Dec limits of the sources [deg]."""
    with h5py.File(f"{run_dir}/shear_catalog.hdf5", "r") as f:
        ra = wrap(f["shear/ra"][:])
        dec = f["shear/dec"][:]
    return ra.min(), ra.max(), dec.min(), dec.max()


def build_lens(run_dir):
    with h5py.File(f"{run_dir}/exposures.hdf5", "w") as f:
        g = f.create_group("visits")
        g.create_dataset("ra", data=np.array([HALO[0]], dtype="f8"))
        g.create_dataset("dec", data=np.array([HALO[1]], dtype="f8"))
    ra_lo, ra_hi, dec_lo, dec_hi = footprint(run_dir)
    rng = np.random.default_rng(42)
    ra = rng.uniform(ra_lo, ra_hi, N_RANDOM) % 360.0
    sin_lo, sin_hi = np.sin(np.radians([dec_lo, dec_hi]))
    dec = np.degrees(np.arcsin(rng.uniform(sin_lo, sin_hi, N_RANDOM)))
    with h5py.File(f"{run_dir}/random_cats.hdf5", "w") as f:
        g = f.create_group("randoms")
        g.attrs["nbin"] = 1
        g.create_dataset("ra", data=ra)
        g.create_dataset("dec", data=dec)
        g.create_dataset("z", data=np.zeros(N_RANDOM))
        g.create_dataset("comoving_distance", data=np.zeros(N_RANDOM))
        g.create_dataset("bin", data=np.zeros(N_RANDOM, dtype="i8"))
        g.create_dataset("weight", data=np.ones(N_RANDOM))
    print(f"wrote exposures.hdf5 (lens at {HALO}) and random_cats.hdf5")


def build_metadata(run_dir):
    ra_lo, ra_hi, dec_lo, dec_hi = footprint(run_dir)
    area = ((ra_hi - ra_lo) * np.cos(np.radians(0.5 * (dec_lo + dec_hi)))
            * (dec_hi - dec_lo) * 3600.0)  # arcmin^2
    with h5py.File(f"{run_dir}/shear_tomography_catalog.hdf5", "r") as f:
        counts = {k: f["counts"][k][:] for k in
                  ("sigma_e", "N_eff", "mean_e1", "mean_e2", "counts")}
    with h5py.File(f"{run_dir}/tracer_metadata.hdf5", "w") as f:
        t = f.create_group("tracers")
        t.attrs["area"] = area
        t.attrs["area_unit"] = "arcmin^2"
        for k in ("sigma_e", "N_eff", "mean_e1", "mean_e2"):
            t.create_dataset(k, data=counts[k])
        t.create_dataset("source_counts", data=counts["counts"])
    print(f"wrote tracer_metadata.hdf5 (area = {area:.1f} arcmin^2)")


if __name__ == "__main__":
    {"lens": build_lens, "metadata": build_metadata}[sys.argv[1]](sys.argv[2])
