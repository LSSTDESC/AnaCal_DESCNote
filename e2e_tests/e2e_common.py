"""Shared pieces of the end-to-end simulation tests.

One tract of NPATCH x NPATCH patches of round (isotropic) galaxies with
exponential bulge and disk; every patch is simulated in r, i, z without
noise, force-measured with MeasureCoaddsPipe on a truth-based
detection catalog, and the per-patch catalogs are merged with MergePipe
into one tract catalog (band-combined shapes, is_primary rows only).
"""

import os

import anacal
import numpy as np
import numpy.lib.recfunctions as rfn
from astropy.table import Table
from lsst.skymap.discreteSkyMap import DiscreteSkyMap, DiscreteSkyMapConfig

from xlens.processor.measure_coadds import (
    MeasureCoaddsPipe,
    MeasureCoaddsPipeConfig,
)
from xlens.processor.merge import MergePipe, MergePipeConfig
from xlens.simulator.sim import MultibandSimConfig, MultibandSimTask
from xlens.utils.handle import make_exposure_handles

BANDS = ["r", "i", "z"]
SURVEY = "lsst"
PIXEL_SCALE = 0.2
NPATCH = 3  # patches per tract side
PATCH_BORDER = 40  # pixels, overlap between neighbouring patches
TRUTH_ID = "truth_id"  # detection column: row number in the truth catalog
# Input-galaxy cuts.  The tests are meant for ISOLATED galaxies on a
# 12 arcsec grid; a bright galaxy several arcsec across spills light onto
# its grid neighbours and corrupts their shapes.
MAX_DISK_SEMI_MAJOR = 2.0  # arcsec; the half-light radius is never larger
MIN_I_MAG = 20.0  # keep galaxies fainter than this in i


class TableHandle:
    """Stand-in butler handle of one patch catalog for MergePipe."""

    def __init__(self, table, patch):
        self._table = table
        self.dataId = {"patch": patch}

    def get(self):
        return self._table


def make_skymap(npix):
    """One tract of NPATCH x NPATCH patches centred on (0, 0).

    Each patch has npix x npix inner pixels and a PATCH_BORDER overlap with
    its neighbours (none on a side that lies on the tract edge).
    """
    config = DiscreteSkyMapConfig()
    config.projection = "TAN"
    config.raList = [0.0]
    config.decList = [0.0]
    # slightly inside the half-side, so the tract is NPATCH patches wide
    config.radiusList = [0.49 * NPATCH * npix * PIXEL_SCALE / 3600.0]
    config.rotation = 0.0
    config.patchInnerDimensions = [npix, npix]
    config.patchBorder = PATCH_BORDER
    config.pixelScale = PIXEL_SCALE
    config.tractOverlap = 0.0
    skymap = DiscreteSkyMap(config=config)
    assert tuple(skymap[0].getNumPatches()) == (NPATCH, NPATCH)
    return skymap


def select_galaxies(catalog_config):
    """Keep only input galaxies small enough to stay isolated on the grid.

    Uses the catalog task's own selection on input-catalog columns:
    ``a_d``, the disk semi-major half-light radius (the catalog has no
    half-light-radius column; hlr = sqrt(a_d * b_d) <= a_d, so this cut
    also bounds hlr), and ``i_ab``, the i-band magnitude.  A limit is
    needed on both sides of every column, hence the open ones.
    """
    catalog_config.select_observable = ["a_d", "i_ab"]
    catalog_config.select_lower_limit = [-1.0, MIN_I_MAG]
    catalog_config.select_upper_limit = [MAX_DISK_SEMI_MAJOR, 100.0]


def sim_config(isotropic=True):
    """Noiseless images of galaxies with exponential bulge and disk.

    Round (isotropic) galaxies carry no shape noise, so a single
    realisation is enough and no rotated copies are drawn.  With
    ``isotropic=False`` the galaxies keep their catalog shapes, which the
    selection-bias tests need.
    """
    config = MultibandSimConfig()
    config.survey_name = SURVEY
    config.force_isotropic = isotropic
    config.force_galaxy_profile = 2
    config.draw_image_noise = False
    return config


def truth_detection(truth):
    """Detection catalog built from the whole truth catalog, row for row.

    The TRUTH_ID column holds the row number in the truth catalog; the
    pipeline writes it out as ``object_id``, which is how the measured rows
    are linked back to the truth.  Nothing is cut here: rows off the images
    or too close to an image edge are dropped by MeasureCoaddsPipe itself.
    """
    detection = anacal.table.make_catalog_empty(
        np.zeros(len(truth)), np.zeros(len(truth))
    )
    detection["ra"] = truth["ra"]
    detection["dec"] = truth["dec"]
    # truth positions cannot respond to shear
    detection["wsel"] = 1.0
    detection["dwsel_dg1"] = 0.0
    detection["dwsel_dg2"] = 0.0
    return rfn.append_fields(
        detection, TRUTH_ID, np.arange(len(truth), dtype=np.int64),
        usemask=False,
    )


def simulate_measure_merge(skymap, truth, detection, seed, outdir, tag,
                           save_images, isotropic=True):
    """Simulate + force-measure every patch, then merge the tract.

    ``truth`` is the truth catalog the images are drawn from and
    ``detection`` the detection catalog built from it, row for row.

    MeasureCoaddsPipe drops the detections that are off a patch image or
    within ``anacal.bound`` (35) pixels of its edge -- on the tract edge,
    where a patch has no border -- and is_primary keeps one copy of those
    in the patch overlaps.

    Returns the merged catalog as a structured array.  Its ``object_id`` is
    the row number of each galaxy in ``truth``.  It also carries the
    columns a simulation lacks but TXPipe's AnaCal ingest needs: the
    photo-z point estimates ``zmode_*`` (the truth redshift, which does not
    respond to shear) and the extinctions ``lsst_a_<band>`` (zero).
    """
    simtask = MultibandSimTask(config=sim_config(isotropic))
    pconfig = MeasureCoaddsPipeConfig()
    pconfig.detection_bands = BANDS
    pconfig.external_detection_id_column = TRUTH_ID
    pconfig.anacal.force_size = True
    pconfig.anacal.force_center = True
    pconfig.anacal.do_noise_bias_correction = False
    pconfig.fpfs.do_noise_bias_correction = False
    pconfig.fpfs.sigma_shapelets1 = 0.52  # floor; kernel follows the PSF
    pconfig.doPsfHsmMoments = True  # PSF moment columns, used by TXPipe
    pipe = MeasureCoaddsPipe(config=pconfig)

    handles = []
    for patch_id in range(NPATCH * NPATCH):
        exposures = {}
        for band in BANDS:
            exposures[band] = simtask.run(
                tract_info=skymap[0], patch_id=patch_id, band=band,
                seed=seed, truthCatalog=truth,
            ).simExposure
            if save_images:
                image_dir = os.path.join(outdir, "image")
                os.makedirs(image_dir, exist_ok=True)
                exposures[band].writeFits(os.path.join(
                    image_dir, f"sim_{tag}_patch{patch_id}_{band}.fits"))
        # the whole-tract detection catalog goes to every patch: the pipe
        # keeps the rows on this patch and is_primary keeps the inner ones
        cat = pipe.run(
            exposure_handles_dict=make_exposure_handles(
                exposures, tract=0, patch=patch_id, skyMap=skymap,
            ),
            corr_array=None,
            skyMap=skymap,
            tract=0,
            patch=patch_id,
            detection=detection,
        ).anacalCatalog
        handles.append(TableHandle(Table(np.asarray(cat)), patch_id))

    mconfig = MergePipeConfig()
    mconfig.bands = [f"{SURVEY}_{b}" for b in BANDS]
    # the simulated tangent-plane WCS has no shear or rotation, and the
    # truth shear is in the same (GalSim) pixel frame
    mconfig.do_wcs_correction = False
    mconfig.flipu_wcs = False
    merged = MergePipe(config=mconfig).run(
        srcList=handles, skymap=skymap, tract=0,
    ).mergedCatalog
    merged = np.asarray(merged)

    # object_id is the truth row (TRUTH_ID), so no position matching
    truth_row = merged["object_id"]
    assert len(np.unique(truth_row)) == len(truth_row), "duplicate galaxy"
    print(f"{tag}: {len(detection)} detections, {len(merged)} merged",
          flush=True)
    redshift = np.asarray(truth["redshift"][truth_row], dtype=np.float32)
    names = [f"zmode_{s}" for s in ("0", "1p", "1m", "2p", "2m")]
    data = [redshift] * len(names)
    names += [f"{SURVEY}_a_{b}" for b in BANDS]
    data += [np.zeros(len(merged), dtype=np.float32)] * len(BANDS)
    return rfn.append_fields(merged, names, data, usemask=False)


def shear_and_response(cat, ic):
    """Weighted e_ic and its shear response from the merged catalog."""
    e = cat[f"fpfs1_e{ic}"]
    return (
        cat["wsel"] * e,
        cat["wsel"] * cat[f"fpfs1_de{ic}_dg{ic}"] + cat[f"dwsel_dg{ic}"] * e,
    )
