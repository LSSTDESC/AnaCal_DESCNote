"""File-mode AnaCal ingest for TXPipe.

``TXIngestAnacal`` only reads merged catalogs from an LSST butler.  This
subclass reads one merged catalog from a FITS file instead (the
``merged*.fits`` written by the end-to-end simulation tests) and reuses
every other step of the parent stage unchanged: the derived columns
(``process_anacal_shear_data``), the HDF5 layout and the TXPipe aliases.

Loaded by ceci through ``python_paths`` + ``modules`` (see ingest.yml),
so the TXPipe checkout is not modified.
"""

from astropy.table import Table
from txpipe.base_stage import PipelineStage
from txpipe.data_types import FitsFile, ShearCatalog
from txpipe.ingest.anacal import TXIngestAnacal
from txpipe.utils.hdf_tools import repack


class TXIngestAnacalFits(TXIngestAnacal):
    """Ingest an xlens merged AnaCal catalog from a FITS file."""

    name = "TXIngestAnacalFits"
    inputs = [("anacal_catalog", FitsFile)]
    outputs = [("shear_catalog", ShearCatalog)]

    def run(self):
        data = Table.read(self.get_input("anacal_catalog"), hdu=1)
        missing = [c for c in self.setup_input() if c not in data.colnames]
        if missing:
            raise ValueError(f"merged catalog lacks columns: {missing}")
        shear_data = self.process_anacal_shear_data(data)
        n = len(data)
        outfile = self.setup_output("shear_catalog", "shear", shear_data, n)
        outfile["shear"].attrs["catalog_type"] = "anacal"
        self.write_output(outfile, "shear", shear_data, 0, n)
        self.aliasing(outfile)
        outfile.close()
        print(f"Ingested {n:,} rows, {len(shear_data)} columns")
        repack(self.get_output("shear_catalog"))


if __name__ == "__main__":
    PipelineStage.main()
