<p align="center">
  <img width = 250 src="https://raw.githubusercontent.com/HabitableWorldsObservatory/yippy/main/docs/_static/logo.png" alt="yippy logo" />
  <br><br>
</p>

<p align="center">
  <a href="https://pypi.org/project/yippy/"><img src="https://img.shields.io/pypi/v/yippy.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://yippy.readthedocs.io"><img src="https://readthedocs.org/projects/yippy/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/HabitableWorldsObservatory/yippy/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/HabitableWorldsObservatory/yippy/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/HabitableWorldsObservatory/yippy/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/HabitableWorldsObservatory/yippy/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.20172435"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.20172435-blue?style=flat-square" alt="DOI"/></a>
</p>

---

# yippy

A Python and JAX library that reads coronagraph yield input packages (YIPs), gives
their images between the places that they hold, writes such packages from any optic, and
exports to EXOSIMS and AYO.

## Installation

```bash
pip install yippy
```

## Quick start

A package holds images of points, centered stars and an even sky. Its angular unit
is lambda/D, the reference wavelength (`LAMBDA`) divided by the circumscribed
pupil diameter (`D`). `TableOptics` turns the package into an optic, a model that
gives the image of a source on a specified grid. [optixstuff](https://optixstuff.readthedocs.io/en/latest/)
provides the grid and the interface that cameras use to read the model.

Enable 64-bit JAX first. If the catalog name is not a local path, `open_yip`
downloads and caches the archive on first use.

```python
import jax

jax.config.update("jax_enable_x64", True)

import numpy as np
from optixstuff.grids import PixelGrid
from yippy import open_yip
from yippy.table import TableOptics

optics = TableOptics(open_yip("eac1_aavc_2d").prepare())  # or the path of a folder

nodes = np.array([optics.band.center_nm])  # nm
lod = optics.lod_arcsec(nodes[0])  # one lambda/D in arcsec
grid = PixelGrid.regular((128, 128), 0.5 * lod, "arcsec")

planet = optics.columns([5.0 * lod, 2.0 * lod], None, nodes, grid)  # a point
star = optics.columns([0.0, 0.0], 0.01 * lod, nodes, grid)  # a star with a diameter
sky = optics.uniform(np.array([1.0]), nodes, grid)  # light per steradian, everywhere
```

`columns` takes an `(x, y)` offset in arcsec, a stellar diameter in arcsec
(`None` for a point), wavelengths in nm and the output grid. The example uses
the center of `optics.band`. By default this is the package band (`MINLAM` to
`MAXLAM`) or its single wavelength. A node outside `optics.band` raises
`no table for wavelength node`.

`planet.data` is the share of the light that arrives on the pupil, per square arcsec.
`planet.status` marks samples that the package says nothing about, with the words of
`optixstuff.light`: a source beyond the last offset has no place, and an image that is
moved to its source has an end. `optics.apply` renders a map of light on the points of
`optics.lattice(grid)`, all at once.

## The package and its images

`open_yip` returns a `YIPPackage`. It reads the FITS headers and hashes the files, and
decodes an image array on first access. The read-only arrays keep the order, precision
and zeros of the files:

```python
from yippy import open_yip

package = open_yip("eac1_aavc_2d")
package.offaxis_psfs[0], package.offsets_xy_lod[0]
package.stellar_intensity, package.stellar_diameters_lod, package.sky_transmission
package.header.offaxis_psfs.pixel_grid()  # each of the three images has its own header
package.fits_header("offaxis_psfs")  # the cards and comments as they are
package.source.path, package.source.digest
```

A changed date on a file triggers a check of its content, and a replaced file needs a
fresh `open_yip`. `yippy.write_yip(destination, package)` copies the products. It also
accepts measured arrays with their grids or headers. A five-file write cannot
replace a sinc delivery. It raises `RuntimeError` if another writer holds the
folder lock. Copy a delivery to a new or empty folder.

Use `open_yip(path, filenames={"offaxis_psfs": "points.fits"})` to override a
native product filename. `yippy.writer.yip_header` builds FITS cards from a grid
and optical metadata. `yippy.testing.write_synthetic_yip` writes a test package
from supplied arrays.

`package.prepare()` returns an `ImageTable`, what an optic needs and no more, in
lambda/D on the package's own pixels:

```python
from yippy import open_yip

table = open_yip("eac1_aavc_2d").prepare()
table.points.image(5.0, 2.0).data  # a point at (5, 2) lambda/D
table.stars.image(0.01).data  # a centered star with a diameter of 0.01 lambda/D
table.sky.data, table.band, table.grid, table.header
```

Beyond the farthest offset, `table.points.image` reads the outer ring in the
same direction without marking the result. Check `table.points.in_source_domain(x, y)`
first. For a two-dimensional table the domain ends at the polygon enclosing the
offsets, which can lie inside that ring.

For a sinc delivery, `table.points` is a `DeliveryBackend`. Use `create_psf` for
an image, `create_psf_with_info` for a read with status or `create_psfs_with_info`
for a batch of paired x and y vectors. For either kind of table,
`table.read_point(x, y)` takes coordinates in lambda/D and returns an image,
a flag saying whether the source has a place, and the image bounds. A refused
read gives a zero image and a false flag.

`prepare()` refuses conflicting frames or pupil names and grids that undersample
the pupil cutoff. A `PUPIL_ID` card must be a nonempty string. Native point and stellar
images must share a pixel grid. Their band limits must agree and both must hold
point samples (`SAMPKIND`). The off-axis images must be square. Stellar images
need at least two increasing, nonnegative diameters. Each intensity must be zero
or a finite positive normal number in double precision.

Native offsets cannot vary along y alone. A radial table must lie on the x axis.
If it spans both signs of x, yippy warns and keeps only x >= 0. Images that
yippy mirrors must have the optical axis at the center of the stamp.

`yippy.lod_inscribed_to_circumscribed(separation_lod, frame, diameter_inscribed_m)`
converts offsets measured in lambda/D of the inscribed diameter.

## Between the offsets of a package

At a delivered offset the image is the delivered one. Between offsets yippy
moves the images around the source to it and mixes them. Where the light of a source
changes by more than a tenth from one image to the next, it covers the same share of
that change as the sky transmission map does on the way: along a ring of offsets from
angle to angle, and from ring to ring in the direction of the source. The shapes are
mixed with the same shares, each divided by its own light. A mask may thus cut in
farther along one axis than along the other, or on one side alone. Where the map does
not show the change of the light, a monotone curve through the totals of the images is
used. The map must cover the path and its change must agree in sign and within
a factor of two in magnitude with the change in light. A stop in the last focal
plane cuts the image. Within 0.5 lambda/D of its edge the reader can give
30 percent too much light inside and 80 percent too little outside. On a square
grid the nearest image on a ring may sample a different side of an asymmetric mask.

For an error of 1 percent in the light within 0.7 lambda/D of a source, deliver
offsets

- 0.1 lambda/D apart where a source keeps less than a quarter of its final light,
- 0.2 apart from there to 0.5 lambda/D beyond the place where it keeps 95 percent,
- 0.4 apart to 3 lambda/D, and 3 apart beyond,

which takes 23 to 29 offsets along one axis out to 30 lambda/D. A package on
rings needs an image every 30 degrees, and every 15 degrees within 1.6 lambda/D
if single pixels matter. A mask that differs between directions needs the same
distances along a ring as from ring to ring, wherever its light changes with the
angle. Images 30 degrees apart then leave errors of up to 5 percent in the light at
most places, and of 30 percent beside its farthest edge. These numbers come from
coronagraphs of second, fourth and sixth order with a closed form, and hold where a
source keeps over a tenth of its light. The sky map should be free of noise: a
scatter of 3 percent, as in the public packages, costs up to 1.5 percent of the
light, and up to 10 where a mask differs between directions, because the map cannot
be averaged over the circle.

## A package as an optic

`TableOptics` implements `optixstuff.optics.AbstractOptics`, the interface for
reading images from an optic. It requires an arcsec output grid and refuses an
added wavefront. Construction fails if no centered square of native points fits
inside the usable source region of a native table. For extended light, `lattice`
requires a spacing of at most 0.375 lambda/D at the shortest wavelength used
for sampling. When `apply` must sum individual images, as on a different lattice,
it accepts at most 4096 point reads. Each wavelength counts separately if the
image scale varies with wavelength.

To use another band, import `Band` from `optixstuff.spectral` and pass its limits
in nm, as in `optics = TableOptics(table, band=Band(700.0, 790.0))`.
`optics.with_band(Band(790.0, 870.0))` reuses the table for the next interval.

What its readings are worth, from coronagraphs with a closed form:

- **How wide a band may be.** The images of the public packages are averages over 10 percent
  of the wavelength, and an optic of them serves up to 12.5 percent: 700 to 790 nm, and not
  680 to 820. Take a wider band in parts, with a table and an instrument for each.
- **A band average** is the same image at every node. A planet whose flux changes by a
  factor of two over a 20 percent band is counted wrong by 1 percent at 3.2 lambda/D
  and by 3 percent at 1.75, and a spectrograph sees a false slope. The true light in
  the core at the blue and red edges is 1.09 and 0.90 of the average at 3.2 lambda/D,
  and 1.24 and 0.73 at 1.75.
- **One wavelength used over a band** is right for a mask whose size follows lambda/D.
  For a hard spot of fixed angular radius, 2.5 lambda/D, and 10 percent from the
  central wavelength, the light in the core is 2.1 (blue) and 0.38 (red) of the truth
  at 2.5 lambda/D, 1.16 and 0.69 at 3, and right from 4 outward. The starlight
  beyond 3 lambda/D is 0.4 to 4 (blue) and 0.5 to 0.8 (red) of the truth, by the place
  and the Lyot stop.
- **A star beside the axis** uses a centered star of equal mean square distance
  from the axis when its equivalent diameter is in range. Larger equivalent
  diameters can use a weighted mean of seven point images. In two public
  packages the mean leak of the centered model is 1.5 to 3.3 times that of
  the images at the first offsets.
- **A point nearer than 0.3 lambda/D to the axis** is bright in `eac1_aavc_2d` only at the
  edge of its image, 35 lambda/D out. Read between the samples, that light rings by up
  to 1e-8 per square lambda/D in the dark zone, where the file has 1e-12 to 1e-9. A
  star read from the centered stellar images avoids this ringing.
- **An even sky** uses the sky map averaged over angle for native offsets
  along one axis. For a native quadrant with a centered sky grid, yippy averages
  the four reflections, including the original. This cancels the part that
  changes sign through the center. In the public maps that part scatters by
  3 percent in patches of one lambda/D. The headers do not say how the maps
  were made. Other layouts and delivery backends use the map without symmetry
  averaging. All use a cubic spline.

## A package from an optic

`yippy.write_optics` is the other direction: it writes the five files from any
`optixstuff.optics.AbstractOptics`, a live propagation as well as a table.

```python notest
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph
from yippy import write_optics

band = Band(525.0, 575.0)
example = ToyCoronagraph(band, diameter_m=6.0, period_arcsec=0.25)
write_optics(
    "my_yip",
    example,
    band,
    reach_lod=8.0,       # farthest source, lambda/D of the center of the band
    star_arcsec=0.005,   # largest diameter of a star
)
```

Enable 64-bit JAX. The writer uses `columns`, `uniform` and `lattice`.
Give the circumscribed pupil diameter in meters as `diameter_m` if the optic
accepts any wavelength. `inscribed_diameter_m` defaults to the same diameter.
`obscured` is the fraction of the circumscribed disk that is blocked. If omitted,
the writer reads `optics.open_share`. It rejects a share above 1.05 and omits
`OBSCURED` if the share is unknown. `OPTDIG` covers the whole optic.

The writer requires `reach_lod >= 1`, `star_arcsec > 0` and `0 < error < 0.5`.
If the writer reports that the wavelengths are too few for the band, narrow
the band. Reduce the reach or stellar diameter if the optic cannot place a
source. Increase `error` if refining the offsets cannot meet the requested accuracy.

The offsets, pixels and diameters follow from `error` (default 0.02). For a point
the writer divides the largest error by the largest image peak. For a star it
uses the peak of that star's image. For the sky it measures the error in
transmission. It checks between the offsets with the reader itself,
reads the finished package back through `TableOptics`, and refuses if it is beyond
the error. The errors are bounds at the places that it checked; elsewhere the reader
was within them on the optics of the tests.

A live optic propagates each image at each wavelength. A smaller `reach_lod` or
a larger `error` can reduce the number of images. Each refinement round logs
the image count and worst error at INFO on `yippy.from_optics`. In a script
without logging handlers, use `import logging` and `logging.basicConfig(level=logging.INFO)`
before the write to see the messages.

- **Layout.** An optic that looks the same mirrored left to right and top to bottom
  gets a quadrant, any other a full table. One
  line of sources is used only where the reader reads it right off its axis, as for a
  clear pupil. The reader moves the images of a line and does not turn them, so a
  round coronagraph needs a quadrant too.
- **Band.** One image, the flat average over the band, at its center. `CHROMERR` says
  how far the edges of the band are from it at the same places in lambda/D.
- **Not in the format.** Images are per light on the entrance pupil. Mirror and filter
  losses, the mirror area and the throughput without mask are not in them. The
  wavefront is the optic's own.
- **In the header.** `WRITER`, `OPTDIG` (digest of the optic), `ERRBOUND`, `ERRSRC`,
  `ERRSTAR`, `ERRSKY`, `CHROMERR`, `REACH`, and `UNKNPIX`, the largest value of a
  pixel that the optic calls unknown.

## Throughput, contrast and export

The two exports measure the images of a `TableOptics`, or of any other optic:

```python notest
from yippy import open_yip
from yippy.export import export_ayo_csv, export_exosims
from yippy.table import TableOptics

table = TableOptics(open_yip("eac1_aavc_2d").prepare())
export_exosims(table, output_dir="exosims")
export_ayo_csv(table, "output.csv", ppf=30.0)
```

Both exports take `separations_lod` in lambda/D, `wavelength_nm` (default band
center), `aperture_radius_lod` (default 0.7) and `stellar_diameter_arcsec`
(default smallest delivered diameter for a table, zero otherwise).
`export_exosims` requires the open fraction of the pupil. For a table this
requires `OBSCURED` in `offax_psf.fits`. Set `name` for the system in `specs.json`
and `units` to `"LAMBDA/D"` (default) or `"arcsec"` for separations and the
corresponding squared units for aperture areas. Without explicit separations,
`export_ayo_csv` uses `separation_min_lod`, `separation_max_lod` and
`separation_step_lod` (0.125, 32 and 0.25 lambda/D).

At each separation the throughput is the light of a point at `(separation, 0)` inside a
circle of 0.7 lambda/D, the raw contrast is the light of a centered star inside that
circle, averaged over position angle, over the throughput, and the sky transmission is
the radial mean of the image of an even sky. The noise-floor column is the contrast over
`ppf`. A floor is applied only when `contrast_floor` asks for one.

For the counts of a whole telescope and detector inside a circle, at any place and with
a star's drift or a background, use `coronagraphoto.reduce_to_apertures`.

## Example data

A small set of reference YIPs ships as GitHub release assets on this repo
and can be fetched on demand. This is useful for tutorials, CI, and "I just
want to try it" exploration:

```python
from yippy import open_yip

package = open_yip("eac1_aavc_2d")  # Download and cache the catalog entry.
table = package.prepare()
```

The catalog includes reference YIPs from the Coronagraph Design Survey.
They include `eac1_aavc_2d` (the default coronagraph of
pyEDITH), `eac1_optimal_order_6_1d`, and `usort_offaxis_ovc` (an off-axis
vortex coronagraph design study). For production work or YIPs outside this set, manage your
own YIP paths and load them with `open_yip(path)`.

The `eac1_aavc_2d` design is Susan Redmond's EAC1 apodized vortex
coronagraph, described in D. P. Mawet et al., "Apodized vortex
coronagraph for the Habitable Worlds Observatory," Proc. SPIE **13627**
(2025), [doi:10.1117/12.3065779](https://doi.org/10.1117/12.3065779).
Cite the design alongside yippy when you publish results built on it.

See [`yippy.list_yips()`](https://yippy.readthedocs.io/en/latest/datasets.html)
for the available names and the
[datasets guide](https://yippy.readthedocs.io/en/latest/datasets.html)
for filtered queries and metadata inspection.

### Cache location (advanced)

By default, `fetch_yip` caches archives under
`pooch.os_cache("yippy")` -- the OS-conventional location provided by
[platformdirs](https://platformdirs.readthedocs.io) (e.g.
`~/Library/Caches/yippy` on macOS, `~/.cache/yippy` on Linux). To pin
the cache elsewhere:

```bash
# Persistent override -- pyEDITH and other consumers inherit this
export YIPPY_CACHE_DIR=~/Documents/YIPs
```

This example downloads a YIP into a user-configured shared cache directory.

```python notest
from yippy import fetch_yip

# Per-call override (wins over the env var)
yip_path = fetch_yip("eac1_aavc_2d", cache_path="/data/shared/yips")

# Introspect the resolved cache directory without triggering a fetch
from yippy import cache_dir

print(cache_dir())
```

## Sampled-intensity reader

See the [delivery format](https://yippy.readthedocs.io/en/latest/sinc-delivery.html)
for table requirements and the [sinchole guide](https://sinchole.readthedocs.io/en/latest/)
for interpolation, error estimates and examples.

For a directory with a `sinc-delivery-0.1` manifest, enable JAX x64 before
preparing the sampled-intensity reader.

```python notest
import jax
from yippy import open_yip
from yippy.table import TableOptics

jax.config.update("jax_enable_x64", True)
package = open_yip("delivery", product_id="mono-000")
optics = TableOptics(package.prepare(interpolation="sinc"))
```

`prepare()` defaults to `blend`, which rejects quadrant deliveries. Pass
`interpolation="sinc"` or `interpolation="auto"` for a quadrant. The optical
axis must be at the detector midpoint and independent images must confirm
the declared mirror symmetries. There is no fallback for a quadrant.
On a full signed grid, `auto` can use blend if, for example, the spacing is
too coarse for sinc or the memory budget is too small. The table records
the choice and reasons in `interpolation_info`.

For `sinc-delivery-0.1`, FITS `PIXSCALE` with an empty or absent comment uses
the schema unit, lambda0/D per pixel, and is compared numerically with the
manifest. Explicit lambda/D or lod units also use that frame; recognized arcsec,
mas, deg or rad units are converted before comparison. Nonempty unrecognized
comments raise. All declarations, referenced hashes and independent-image indices
are validated before precision or memory fallback decisions.
Missing physical information such as the illuminated pupil widths can give
`METADATA_MISSING`. Missing detector geometry or output units are errors.
`campaign_sampling_min_m` claims that the spacing works down to that wavelength
in meters across the campaign. The reader checks this separately from the plane
minimum, using double precision and wavelengths converted to nm. If the check
fails, supply a revised manifest with the campaign value set to `null`.

The reader of a delivery gives incident photon fractions per pixel. Integral samples
receive only their declared photon conversion; mean densities additionally receive the
pixel area. An optic needs point samples. Sinc output retains signed excursions. A
refused position has no place in the optic; the reader's own
`create_psf_with_info` returns NaN pixels with a refused status.

The table selects one monochromatic product and reads stellar and sky data
from the manifest's separate package, which must share the wavelength and the diameter
of the product's frame and may have pixels of its own.

`SincOptions` accepts `sinchole` domain and memory objects, plus an
optional prefilter `taps` count (5 to 10). By default `sinchole` selects its
7-tap prefilter for sampling ratios up to 0.64 and the raw kernel up to 0.76.
Prefilter tone-error estimates are not certified image-error bounds.
Domain overrides
can only restrict the declared served geometry. The default memory budget is computed from the actual
native cube size using the `sinchole` admission and 1024-output estimates, one-query
chunks and 256-pixel tiles. It excludes compiler workspace and caller-owned
arrays; larger batches need an explicit budget.

The `interpolation` selector accepts `blend` (default), `auto`, and `sinc`.
