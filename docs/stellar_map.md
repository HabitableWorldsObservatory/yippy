# The Stellar Intensity Map

A YIP stores the light of the occulted star in `stellar_intens.fits`: one map per
tabulated stellar diameter, on a square grid of cells (0.25 lambda0/D in the
public packages). This page states what each stored value is, how yippy puts
the map on a detector grid, and how accurate that read is.

## What a stored value is

The format paper fixes the normalization: the values "are equal to the stellar
count rate in a given pixel divided by the total stellar count rate entering the
coronagraph", so that without a coronagraph the map sums to one, and "all maps
must be at least Nyquist sampled" (Stark and Krist 2019, *Standardized
Coronagraph Parameters for Input into Yield Calculations*). It does not say how
the value of one pixel is computed.

The code that writes the public packages settles that. In the `cds_pipeline`
repository (`cds_pipeline/yield_data_package.py`, `make_stellar_diameter_maps`)
each map is the intensity of a Fraunhofer propagation evaluated at the cell
centers, multiplied by the cell area:

```text
img = compute_image_with_stellar_diameter(design, stellar_diameter, **sampling)
images.append(img['output_field'] * grid.weights)
```

A stored value is therefore a **point sample of the intensity at the cell
center, times the cell area**: a midpoint estimate of the cell integral, not the
integral itself. The files carry no `SAMPKIND` keyword, and yippy decodes an
absent one as `"point"`: `table.stars.image(diameter_lod)` returns the samples
as a density per square lambda/D.

The two definitions agree on totals and disagree per pixel. The intensity is
band-limited, so the sum of the samples times the cell area equals the integral
of the intensity. A single cell integral, however, is the sample smoothed by the
cell; on the public AAVC map the stored sample differs from it by about 2
percent at the median and 13 percent at the 95th percentile of the dark-hole
pixels.

### Band limit

An intensity formed through a pupil of diameter D has no spatial frequency above
D/lambda cycles per radian. The producer averages wavelengths from 0.95 to 1.05
lambda0 on one lambda0/D grid, so the cutoff of a stored map is 1/0.95 cycles
per lambda0/D, the cutoff of its bluest wavelength. The table samples at 4 per
lambda0/D, so its Nyquist frequency is 2 cycles per lambda0/D and the map is
sampled about twice as finely as it needs to be.

## How yippy reads the map

Use a package whose diameter samples bracket your star in lambda/D. Between two
diameters the light of a pixel follows a cubic spline through its logarithm over the
logarithm of the diameter, which holds a leak that grows as a power of the diameter, or a
monotone cubic where a sample is zero.

For diameter `d` and distance `p` from the axis, both in lambda/D, `TableOptics`
uses the centered diameter `s = sqrt(d^2 + 8 p^2)`. It marks the image as unknown
if `s` is below the smallest delivered diameter. Above the largest diameter it
uses seven point images if the nearest edge of the disk is at or beyond the
first nonzero offset. The center has weight 1/4 and each of six surrounding
points has weight 1/8. A disk that comes closer in this case gives an unknown
image. For native point reads the whole disk must fit inside the source domain.

`TableOptics.columns` samples the intensity at the points of the grid that it is given:
on the grid of a detector, at finer points if the detector asks for them, and the
detector integrates over its pixels. The curve between the samples is the interpolating
cubic spline with the not-a-knot end condition. The choice follows from the map:

- A band-limited (sinc) reconstruction is exact for a table that holds the whole
  image, and it is what the off-axis PSFs use. The stellar map, however, ends
  inside a bright field about seven decades above the dark hole, and the sinc
  tails of that cut ring through the hole and below its floor.
- Linear interpolation is positive but smooths: its pixel integral at the table
  pitch is a 1/8, 3/4, 1/8 filter along each axis, which moves dark-hole pixels
  by several percent.
- The cubic spline reproduces cubic polynomials exactly and uses only the table
  at its edge. Its coefficients depend on every sample, with a weight that falls
  by a factor of about 0.268 per cell.

The spline has negative lobes: it may fall below zero at the central null of the largest
stars, at pitches finer than the table. A sample whose spline reaches over the edge of
the table is marked as unknown: two cells inside the table are the boundary.

## Limits

- There is no truth for a real map. Rebuilding the odd samples from the even
  ones (a table at half the sampling) errs by about 5 percent per pixel with the
  spline, 10 with the Keys cubic and 16 with linear.
- On random speckles with the band limit of a stored map the spline errs by about 0.15
  percent of a pixel at the median, and 2.4 at the 95th percentile, between speckles. At
  a straight hard edge it overshoots by up to 11 percent of the step.
- Within six cells of the table edge a pixel depends on the end condition of the
  spline: changing it moves a pixel by up to 7 percent 2 to 3 cells from the
  edge at a pitch of 0.125 lambda/D, and by 0.1 percent at most beyond 8 cells.
  The edge of the public table is at 32 lambda/D, in the bright field outside
  the working angles.
- Because the spline has no finite reach, it is not for maps with zero-filled
  masks: zeroing the public map beyond a straight mask edge moves the spline
  read by 0.4 percent at the median 2 to 3 cells from the edge, 0.1 percent at 3 to 4
  cells and 0.02 percent at 4 to 6 cells, and by up to 5 percent in the faintest pixels.
- A rotated or sheared grid is read with a local cubic kernel in place of the spline.
