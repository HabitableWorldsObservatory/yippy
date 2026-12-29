# Welcome to yippy Documentation

`yippy` is a package designed to read a "Yield Input Package" (YIP) in Python and generate the off-axis PSFs, stellar intensity maps, and sky transmission maps.

## Quick Links

```{toctree}
:maxdepth: 2
:caption: Getting Started
examples/Basics.ipynb
guide.md
datasets.md
```

```{toctree}
:maxdepth: 2
:caption: YIP Internals
examples/RadiallySymmetric.ipynb
examples/QuarterSymmetric.ipynb
examples/SkyTrans.ipynb
```

```{toctree}
:maxdepth: 2
:caption: Sinc reads
sinc-delivery.md
Interpolation guide <https://sinchole.readthedocs.io/en/latest/>
```

```{toctree}
:maxdepth: 2
:caption: Reference
stellar_map.md
```

```{toctree}
:maxdepth: 1
:caption: Development
develop/_changelog.md
```

## In short

`TableOptics(open_yip(path).prepare())` is an optic: ask it for the image of a point or a
star with `columns`, of an even sky with `uniform`, and of a map of light with `apply`,
on any grid in arcsec. `open_yip(path).prepare()` alone gives the images in lambda/D on
the pixels of the package. `yippy.write_optics` writes a package from an optic, and
`yippy.export` writes the files of EXOSIMS and AYO.
