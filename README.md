# avac 4.5
AVAC is an avalanche-dynamics model. It solves the Saint-Venant equations on a real topography, with a Coulomb or Voellmy friction law, using [Clawpack/GeoClaw](https://www.clawpack.org).

## Requirements
* Clawpack 5.14 or later (official version), see https://www.clawpack.org/installing.html
* a Fortran compiler (gfortran) and make
* Jupyter (Anaconda, Visual Studio Code, etc.) and a few Python packages. To list the missing ones:

```python
from module_avac import check_packages
check_packages()
```

## Getting started
Open `AVAC.ipynb` and run the cells in order. The notebook installs AVAC, prepares the data, runs the computation, plots the results, and exports them to QGIS.

Place your data in the folder `Topo`:
* a raster file (topography)
* a shapefile (position and limits of the starting areas)
* optionally, a shapefile with a line, for plotting cross-sections

The parameters are set at the beginning of the notebook. The messages and most figure captions can be in French or English.

AVAC is mainly designed to handle real-world topographies that are imported from the /Topo directory. You may be interested in creating artificial topographies. You have to set the Boolean real_world_topography to False in the following cell:

     real_world_topography = False

If you do so, you can use the script *maketopo.py* to create your own topography and modify the *qinit.f90* file to implement your own initial conditions. The boundary conditions can also be modified. See the [clawpack tutorial](http://en.ancey.ch/cours/doctorat/tutorial_clawpack.pdf) for further information.

## Documentation
* [doc/article_avac_en.pdf](doc/article_avac_en.pdf): how to use AVAC, description of all the parameters, equations, and history
* [doc/tutorial_module_avac.pdf](doc/tutorial_module_avac.pdf): Python functions of `module_avac.py`

## Caveat
The main problem is usually the compiler options. Check this line of the Makefile and change it if needed:

	FFLAGS ?= -O2 -fopenmp
	
In case you change the module contents, you can reload it without restarting the kernel:

	reload_avac()

	from module_avac import import_configuration_files, export_profile

AVAC is still under development.

## History of changes
Update 4 December 2026 (AVAC 4.5)
* avalanches come to a complete stop: friction is now included in the Riemann problem
* optional increase of friction when the snow is almost at rest
* topography, starting areas, and results are aligned exactly
* simpler check of the parameters, and updated documentation

Update from 18 Aug 2026 (Clemente Gotelli)
* an optional, heuristic correction of friction and gravity on steep slopes (off by default), and an optional effect of terrain curvature on friction
* conservation of mass, including with adaptive mesh refinement, which did not work properly before
* maximum depths and velocities recorded at each time step
* comparison of AVAC with analytical solutions

Update spring 2026 (AVAC 4.3)
* friction coefficients that vary with elevation
* cohesive Voellmy model

Update 30 Aug 2025
* change of qinit_module.f90
* change of AVAC.ipynb: inclusion of a profile for plotting cross-sections

## See also
* [AVAC4QGIS](https://github.com/cgotelli/AVAC-QGIS), a QGIS plugin based on AVAC, developed by Clemente Gotelli.
* [AVAC-Desktop](https://github.com/cgotelli/AVAC-Desktop), a standalone application for Windows based on AVAC and WAVE, developed by Clemente Gotelli.

## Acknowledgements
* Vincent Bain, [Toraval](https://www.toraval.fr), Héry sur Ugine, France for the Grass Interface and topographic files.
* Axel Giboulot, EPFL, for the changes to the WAVE codes ([TriftGeoClaw](https://github.com/giboul/TriftGeoClaw)).
* Clemente Gotelli, EPFL, for the changes to the AVAC code and the QGIS interface
* AI assistance: Claude (opus 5.5) for code optimisation and documentation.
