Geosimux __VERSION__ for __OS__
================================

This folder holds the complete Geosimux repository (code, cases, configs, data, docs).

Option 1, native install (recommended)
--------------------------------------
Needs only an internet connection: everything goes into this folder.

    bash install.sh
    ./geosimux-run geosimux-check-env --strict
    ./geosimux-run bash cases/porous_viscoplastic_cylinder/runs/01_smoke.sh

`./geosimux-run` without arguments opens a shell with Geosimux ready. To uninstall, delete
this folder.

Option 2, Docker
----------------
With Docker installed:

    ./geosimux-docker geosimux-check-env --strict
    ./geosimux-docker                    (opens a shell in the image)

Start with README.md and cases/README.md. Licence: MIT (LICENSE).
