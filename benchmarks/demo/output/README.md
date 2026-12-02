# Local demo output

The demo runner creates `figures/` and saves its comparison SVG there. Use
`reports/` for locally generated reports and PDFs.

Git ignores generated files in this directory. Keep raw model output and
checkpoints, including `.h5` and `.hdf5` files, on local storage. Do not commit
them or upload them to GitHub Actions as artifacts.

Underworld3 may cache its mesh in the ignored `.meshes/` directory in the
working directory.
