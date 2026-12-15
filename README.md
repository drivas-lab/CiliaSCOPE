# CiliaSCOPE

CiliaSCOPE is a napari plugin for 2D immunofluorescence microscopy. It runs a
segmentation model on your images, lets you correct the masks by hand, measures
every object, and compares the measurements across conditions. Cilia and nuclei
are the first application. Measurement profiles specify the quantities to export.

## Getting started

This source distribution includes no trained weights or desktop installers.
You can draw masks by hand, measure annotated samples and compare groups.
For model predictions, train or register a compatible model. See the
[annotation guide](ANNOTATING.md) for the workflow.

## Install from source

Use a tagged checkout for a versioned installation. An untagged Git
repository has no release version to report. The source archive carries
a version for builds outside Git. For the full Workbench, install both
`annotator` and `analysis` as shown below. The `napari` extra alone
omits the Cellpose-SAM and analysis dependencies.

The files under `scripts/install/` are desktop packaging templates.
Use the Python installation steps below to run this source distribution.

Needs Python 3.12. CiliaSCOPE installs with pip from a copy of this
repository. Every dependency comes from PyPI, except the Qt library napari
draws with, which comes from conda-forge, and a CUDA build of PyTorch on
Windows, which comes from PyTorch's own package index.

Make the environment and its Qt library, then install the PyTorch build for
your computer's GPU before CiliaSCOPE, so pip keeps that build when it
installs CiliaSCOPE's dependencies. On Windows, PyPI's default torch is
CPU-only and cannot use an NVIDIA GPU; for one:

```bash
conda create -n ciliascope python=3.12
conda activate ciliascope
conda install -c conda-forge pyside6
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Pick a lower `cuXXX` tag from
[pytorch.org](https://pytorch.org/get-started/locally/) if the driver is older;
the same page gives the command for other systems. Apple Silicon needs no
extra step. Extract the source archive and open a terminal in the folder
containing `pyproject.toml`. With the same environment active, run

```bash
python -m pip install ".[annotator,analysis]"
```

A GPU computer that only trains from the command line needs only pip (a
Python 3.12 virtual environment, the PyTorch build above, then
`python -m pip install .`). The conda step installs the Qt library the
napari plugin needs.

nnU-Net is the public `nnunetv2` 2.8.0 release from PyPI, pinned exactly, and
training refuses any other build. An environment that already holds another
nnU-Net 2.8.0 build keeps it through `pip install`, because pip counts a
locally versioned build as 2.8.0; replace it with
`python -m pip install --force-reinstall --no-deps nnunetv2==2.8.0`.

The `annotator` extra installs napari and the prediction runtimes. The
`analysis` extra installs the tools for comparing groups. Training needs no
extra: nnU-Net, which trains the cilium model, is a base dependency, and the
Cellpose-SAM nucleus fine-tune comes with `annotator`. Training runs on an
NVIDIA GPU (CUDA) or an Apple GPU, never on the CPU; no training run on an
Apple GPU has been checked yet, and CiliaSCOPE says so before one starts.
Models are folders, not Python packages. CiliaSCOPE finds them under
`~/.ciliascope/models/<role>/` (or the folder `CILIASCOPE_MODEL_ROOT` names),
under a source checkout's `models/external_frozen/<role>/`, and through the
`ciliascope.model_artifacts` entry point a third-party package can register.
Run `ciliascope-register-model --help` for model registration options.

### Launch the Workbench

In the environment where you installed CiliaSCOPE, run

```bash
napari -w ciliascope "CiliaSCOPE Workbench"
```

Choose **Draw masks by hand** on the **Masks** tab to start without
trained weights. To update a source installation, repeat the pip install
from the new source folder.


## What the dock does

The dock's numbered steps run Load images → Find objects → Masks → Measure;
Compare groups sits beside them.

- **Load images**: open a folder of TIFFs and check each channel's stain,
  the pixel size and the slide metadata. An image always opens: stains and
  a pixel size read from the files are used as read, each shown with where
  it came from, and a channel the tool cannot name waits for its stain in
  its own row.
- **Find objects**: run available segmentation methods on one image or a
  whole folder.
- **Masks**: draw, edit, merge, split, and delete cilia and nuclei; link cilia
  to parent nuclei and basal bodies; save a checkpoint; finalize a sample
  package; export finalized samples as a zip.
- **Measure**: measure one image or the whole folder against a measurement
  profile. Writes per-cilium, per-nucleus, intensity-profile, and per-field
  CSV tables.
- **Compare groups**: opens in its own window. Add measurement run folders, give each
  image a group and a replicate, and analyze. Cilium length, percent
  ciliation, and nucleus morphology are tested across replicates. Independent
  groups use Welch's t for two groups and a Welch omnibus with Bonferroni
  contrasts for more. When each replicate is one experiment that ran every
  group, ticking matched replicates compares the groups within experiments:
  paired t tests with Bonferroni contrasts, and for three or more groups a
  randomized-block F.
  Everything else is shown descriptively with the reason. Results render as
  SuperPlots. Export writes a PNG panel, per-measurement CSV tables, and a
  project YAML that reproduces them.
- **Corpus** and **Train**: assemble annotated packages into a training corpus,
  then train a new cilium model or fine-tune the cilium or nucleus model on
  this computer's GPU. `ciliascope train` does the same from the command line,
  on this computer or on another one from a job file it writes.
- **Settings**: workspace folder, annotator identity, filename patterns,
  updates, and bug-report bundles.

## Existing data and analysis records

CiliaML was the name of CiliaSCOPE through version 0.2.15. The application
protects those older files from writes.

Compare groups and the analysis bridge can use measurement results without
a validation ledger. A recipe marked `validated_reported` requires its own
supporting evidence. The application checks that evidence before accepting
the recipe. The distribution includes no such recipes or evidence records.

## Command line

The command line and the dock share the measurement, analysis and training
code. The `ciliascope` commands print YAML results on stdout and coded errors
on stderr.

```bash
ciliascope capabilities
ciliascope measure list-profiles
ciliascope measure run --profile PROFILE.yaml --output measurements sample-package
ciliascope compare run --project study.ciliascope-compare.yaml --output comparison
```

Replace `PROFILE.yaml` with a path from `list-profiles` and `sample-package`
with a finalized package. For a profile without a minimum nucleus diameter,
supply `--minimum-nucleus-diameter-um` when nuclei are present.

Training starts from finalized sample packages: annotate in the Masks tab,
finalize, and export. Then check the packages, write a job over their folder,
and run it:

```bash
ciliascope train readiness --kind cilium-nnunet --package <package> ... --role nucleus=dapi --role cilium=arl13b
ciliascope train write-job <packages> --out job.yaml --kind cilium-nnunet --start scratch --epochs Quick --evaluation held-out
ciliascope train run job.yaml                # train the job and install its model
ciliascope train resume <run-folder>         # continue a stopped run
```

A job file names its packages relative to itself and names no device, so the
folder holding the job and its packages can be copied to another computer and
run there.

`ciliascope batch plan`, `batch predict`, and `batch run` use the stains a
built-in filename convention reads from the file names as read, and record
them as `inferred`. When a lab's channel order differs from the convention's,
`--channel-stain C02=smo` corrects the stain one channel's files read, for
every folder of the run; the corrected channel's stain is recorded as
`user_confirmed`, and the other channels of the same field keep `inferred`.
A stain named this way stands over the one the run folder's channel record
gives that channel, and a stain recorded for one image alone stands over
both. Naming a channel that no file of the run reads a stain for is refused.
`batch measure` reads the stains already stored in packages.

[CAPABILITIES.rst](CAPABILITIES.rst) describes the fields returned by
`ciliascope capabilities`.

## In a notebook

A pixel centre has integer coordinates in `(row, column)` order. The centre
of a pixel in the first row is half a pixel from the physical image edge.
At 0.2 µm per pixel this gives 0.1 µm.

```python
from ciliascope.numerics.nucleus.geometry import distance_to_image_edge_um

distance_um = distance_to_image_edge_um(
    (0.0, 5.0), image_rows=10, image_cols=12, pixel_size_um=0.2
)
print(distance_um)  # 0.1
```

## Citation

Cite the version used for the analysis. Run `ciliascope capabilities` and
read `engine_version` to identify it. See [CITATION.cff](CITATION.cff).

## License

The source code is distributed under the [MIT license](LICENSE).
The bundled font has its [own license](src/ciliascope/analysis/plots/fonts/LICENSE-fonts.txt).
