# A Python Package for Stellar Photometry

[![Powered by Astropy Badge](http://img.shields.io/badge/powered%20by-AstroPy-orange.svg?style=flat)](http://www.astropy.org)
[![GitHub Workflow badge](https://github.com/feder-observatory/stellarphot/workflows/Test/badge.svg?branch=main)](https://github.com/feder-observatory/stellarphot/actions?query=workflow%3ATest)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/feder-observatory/stellarphot/main.svg)](https://results.pre-commit.ci/latest/github/feder-observatory/stellarphot/main)
[![codecov](https://codecov.io/gh/feder-observatory/stellarphot/graph/badge.svg?token=uVrdNencSQ)](https://codecov.io/gh/feder-observatory/stellarphot)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.10679636.svg)](https://doi.org/10.5281/zenodo.10679636)

Stellarphot is a Python package to allow you to turn reduced astronomical images of point sources (e.g. stars) into
useful photometry, with a focus on variable star and exoplanet transit observations.  Specifically:

- If you have reduced astronomical images as FITS files but haven't obtained photometry yet, `stellarphot` can perform aperture photometry on your images.
- If you already have aperture photometry for a field, `stellarphot` can
  - choose comparison stars based on a catalog (e.g. APASS DR9),
  - calculate relative flux (like [AstroImageJ](https://www.astro.louisville.edu/software/astroimagej/)),
  - calculate calibrated magnitudes by transforming to a catalog (e.g. APASS DR9), and/or
  - calculate calibrated magnitudes with a user-provided set of comparison stars (as is done in AAVSO submissions).
  - export ensemble photometry results in the AAVSO Extended File Format for direct upload to WebObs.
- If you are working with exoplanet transit observations, `stellarphot` can turns the photometry into exoplanet transit light curves (see installation notes below).

## Installation

`stellarphot` requires Python 3.11 or later. You can install `stellarphot` using `uv`, `pixi`, `pip` or `conda`.  These tools access one of two package repositories, conda-forge or PyPI.

- `uv` and `pip` use the PyPI package repository which currently has the following version of *stellarphot*:
  [![PyPI version](https://img.shields.io/pypi/v/stellarphot.svg)](https://pypi.org/project/stellarphot/)
- `pixi` and `conda` use the conda-forge package repository (although `pixi` can use PyPI instead) which currently has the following version of *stellarphot*:
  [![Conda-forge version](https://img.shields.io/conda/vn/conda-forge/stellarphot.svg)](https://anaconda.org/conda-forge/stellarphot)

Both `pixi` and `uv` work on a model where you create a working directory for your project and install the packages into that working directory.  This is a good way to keep your work organized and avoid conflicts with other Python packages you may have installed. You can examine the documentation for [`uv`](https://uv.readthedocs.io/en/latest/) or [`pixi`](https://pixi.readthedocs.io/en/latest/) for details on how to use those tools.

`conda` and `pip` work on a model where you install the packages into your existing Python environment. This allows you to get started quickly, but you may run into conflicts with other packages you have installed.

### Available extras

`stellarphot`'s dependencies are grouped into options so you can install only what you need:

| Option | Adds |
|---|---|
| *(none, base install)* | The headless/scriptable engine (data structures, photometry, catalog access). Does **not** include the Jupyter/widget GUI. |
| `gui` | The Jupyter notebook/widget interface. |
| `exoplanet` | Exoplanet transit light-curve fitting (`pytransit`). |
| `all` | Everything above. |

**Note**: Only the full (`all`) install is available from conda-forge, via `conda` or `pixi`'s conda-forge mode (see the `all` row below for both `pixi` commands). Partial installs (`gui` or `exoplanet` alone) require PyPI, via `pixi --pypi`, `uv`, or `pip`.

### Environmental Setup

`uv` and `pixi` first need a project directory to install into (replace `project_dir_name` with a name of your choice):

```
uv init project_dir_name && cd project_dir_name    # uv
pixi init project_dir_name && cd project_dir_name  # pixi
```

`conda` and `pip` install directly into your current Python environment, so no setup step is needed.

### Installation commands

| Option | `uv` | `pixi` | `conda` | `pip` |
|---|---|---|---|---|
| base | `uv add stellarphot` | `pixi add --pypi stellarphot` | — | `pip install stellarphot` |
| `gui` | `uv add "stellarphot[gui]"` | `pixi add --pypi "stellarphot[gui]"` | — | `pip install "stellarphot[gui]"` |
| `exoplanet` | `uv add "stellarphot[exoplanet]"` | `pixi add --pypi "stellarphot[exoplanet]"` | — | `pip install "stellarphot[exoplanet]"` |
| `all` | `uv add "stellarphot[all]"` | `pixi add stellarphot` (conda-forge)<br>`pixi add --pypi "stellarphot[all]"` (PyPI) | `conda install -c conda-forge stellarphot` | `pip install "stellarphot[all]"` |

## Getting started with stellarphot

1. Start Jupyterlab from the command line: `jupyter lab` (or `uv run jupyter lab` or `pixi run jupyter lab` if you installed with `uv` or `pixi`).
2. Once JupyterLab opens in your web browser, open the Launcher (see Figure below)
3. Click on the notebook you want (see figure below) and follow the instructions in the notebook.
Output files and the settings used to generate them will show up in the file browser

<img width="833" alt="stellarphot-screenshot" src="https://github.com/feder-observatory/stellarphot/blob/bd5e08dca6e390239663bf4d4db797d84abf603c/docs/_static/launcher.png">

## Questions?

Feel free to contact @mwcraig or @JuanCab with your questions about using `stellarphot`.

## Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="http://mwcraig.github.io"><img src="https://avatars.githubusercontent.com/u/1147167?v=4&size=100" width="100px" height="100px" alt="Matt Craig"/><br /><sub><b>Matt Craig</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3Amwcraig" title="Bug reports">🐛</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=mwcraig" title="Code">💻</a> <a href="#design-mwcraig" title="Design">🎨</a> <a href="#ideas-mwcraig" title="Ideas, Planning, & Feedback">🤔</a> <a href="#maintenance-mwcraig" title="Maintenance">🚧</a> <a href="#mentoring-mwcraig" title="Mentoring">🧑‍🏫</a> <a href="#research-mwcraig" title="Research">🔬</a> <a href="https://github.com/feder-observatory/stellarphot/pulls?q=is%3Apr+reviewed-by%3Amwcraig" title="Reviewed Pull Requests">👀</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=mwcraig" title="Tests">⚠️</a> <a href="#tutorial-mwcraig" title="Tutorials">✅</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://web.mnstate.edu/cabanela/"><img src="https://avatars.githubusercontent.com/u/1940512?v=4&size=100" width="100px" height="100px" alt="Juan Cabanela"/><br /><sub><b>Juan Cabanela</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3AJuanCab" title="Bug reports">🐛</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=JuanCab" title="Code">💻</a> <a href="#design-JuanCab" title="Design">🎨</a> <a href="#ideas-JuanCab" title="Ideas, Planning, & Feedback">🤔</a> <a href="#maintenance-JuanCab" title="Maintenance">🚧</a> <a href="https://github.com/feder-observatory/stellarphot/pulls?q=is%3Apr+reviewed-by%3AJuanCab" title="Reviewed Pull Requests">👀</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=JuanCab" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/madelyn914"><img src="https://avatars.githubusercontent.com/u/56169991?v=4&size=100" width="100px" height="100px" alt="madelyn914"/><br /><sub><b>madelyn914</b></sub></a><br /><a href="#ideas-madelyn914" title="Ideas, Planning, & Feedback">🤔</a> <a href="#userTesting-madelyn914" title="User Testing">📓</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=madelyn914" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AbigaleMoen"><img src="https://avatars.githubusercontent.com/u/112969124?v=4&size=100" width="100px" height="100px" alt="Abby"/><br /><sub><b>Abby</b></sub></a><br /><a href="#userTesting-AbigaleMoen" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/MDeRung2021"><img src="https://avatars.githubusercontent.com/u/90003875?v=4&size=100" width="100px" height="100px" alt="MDeRung2021"/><br /><sub><b>MDeRung2021</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3AMDeRung2021" title="Bug reports">🐛</a> <a href="#userTesting-MDeRung2021" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Tanner728"><img src="https://avatars.githubusercontent.com/u/90003838?v=4&size=100" width="100px" height="100px" alt="Tanner Weyer"/><br /><sub><b>Tanner Weyer</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=Tanner728" title="Code">💻</a> <a href="https://github.com/feder-observatory/stellarphot/pulls?q=is%3Apr+reviewed-by%3ATanner728" title="Reviewed Pull Requests">👀</a> <a href="#userTesting-Tanner728" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/WatsonEmily11"><img src="https://avatars.githubusercontent.com/u/99451181?v=4&size=100" width="100px" height="100px" alt="Emily Watson"/><br /><sub><b>Emily Watson</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3AWatsonEmily11" title="Bug reports">🐛</a> <a href="#userTesting-WatsonEmily11" title="User Testing">📓</a> <a href="https://github.com/feder-observatory/stellarphot/commits?author=WatsonEmily11" title="Code">💻</a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Mamizou"><img src="https://avatars.githubusercontent.com/u/35544119?v=4&size=100" width="100px" height="100px" alt="Adam Kline"/><br /><sub><b>Adam Kline</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=Mamizou" title="Code">💻</a> <a href="#userTesting-Mamizou" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Sondanaa"><img src="https://avatars.githubusercontent.com/u/9082828?v=4&size=100" width="100px" height="100px" alt="Elias Holte"/><br /><sub><b>Elias Holte</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=Sondanaa" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://www.linkedin.com/in/pllim/"><img src="https://avatars.githubusercontent.com/u/2090236?v=4&size=100" width="100px" height="100px" alt="P. L. Lim"/><br /><sub><b>P. L. Lim</b></sub></a><br /><a href="#maintenance-pllim" title="Maintenance">🚧</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/clkotnik"><img src="https://avatars.githubusercontent.com/u/26798912?v=4&size=100" width="100px" height="100px" alt="clkotnik"/><br /><sub><b>clkotnik</b></sub></a><br /><a href="#ideas-clkotnik" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/meyerpa"><img src="https://avatars.githubusercontent.com/u/14203298?v=4&size=100" width="100px" height="100px" alt="Paige Meyer"/><br /><sub><b>Paige Meyer</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=meyerpa" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/stottsco"><img src="https://avatars.githubusercontent.com/u/14881940?v=4&size=100" width="100px" height="100px" alt="stottsco"/><br /><sub><b>stottsco</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=stottsco" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/isobelsnellenberger"><img src="https://avatars.githubusercontent.com/u/36014334?v=4&size=100" width="100px" height="100px" alt="Isobel Snellenberger"/><br /><sub><b>Isobel Snellenberger</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=isobelsnellenberger" title="Code">💻</a> <a href="#userTesting-isobelsnellenberger" title="User Testing">📓</a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="http://stefannelson.github.io"><img src="https://avatars.githubusercontent.com/u/9082855?v=4&size=100" width="100px" height="100px" alt="Stefan Nelson"/><br /><sub><b>Stefan Nelson</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=stefannelson" title="Code">💻</a> <a href="#userTesting-stefannelson" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/walkerna22"><img src="https://avatars.githubusercontent.com/u/4551626?v=4&size=100" width="100px" height="100px" alt="Nathan Walker"/><br /><sub><b>Nathan Walker</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=walkerna22" title="Code">💻</a> <a href="#userTesting-walkerna22" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/janeglanzer"><img src="https://avatars.githubusercontent.com/u/21367441?v=4&size=100" width="100px" height="100px" alt="Jane Glanzer"/><br /><sub><b>Jane Glanzer</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=janeglanzer" title="Code">💻</a> <a href="#userTesting-janeglanzer" title="User Testing">📓</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aneugart"><img src="https://avatars.githubusercontent.com/u/91359376?v=4&size=100" width="100px" height="100px" alt="aneugart"/><br /><sub><b>aneugart</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=aneugart" title="Code">💻</a> <a href="#infra-aneugart" title="Infrastructure (Hosting, Build-Tools, etc)">🚇</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://anuragpaul602-netizen.github.io/"><img src="https://avatars.githubusercontent.com/u/231525521?v=4&size=100" width="100px" height="100px" alt="Anurag Paul"/><br /><sub><b>Anurag Paul</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=anuragpaul602-netizen" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="http://jessemichelsen.com/"><img src="https://avatars.githubusercontent.com/u/913779?v=4&size=100" width="100px" height="100px" alt="Jesse Michelsen"/><br /><sub><b>Jesse Michelsen</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=jmichelsen" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/camxx44"><img src="https://avatars.githubusercontent.com/u/238358132?v=4&size=100" width="100px" height="100px" alt="Camilla Bonini"/><br /><sub><b>Camilla Bonini</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=camxx44" title="Code">💻</a></td>
    </tr><br />
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/melanieclarke"><img src="https://avatars.githubusercontent.com/u/2838388?v=4&size=100" width="100px" height="100px" alt="Melanie Clarke"/><br /><sub><b>Melanie Clarke</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3Amelanieclarke" title="Bug reports">🐛</a> <a href="#ideas-melanieclarke" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/gunner4565"><img src="https://avatars.githubusercontent.com/u/222142874?v=4&size=100" width="100px" height="100px" alt="gunner4565"/><br /><sub><b>gunner4565</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/issues?q=author%3Agunner4565" title="Bug reports">🐛</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ACBlock"><img src="https://avatars.githubusercontent.com/u/19144783?v=4&size=100" width="100px" height="100px" alt="Andrew Block"/><br /><sub><b>Andrew Block</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=ACBlock" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aadlander"><img src="https://avatars.githubusercontent.com/u/10949453?v=4&size=100" width="100px" height="100px" alt="Erin Aadland"/><br /><sub><b>Erin Aadland</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=aadlander" title="Code">💻</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://nobody-fullstack.codeberg.page/"><img src="https://avatars.githubusercontent.com/u/189031655?v=4&size=100" width="100px" height="100px" alt="Nobody Nobody"/><br /><sub><b>Nobody Nobody</b></sub></a><br /><a href="https://github.com/feder-observatory/stellarphot/commits?author=nobody-fullstack" title="Code">💻</a></td>
    </tr>
  </tbody>
  <tfoot>
    <tr>
      <td align="center" size="13px" colspan="7">
        <img src="https://raw.githubusercontent.com/all-contributors/all-contributors-cli/1b8533af435da9854653492b1327a23a4dbd0a10/assets/logo-small.svg">
          <a href="https://all-contributors.js.org/docs/en/bot/usage">Add your contributions</a>
        </img>
      </td>
    </tr>
  </tfoot>
</table>



<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->


## License

This project is Copyright (c) 2019-2026 The Stellarphot Team and licensed under the terms of the BSD 3-Clause license. This package is based upon the [Astropy package template](https://github.com/astropy/package-template) which is licensed under the BSD 3-clause license.
