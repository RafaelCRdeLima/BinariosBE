# Magnetic-field diagnostics in Be/X-ray pulsars

https://github.com/RafaelCRdeLima/BinariosBE

Code and derived data for the paper *Magnetic-field diagnostics in Be/X-ray pulsars: a consistency test
from torque reversals and propeller limits* (MNRAS, revised version of 2026 December). Everything in the paper
can be regenerated from this repository and the public data listed below: the spin-up measurements, the
calibration of the bolometric correction, the likelihood fits of the torque and their uncertainties, the
zero-torque luminosities, the Monte Carlo of the field estimates and of their ratio to the CRSF-based field, and
all figures and the machine-generated tables (Tables 2, 6, 7, 8, A1 and B1); Tables 1, 3, 4, 5 and 9 are written
by hand in the manuscript.

**Revised version.** The revision recalibrated the bolometric correction (`kbol_auditoria.py`), minimizes the
likelihood continuously over the additional-scatter parameters (`torque_ajuste.py`), refines the fits on fine
grids and separates their statistical and external uncertainties (`torque_refino.py`), and adds the new tables
and figures (`gera_novos_elementos.py`). The XMM-Newton timing atlas and the hierarchical model of the published
transition luminosities were part of the submitted version only; their code and products are kept here and are
rebuilt with `SUBMITTED=1` (see Running). The submitted version is commit `e841329`.

The code is in Python. Its comments and variable names are in Portuguese; the docstring at the top of each
script states what it does, what it reads and what it writes.

## Layout

| Path | Contents |
|---|---|
| `code/` | Analysis scripts (see the pipeline below). |
| `code/bexrb/` | XMM-Newton timing atlas (`atlas_obs.py`), orbital demodulation (`orbita.py`), orbital elements and source list (`fontes.py`). |
| `code/dados/literatura/` | Our compilation of published values: `luminosidades.csv` (luminosities of the accretion-column transitions; column `h1` says whether each value enters the clean sample and, if not, why) and `linhas_ciclotronicas.csv` (cyclotron-line measurements, used for the bolometric-correction calibration). Column `ref` gives the paper; full references are in the bibliography of the paper. |
| `code/dados/parametros_fontes.csv` | Adopted Gaia DR3 distances and cyclotron energies. |
| `code/dados/qualidade.json`, `mjd_obs.csv`, `nu_esperado.json` | Notes on individual XMM-Newton observations, their epochs, and the spin frequency expected from Fermi/GBM at each epoch. |
| `code/dados/reducao.json` | Reduction parameters of each XMM-Newton observation (see below). |
| `results/torque/` | Spin-up measurements (`pontos_*.csv`), global likelihood fits and profiles (`ajuste_global*.csv`, `perfil_*.npz`), zero-torque fits and their variants (`reversao*.csv`), bootstrap calibration of the reversal test (`reversao_bootstrap.json`), calibration of the bolometric correction (`kbol_auditado.csv`: every published broad-band flux with its MAXI flux, state of the source and K_bol; `kbol_faixas.json`: adopted ranges; `kbol_auditoria.txt`: summary). `kbol.csv` is the calibration of the submitted version (MAXI flux averaged over ±1 d), kept for comparison; `ajuste_B_prior_kbol.csv` is fit B with the K_bol prior on the coarse grid of `torque_ajuste.py` (the paper quotes the fine-grid values in `refino/prior_kbol.csv`). |
| `results/torque/refino/` | Fine-grid profiles (`perfil_fino_*.npz`), intervals and joint regions (`refino.csv`), refits with other values of the external parameters (`externos.csv`), fit B with the K_bol prior (`prior_kbol.csv`), summary (`resumo.txt`). |
| `results/sintese/` | Propeller fields (`campos_propeller.csv`), Monte Carlo of the field estimates and of the ratio D (`indice.json`); from the submitted version: transitions in units of the critical luminosity (`transicoes_h1.csv`), hierarchical model and its calibration (`h1_*.json`), luminosity of each XMM-Newton observation (`atlas_ell.csv`). |
| `results/atlas/` | (Submitted version.) XMM-Newton timing atlas: one JSON and the folded profiles per observation (`obs/`), catalogue, Fourier harmonics, pulsed fraction by energy, detections and upper limits (`correcoes.json`). |
| `run_all.sh` | Runs the whole pipeline. |
| `output/` | Written by `run_all.sh`: the tables (`tables/`) and figures (`figures/`) of the paper (not in the repository). |

## Third-party data (not included)

The repository does not redistribute data from other projects. `python code/baixar_dados.py` downloads them
into `code/dados/` with the file names the code expects:

- **Fermi/GBM Accreting Pulsars Program** (Malacaria et al. 2020, ApJ 896, 90): pulse-frequency histories
  of 4U 0115+63, V 0332+53, 1A 0535+262 and Swift J0243.6+6124, from
  `https://gammaray.nsstc.nasa.gov/gbm/science/pulsars/lightcurves/<source>.fits.gz`. The frequencies are
  barycentred and corrected for the binary orbit by the GBM team.
- **MAXI/GSC** (Matsuoka et al. 2009, PASJ 61, 999): daily light curves in 2-20 keV and its sub-bands of the
  five accreting pulsars and of the Crab, from `http://maxi.riken.jp/star_data/<J...>/<J...>_g_lc_1day_all.dat`
  (provided by RIKEN, JAXA and the MAXI team).
- **XMM-Newton** EPIC-pn observations, public in the XMM-Newton Science Archive. The ObsIDs are listed in
  `results/atlas/catalogo_obs.csv` and in Table A2 of the paper. They were reduced with SAS 22.1.0 as described
  in Appendix A of the paper: `cifbuild`, `odfingest` and `epproc`; soft-proton flares screened with
  `tabgtigen` on the single-event light curve above 10 keV; events with FLAG = 0 and PATTERN <= 4
  (`evselect`); barycentric correction with `barycen`; responses from `rmfgen` and `arfgen`; and, for the
  observations without a Fermi/GBM frequency, a period search with `efsearch` (HEASoft 6.36).
  The reduced products are not included; the atlas products derived from them are in `results/atlas/`, and
  the next section describes what is needed to rebuild the atlas.
- **Literature values** in `code/dados/literatura/`, `code/dados/parametros_fontes.csv` and the orbital
  elements in `code/bexrb/fontes.py` are taken from the papers cited in each entry (Gaia DR3 distances as
  tabulated by Reig 2026; orbits from the Fermi/GBM pages and the papers cited in Table A1). The critical
  luminosity of Mushtukov et al. (2015) was digitized from their fig. 6; the points are in `code/sintese.py`.

The paper used the GBM and MAXI files as of 2026 October 27. Both grow with time, and MAXI revises its most
recent days, so a later download differs from that version. `MJD_MAX` in `code/torque.py` cuts all GBM and
MAXI data at MJD 61330.5 (the last GBM detection used is at MJD 61316.5), and `CRAB_MAXI` fixes the Crab rate
that normalizes all MAXI fluxes to the median used in the paper; with both, a later download gives the same
spin-up points unless the archives reprocess older data. `baixar_dados.py` reports whether each downloaded
file is identical to the one used in the paper.

## Rebuilding the XMM-Newton atlas

`code/rodar_atlas.py <root> <output>` reads, for each observation, the folder `<root>/<source>/<ObsID>/`,
with the source folder names of `code/bexrb/fontes.py` (`pasta`), and the following EPIC-pn products, where
`sNNN` is the exposure (e.g. `s003`):

| File | Contents | SAS task |
|---|---|---|
| `epn_sNNN_clean_bary.fits` | Calibrated events with FLAG = 0, PATTERN <= 4, PI 150-15000, within the flare GTI, barycentred; keeps the `STDGTInn` and `GTI0xx` extensions | `epproc`, `tabgtigen`, `evselect`, `barycen` |
| `epn_sNNN_bary_source.fits` | The same events within the source region, with the same GTI extensions (the atlas reads the GTIs from this file) | `evselect` |
| `epn_sNNN_src_spec.fits`, `epn_sNNN_bkg_spec.fits` | Source and background spectra, with `BACKSCAL` and `EXPOSURE` | `evselect`, `backscale` |
| `epn_sNNN_src.arf` | Ancillary response of the source region | `arfgen` |

`code/dados/reducao.json` gives, for each ObsID, the parameters used to make these products and that the atlas
needs: the exposure (`exposicao`); the flare screening (`gti`: the background light-curve selection
`(#XMMEA_EP) && (PI>10000&&PI<12000) && (PATTERN==0)` in 100 s bins, the `tabgtigen` threshold in counts/s,
and the `evselect` expressions of the clean and source events); the source and background regions
(`regiao_fonte`, `regiao_fundo`, in detector units of 0.05 arcsec; the atlas re-extracts piled-up imaging
observations as an annulus inside `regiao_fonte`, and timing-mode observations around the RAWX peak); the
pile-up assessment with `epatplot` (`pileup`); the position used by `barycen` and its ephemeris
(`baricentro`); and the period from the epoch-folding search (`periodo_inicial`), which is the centre of the
pulsation search for the observations without a Fermi/GBM frequency. With these products and this file,
`rodar_atlas.py` reproduces `results/atlas/`; on a different CPU the numbers can differ in the last digits
(relative differences of order 1e-14), which leaves Table A2 and Figs A1-A2 unchanged.

## Running

    pip install -r requirements.txt
    python code/baixar_dados.py
    PY=python3 ./run_all.sh

`run_all.sh` rewrites `results/` and writes the tables and figures of the paper to `output/`. The whole run takes
about 35 min on one core of a desktop CPU: most of the time goes into the three sets of likelihood grids of
`torque_ajuste.py` (about 17 min), the bootstrap of `reversao.py` (about 9 min) and the Monte Carlo of `indice.py`
(about 5 min); `NBOOT_REV` reduces the number of bootstrap simulations for a quick check, which changes only the
bootstrap p values. The data are cut at MJD 61330.5 (`torque.MJD_MAX`), so files downloaded later give the same
products. A full run with the package versions of `requirements.txt` reproduced every file of `results/torque/` and
`results/sintese/` used by the revised paper byte for byte, and the tables and figures of the paper exactly. With `SUBMITTED=1` the script also rebuilds the products
of the submitted version that the revised paper no longer uses: the XMM-Newton atlas (from the reduced products
if `XMM_PRODUCTS` is set; previous section) and the hierarchical model of the transition luminosities, which
takes about an hour on 12 cores (`NBOOT_H1` reduces its simulations).

The products were made with Python 3.12 and the package versions in `requirements.txt`; the bootstrap
simulations of the hierarchical model and the atlas (submitted version) ran with Python 3.11, numpy 2.4.6,
scipy 1.17.1 and astropy 8.0.2.

## Pipeline and where each result comes from

Section, table and figure numbers refer to the revised paper.

| Step | Script | Products | In the paper |
|---|---|---|---|
| Spin-up measurements | `torque.py` | `torque/pontos_*.csv` | Section 2.3, Table 2, Fig. 1 |
| Propeller fields | `sintese.py` | `sintese/campos_propeller.csv` | Sections 3.3, 4.4 |
| Global torque fits | `torque_ajuste.py` | `torque/ajuste_global*.csv`, `perfil_*.npz` | Sections 3.5, 4.1, Table 6, Fig. 3, Fig. 4 (lower panels), Appendix A |
| Zero-torque luminosity | `reversao.py` | `torque/reversao*.csv`, `reversao_bootstrap.json` | Sections 3.6, 4.2, Table A1, Appendix A |
| Bolometric correction | `kbol_auditoria.py` | `torque/kbol_auditado.csv`, `kbol_faixas.json`, `kbol_auditoria.txt` | Section 2.5, Fig. 2, Table B1 |
| Fine grids, joint regions, external parameters, K_bol prior | `torque_refino.py` | `torque/refino/` | Sections 3.5, 3.7, 4.1, Tables 6-7, Fig. 4 |
| Field estimates and ratio D | `indice.py` | `sintese/indice.json` | Sections 4.3-4.5, 5.1, 5.4, Table 8, Fig. 6 |
| Tables | `tabelas_paper.py` | `output/tables/tab_index.tex`, `tab_leq.tex` | Tables 8, A1 |
| Tables and figures new in the revision | `gera_novos_elementos.py` | `output/tables/tab_coverage.tex`, `tab_torque.tex`, `tab_fitB.tex`, `tab_kbol.tex`; `output/figures/fig_coverage.pdf`, `fig_kbol.pdf`, `fig_contours.pdf`, `fig_consistency.pdf` | Tables 2, 6, 7, B1; Figs 1, 2, 4, 5 |
| Figures | `figuras_paper.py` | `output/figures/fig_torque.pdf`, `fig_D.pdf` | Figs 3, 6 |

Submitted version only (rebuilt with `SUBMITTED=1`): the XMM-Newton atlas (`rodar_atlas.py`, `bexrb/atlas_obs.py`,
`atlas_correcoes.py`, `atlas_tentativas_mc.py`; `atlas/`), the transition compilation (`sintese.py`;
`sintese/transicoes_h1.csv`) and its hierarchical model (`h1_*.py`; `sintese/h1_*.json`), and the tables and
figures made from them (`tab_h1`, `tab_loso`, `tab_xmm`, `tab_orb`, `fig_ell`, `fig_profiles`, `fig_harmonics`) and
`tab_torque_submetido.tex`, the torque table of the submitted version.

All simulations use fixed seeds, set in each script (`indice.py`, `reversao.py`, `kbol_auditoria.py`,
`h1_calibracao.py`, `h1_poder.py`, `h1_lrt_perfil.py`, `h1_robustez.py`, `atlas_tentativas_mc.py`; the atlas uses
the ObsID); `torque_refino.py` draws no random numbers.
Each simulation draws its own seed from them, so the results do not depend on the number of processes.

## License

MIT; see `LICENSE`.
