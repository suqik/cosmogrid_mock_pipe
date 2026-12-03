''' Generate FastPM BOSS-North + 2dFLenS-South galaxy/void mocks and KiDS-1000 shape mocks
for many cosmologies and HODs, all rotations at once.

Corrected logic (compared with the previous version of this script): voids are found
on the full survey-like galaxy sample (survey geometry + n(z), no KiDS cut), via
FastPMRunner.pipe_run_gen_mock_gal_void_allrots. Only galaxies and voids inside the
KiDS-1000 N+S mask are saved. Shapes are unchanged (pipe_run_gen_mock_shape_allrots).

For each cosmology: shapes (once per cosmology), then galaxies + voids for each HOD.
Outputs under --catalog-root:
    Shapes/cosmo_{icosmo:04d}_run_0000_kids1000_3tomos_allrots.fits
    Gals/cosmo_{icosmo:04d}_run0_HOD{ihod}_allrots_boss_2dflens_kids1000_fullvoid.fits
    Voids/cosmo_{icosmo:04d}_run0_HOD{ihod}_allrots_boss_2dflens_kids1000_fullvoid.fits
Each file has one extension per rotation, named ROT{irot} after the row of the
rotation-angle file, also when --rots picks a subset.

Every file is written as "<name>.partial" and renamed when complete (atomic on one
filesystem), so a consumer that waits for a file never reads a half-written one.
Existing outputs are skipped unless --overwrite is given.

MPI (as in fastpm_runs/run_mock_gal.py): rank 0 splits the cosmology list into
contiguous chunks and scatters them; each rank processes its own cosmologies.
A failed item is logged and skipped, and rank 0 prints a summary at the end.
It also runs without mpirun (one rank).

Examples:
    mpirun -n 16 python gen_boss_kids_all_in_one.py                      # all cosmologies, HODs, rotations
    mpirun -n 4 python gen_boss_kids_all_in_one.py --cosmos 0 1 2 3
    python gen_boss_kids_all_in_one.py --cosmos 0 --hods 0 --rots 1 8 --catalog-root /tmp/test
'''

import os
import sys
import json
import argparse
import datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import healpy as hp
from astropy.io import fits
from loguru import logger
from mpi4py import MPI

from handler import PipeConfig
from runner2 import FastPMRunner


REPO_DIR = "/Users/suqikuai777/Workspace/cosmogrid_mock_pipe"
WDIR = f"{REPO_DIR}/extras"
DEFAULT_CATALOG_ROOT = "/Users/suqikuai777/Dataspace/FastPM/MockCatalogs"
ROT_ANGLE_FNAME = f"{REPO_DIR}/sandbox/test_rot_angle_file.txt"
COSMO_HOD_FILE = f"{REPO_DIR}/fastpm_runs/cosmo_hod_pairs.json"
PARTIAL = ".partial"

GAL_FMT = "Gals/cosmo_{:04d}_run{:d}_HOD{:d}_allrots_boss_2dflens_kids1000_fullvoid.fits"
VOID_FMT = "Voids/cosmo_{:04d}_run{:d}_HOD{:d}_allrots_boss_2dflens_kids1000_fullvoid.fits"
SHAPE_FMT = "Shapes/cosmo_{:04d}_run_{:04d}_kids1000_3tomos_allrots.fits"


def parse_args(nhod_per_cosmo):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cosmos", type=int, nargs="+", default=None,
                        help="cosmology indices (default: every cosmology in cosmo_hod_pairs.json)")
    parser.add_argument("--hods", type=int, nargs="+", default=None,
                        help=f"HOD indices (default: 0..{nhod_per_cosmo - 1})")
    parser.add_argument("--rots", type=int, nargs="+", default=None,
                        help="rows of the rotation-angle file (default: all)")
    parser.add_argument("--catalog-root", default=DEFAULT_CATALOG_ROOT)
    parser.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    return parser.parse_args()


def divide_MPI_chunks(data, size):
    k, m = divmod(len(data), size)
    chunks = [data[i * k + min(i, m):(i + 1) * k + min(i + 1, m)] for i in range(size)]
    return chunks


def publish(partial_fname, final_fname, rots, nrot_all):
    ''' Give rotation extensions their true ROT{irot} names, then atomically rename. '''
    if list(rots) != list(range(nrot_all)):
        # The runner names extensions by position (ROT0, ROT1, ...); relabel by index.
        with fits.open(partial_fname, mode="update") as hdul:
            for i, irot in enumerate(rots):
                hdul[i + 1].name = f"ROT{irot}"
    os.replace(partial_fname, final_fname)
    logger.info(f"Rank {MPI.COMM_WORLD.Get_rank()}: saved {final_fname}")


if __name__ == "__main__":

    fastpm_config = PipeConfig(
        ### fixed siminfo
        Lbox = 1000.0,
        Npart = 1024,
        redshift = 0.3,
        ### HOD model params
        model = 2, # label of model name.
        model_params_names = ('logMcut', 'sigma_logM', 'logM1', 'k', 'alpha', 'fic'),
        nhod_per_cosmo = 10, # Number of varied HOD parameter values per cosmology
        Num_ptcl_requirement = 12,
        verbose = True,
        num_seeds = 1,
        init_seed = 33000, ## initial seed for generating galaxy catalog
        ngal_ref = 3.5e-4,
        z_space = False, ## RSD in box. Note if need RSD in survey-like, do not open this.

        ### HOD param sampling
        param_prior_low  = np.array([12.0, 0.1, 13, 0.00, 0.0]),
        param_prior_high = np.array([13.6, 0.6, 15.0, 10.0, 1.5]),

        ### lightcone redshift range
        zmin_lightcone = 0.2,
        zmax_lightcone = 0.4,
        ctr_lightcone = [0,0,0],
        rsd_lightcone = True,

        ### nofz
        nofz_method = "downsample", # can be `rank`, `downsample`, or `const`

        ### void
        rsd_void = True,
        dive_exec_path="/Users/suqikuai777/Workspace/DIVE/DIVE",

        ### shape
        sigma_e = 0.3,
        seed_SN_ini = 0,
        sigma_phz = 0.01,
        seed_Phz_ini = 26120,
        nrlzs_noise = 1
    )

    args = parse_args(fastpm_config.nhod_per_cosmo)

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    hods = args.hods if args.hods is not None else list(range(fastpm_config.nhod_per_cosmo))
    rot_angle_all = np.atleast_2d(np.loadtxt(ROT_ANGLE_FNAME))
    rots = args.rots if args.rots is not None else list(range(len(rot_angle_all)))
    rot_angle_lists = rot_angle_all[rots]
    root = Path(args.catalog_root)

    if rank == 0:
        with open(COSMO_HOD_FILE) as f:
            all_cosmos = sorted(int(k.split("_")[1]) for k in json.load(f))
        cosmos = args.cosmos if args.cosmos is not None else all_cosmos
        logger.info(f"{len(cosmos)} cosmologies ({cosmos[0]}..{cosmos[-1]}) over {size} rank(s); "
                    f"HODs: {hods}, rotations: {rots}")
        for sub in ("Gals", "Voids", "Shapes"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        chunks = divide_MPI_chunks(cosmos, size)
    else:
        chunks = None

    cosmos_local = comm.scatter(chunks, root=0)
    if len(cosmos_local) == 0:
        logger.info(f"Rank {rank}: no cosmology assigned")

    ### Foreground geometry & masks
    mask_boss_fdir = f"{WDIR}/masks/boss_geom/"
    mask_fnames_dict = {
        'boss_lowz_ngc': mask_boss_fdir + "mask_DR12v5_LOWZ_North.ply", # Note LOWZE2 and LOWZE3 need LOWZ for trimming
        'boss_lowze2_ngc': mask_boss_fdir + "mask_DR12v5_LOWZE2_North.ply",
        'boss_lowze3_ngc': mask_boss_fdir + "mask_DR12v5_LOWZE3_North.ply",
        'boss_veto': [
            mask_boss_fdir + "badfield_mask_postprocess_pixs8.ply",
            mask_boss_fdir + "badfield_mask_unphot_seeing_extinction_pixs8_dr12.ply",
            mask_boss_fdir + "allsky_bright_star_mask_pix.ply",
            mask_boss_fdir + "bright_object_mask_rykoff_pix.ply",
            mask_boss_fdir + "collision_priority_mask_dr12.ply",
            mask_boss_fdir + "centerpost_mask_dr12.ply"
        ],
        '2dflens_south': f"{WDIR}/masks/2dflens_geom/2dFLens_mask_weight_South.fits"
    }

    ### Foreground N of Z
    nz_fbase = f"{WDIR}/NOfZ/"
    nofz_fnames_dict = {
        'boss_lowz_ngc': nz_fbase + "boss_nofzs/nbar_DR12v5_LOWZ_North_om0p31_Pfkp10000.dat",
        'boss_lowze2_ngc': nz_fbase + "boss_nofzs/nbar_DR12v5_LOWZE2_North_om0p31_Pfkp10000.dat",
        'boss_lowze3_ngc': nz_fbase + "boss_nofzs/nbar_DR12v5_LOWZE3_North_om0p31_Pfkp10000.dat",
        '2dflens_south': nz_fbase + "2dflens_nofzs/nbar_2dFLens_south_data.dat"
    }

    survey_labels_dict = {
        'boss_lowz_ngc': 0,
        'boss_lowze2_ngc': 1,
        'boss_lowze3_ngc': 2,
        '2dflens_south': 3
    }

    cosmo_file = "/Users/suqikuai777/Dataspace/FastPM/cosmo_list.txt"

    halo_fmt = (
        "/Users/suqikuai777/Dataspace/FastPM/Cosmology/L1000_N1024_1000cosmo/"
        "cosmo{:d}/a_{:.4f}/rstar/out_0_wPID.list"
    )

    ### External (KiDS-1000) mask: galaxies and voids are saved only inside it
    external_map = (hp.read_map(f"{WDIR}/masks/kids1000_geom/mask_KiDS_North_1024.fits")
                    + hp.read_map(f"{WDIR}/masks/kids1000_geom/mask_KiDS_South_1024.fits"))

    ### Background (KiDS-1000) shapes
    mask_dirbase = f"{WDIR}/masks"
    nofz_dirbase = f"{WDIR}/NOfZ"

    back_mask_fnames_dict = {
        'kids1000_north': f'{mask_dirbase}/kids1000_geom/mask_KiDS_North_1024.fits',
        'kids1000_south': f'{mask_dirbase}/kids1000_geom/mask_KiDS_South_1024.fits',
    }
    back_survey_labels_dict = {
        'kids1000_north': 0,
        'kids1000_south': 1
    }
    back_nofz_ffmt = nofz_dirbase + "/kids1000_nofzs/K1000_NS_V1.0.0A_ugriZYJHKs_photoz_SG_mask_LF_svn_309c_2Dbins_v2_SOMcols_Fid_blindC_TOMO{}_Nz.asc"
    back_ngals_dict = {'tomo3': 1.85,
                       'tomo4': 1.26,
                       'tomo5': 1.31}
    tomo_labels_dict = {'tomo3': 3,
                        'tomo4': 4,
                        'tomo5': 5}
    back_nofz_fnames_dict = {'tomo3': back_nofz_ffmt.format(3),
                             'tomo4': back_nofz_ffmt.format(4),
                             'tomo5': back_nofz_ffmt.format(5)}

    shearmaps_fmt = "/Users/suqikuai777/Dataspace/FastPM/Maps/shearmaps/lognormal/cosmo{:04d}_maps.npz"

    fastpm_runner = FastPMRunner.build_gal_void_shape_runner(
        config=fastpm_config,
        fore_mask_fnames_dict=mask_fnames_dict,
        fore_nofz_fnames_dict=nofz_fnames_dict,
        fore_survey_labels_dict=survey_labels_dict,
        external_map=external_map,
        rot_angle_lists=rot_angle_lists,
        back_mask_fnames_dict=back_mask_fnames_dict,
        back_nofz_fnames_dict=back_nofz_fnames_dict,
        back_survey_labels_dict=back_survey_labels_dict,
        back_ngals_dict=back_ngals_dict,
        tomo_labels_dict=tomo_labels_dict
    )

    ### The runner writes to "<final>.partial"; publish() renames on completion.
    # DIVE scratch files: process id + MPI rank in the name, so concurrent jobs never collide
    tmp_dir = Path(__file__).resolve().parent
    tmp_tag = f"pid{os.getpid()}_rank{{}}"
    fastpm_runner.set_file_fmts(
        cosmo_file=cosmo_file,
        halo_fmt=halo_fmt,
        CH_param_fname=COSMO_HOD_FILE,
        gfmt=str(root / GAL_FMT) + PARTIAL,
        vfmt=str(root / VOID_FMT) + PARTIAL,
        smfmt=shearmaps_fmt,
        spfmt=str(root / SHAPE_FMT) + PARTIAL,
        dive_input_fmt=str(tmp_dir / f"tmp_dive_input_{tmp_tag}.tmp"),
        dive_output_fmt=str(tmp_dir / f"tmp_dive_output_{tmp_tag}.tmp"),
    )

    irlz = 0
    failed = []
    start = datetime.datetime.now()

    for icosmo in cosmos_local:

        logger.info(f"Rank {rank}: start processing cosmo_{icosmo:06d}")

        ### Shapes: once per cosmology
        shape_final = str(root / SHAPE_FMT.format(icosmo, irlz))
        if os.path.exists(shape_final) and not args.overwrite:
            logger.info(f"Rank {rank}: skip existing {shape_final}")
        else:
            try:
                fastpm_runner.pipe_run_gen_mock_shape_allrots(icosmo, irlz=irlz)
                publish(shape_final + PARTIAL, shape_final, rots, len(rot_angle_all))
            except Exception as err:
                logger.error(f"Rank {rank}: cosmo_{icosmo:06d} shapes failed: {err!r}")
                failed.append((icosmo, "shapes"))

        ### Galaxies + voids: voids found on the full survey sample
        for ihod in hods:
            gal_final = str(root / GAL_FMT.format(icosmo, irlz, ihod))
            void_final = str(root / VOID_FMT.format(icosmo, irlz, ihod))
            if os.path.exists(gal_final) and os.path.exists(void_final) and not args.overwrite:
                logger.info(f"Rank {rank}: skip existing {void_final}")
                continue
            try:
                fastpm_runner.pipe_run_gen_mock_gal_void_allrots(icosmo, irlz=irlz, ihod=ihod, rank=rank)
                publish(gal_final + PARTIAL, gal_final, rots, len(rot_angle_all))
                publish(void_final + PARTIAL, void_final, rots, len(rot_angle_all))
            except Exception as err:
                logger.error(f"Rank {rank}: cosmo_{icosmo:06d} HOD{ihod} failed: {err!r}")
                failed.append((icosmo, f"HOD{ihod}"))

        logger.info(f"Rank {rank}: cosmo_{icosmo:06d} done, elapsed {datetime.datetime.now() - start}")

    failed_all = comm.gather(failed, root=0)
    if rank == 0:
        failed_all = [item for sub in failed_all for item in sub]
        if failed_all:
            logger.error(f"{len(failed_all)} failed item(s): {failed_all}")
        else:
            logger.info("All items finished without error")
