import json
import os
import numpy as np
from astropy.io import fits
from astropy.table import Table
from scipy.spatial.transform import Rotation as R

from handler import *

class BaseRunner:
    def __init__(
            self, 
            config=None,  # pipeline configure file
            ### used by generating foregrounds
            fore_mask_fnames_dict=None, fore_nofz_fnames_dict=None,
            fore_survey_labels_dict=None, 
            external_map=None,
            ### used by generating backgrounds
            back_mask_fnames_dict=None, back_nofz_fnames_dict=None, 
            back_survey_labels_dict=None, back_ngals_dict=None, 
            tomo_labels_dict=None,
            runner_type=None # which type of runner, could be "hod", "gal", "void", "shape"
        ):

        self.config = config
        self.fore_mask_fnames_dict = fore_mask_fnames_dict
        self.fore_nofz_fnames_dict = fore_nofz_fnames_dict
        self.fore_survey_labels_dict = fore_survey_labels_dict
        self.external_map = external_map
        self.back_mask_fnames_dict = back_mask_fnames_dict
        self.back_nofz_fnames_dict = back_nofz_fnames_dict
        self.back_survey_labels_dict = back_survey_labels_dict
        self.back_ngals_dict = back_ngals_dict
        self.tomo_labels_dict = tomo_labels_dict
        self.runner_type = runner_type
        self.hod_populator = None
        self.survey_generator = None
        self.void_finder = None
        self.shear_assigner = None
        self._initialize_runner(runner_type)

    @classmethod
    def build_hod_runner(
            cls, config=None):
        return cls(
            config=config, runner_type="hod",
        )

    @classmethod
    def build_gal_runner(
            cls, config=None,
            fore_mask_fnames_dict=None, fore_nofz_fnames_dict=None,
            fore_survey_labels_dict=None, external_map=None):
        return cls(
            config=config,
            fore_mask_fnames_dict=fore_mask_fnames_dict,
            fore_nofz_fnames_dict=fore_nofz_fnames_dict,
            fore_survey_labels_dict=fore_survey_labels_dict,
            external_map=external_map,
            runner_type="gal",
        )

    @classmethod
    def build_void_runner(
            cls, config=None,
            fore_mask_fnames_dict=None, fore_nofz_fnames_dict=None,
            fore_survey_labels_dict=None, external_map=None):
        return cls(
            config=config,
            fore_mask_fnames_dict=fore_mask_fnames_dict,
            fore_nofz_fnames_dict=fore_nofz_fnames_dict,
            fore_survey_labels_dict=fore_survey_labels_dict,
            external_map=external_map,
            runner_type="void",
        )

    @classmethod
    def build_shape_runner(
            cls, config=None,
            back_mask_fnames_dict=None, back_nofz_fnames_dict=None,
            back_survey_labels_dict=None, back_ngals_dict=None,
            tomo_labels_dict=None):
        return cls(
            config=config,
            back_mask_fnames_dict=back_mask_fnames_dict,
            back_nofz_fnames_dict=back_nofz_fnames_dict,
            back_survey_labels_dict=back_survey_labels_dict,
            back_ngals_dict=back_ngals_dict,
            tomo_labels_dict=tomo_labels_dict,
            runner_type="shape",
        )
    
    @classmethod
    def build_gal_shape_runner(
            cls, config=None,
            fore_mask_fnames_dict=None, fore_nofz_fnames_dict=None,
            fore_survey_labels_dict=None, external_map=None,
            back_mask_fnames_dict=None, back_nofz_fnames_dict=None,
            back_survey_labels_dict=None, back_ngals_dict=None,
            tomo_labels_dict=None):
        return cls(
            config=config,
            fore_mask_fnames_dict=fore_mask_fnames_dict,
            fore_nofz_fnames_dict=fore_nofz_fnames_dict,
            fore_survey_labels_dict=fore_survey_labels_dict,
            external_map=external_map,
            back_mask_fnames_dict=back_mask_fnames_dict,
            back_nofz_fnames_dict=back_nofz_fnames_dict,
            back_survey_labels_dict=back_survey_labels_dict,
            back_ngals_dict=back_ngals_dict,
            tomo_labels_dict=tomo_labels_dict,
            runner_type=["gal", "void", "shape"],
        )

    @classmethod
    def build_gal_void_shape_runner(
            cls, config=None,
            fore_mask_fnames_dict=None, fore_nofz_fnames_dict=None,
            fore_survey_labels_dict=None, external_map=None,
            back_mask_fnames_dict=None, back_nofz_fnames_dict=None,
            back_survey_labels_dict=None, back_ngals_dict=None,
            tomo_labels_dict=None):
        return cls(
            config=config,
            fore_mask_fnames_dict=fore_mask_fnames_dict,
            fore_nofz_fnames_dict=fore_nofz_fnames_dict,
            fore_survey_labels_dict=fore_survey_labels_dict,
            external_map=external_map,
            back_mask_fnames_dict=back_mask_fnames_dict,
            back_nofz_fnames_dict=back_nofz_fnames_dict,
            back_survey_labels_dict=back_survey_labels_dict,
            back_ngals_dict=back_ngals_dict,
            tomo_labels_dict=tomo_labels_dict,
            runner_type=["gal", "void", "shape"],
        )

    def _initialize_hod_components(self):
        if self.hod_populator is not None:
            return
        self.hod_populator = HODPopulator(config=self.config)
        self.hod_params_alive = None

    def _initialize_survey_generator(self):
        if self.survey_generator is not None:
            return
        fore_masks = self._prepare_fore_masks(self.fore_mask_fnames_dict)
        fore_nofzs = self._prepare_fore_nofzs(self.fore_nofz_fnames_dict)
        self.survey_generator = SurveyGenerator(
            config=self.config, masks=fore_masks, nofzs=fore_nofzs
        )

    def _initialize_void_finder(self):
        if self.void_finder is not None:
            return
        self.void_finder = VoidFinder(config=self.config)

    def _initialize_shear_assigner(self):
        if self.shear_assigner is not None:
            return
        back_masks = self._prepare_back_masks(self.back_mask_fnames_dict)
        back_nofzs = self._prepare_back_nofzs(self.back_nofz_fnames_dict)
        self.shear_assigner = ShearAssigner(
            config=self.config, masks=back_masks, nofzs=back_nofzs
        )

    def _initialize_runner(self, runner_type):
        if not isinstance(runner_type, list):
            runner_type = [runner_type]

        for itype in runner_type:
            if itype == "hod":
                self._initialize_hod_components()
                
            if itype == "gal":
                self._initialize_hod_components()
                self._initialize_survey_generator()
                self.rot_angle_lists = None
                
            if itype == "void":
                self._initialize_survey_generator()
                self._initialize_void_finder()
                self.rot_angle_list = None
                
            if itype == "shape":
                self._initialize_shear_assigner()
                self.rot_angle_lists = None
            
        return
    
    def _get_hod_seed_offset(self, icosmo, irlz, ihod):
        NRLZS_PER_COSMO=self.config.nrlzs_per_cosmo
        NHOD_PER_COSMO=self.config.nhod_per_cosmo
        offset = icosmo * NRLZS_PER_COSMO * NHOD_PER_COSMO + irlz * NHOD_PER_COSMO + ihod
        return offset

    def _get_pool_seed_offset(self, icosmo):
        return icosmo

    def _get_shape_seed(self, icosmo, irlz):
        ''' Reconstruct a per-catalog real seed from an initial seed. '''
        NRLZS = self.config.nrlzs_noise
        NTOMO = len(self.tomo_labels_dict)
        offset = icosmo * NRLZS * NTOMO + irlz * NTOMO
        return offset
    
    def _make_hod_param_dict(self, hod_param:np.ndarray):
        model_param_names = self.config.model_params_names
        hod_param_dict = dict(zip(model_param_names, hod_param))
        return hod_param_dict

    def _gsample_dict_to_array(self, dict_of_gsamples:dict):
        gcat_key = list(dict_of_gsamples.keys())[0]
        gsample_arr = dict_of_gsamples[gcat_key]
        return gsample_arr

    def _prepare_fore_masks(self, fore_mask_fnames_dict:dict):
        masks = {}
        survey_part_names = list(fore_mask_fnames_dict.keys())
        survey_part_names.remove("boss_veto")

        HAVE_BOSS = False
        for isurvey_name in survey_part_names:
            if "boss" in isurvey_name:
                HAVE_BOSS = True

                assert len(fore_mask_fnames_dict['boss_veto']) != 0, "Must provide boss mask file list"
                if 'lowze2_ngc' in isurvey_name or 'lowze3_ngc' in isurvey_name:
                    assert 'boss_lowz_ngc' in survey_part_names, "Must provide LOWZ NGC geometry for trimming E2 and E3!"
                if 'lowze2_sgc' in isurvey_name or 'lowze3_sgc' in isurvey_name:
                    assert 'boss_lowz_sgc' in survey_part_names, "Must provide LOWZ SGC geometry for trimming E2 and E3!"
                
                masks['boss_geom'] = {}
                masks['boss_masks'] = []
            if "2dflens" in isurvey_name:
                masks['2dflens_geom'] = {}
            
        print("Load foreground mask files.", flush=True)

        if HAVE_BOSS:
            ### obervational masks
            for mask_file in fore_mask_fnames_dict['boss_veto']:
                masks['boss_masks'].append(pymangle.Mangle(mask_file))
        ### survey geometry
        for ipart_name in survey_part_names:
            if "boss" in ipart_name:
                masks['boss_geom'][ipart_name] = pymangle.Mangle(fore_mask_fnames_dict[ipart_name])
            if "2dflens" in ipart_name:
                masks['2dflens_geom'][ipart_name] = loadFitsMaps(fore_mask_fnames_dict[ipart_name])

        return masks
    
    def _prepare_fore_nofzs(self, fore_nofz_fnames_dict:dict):
        nofz_info = {}
        survey_part_names = fore_nofz_fnames_dict.keys()

        print("Load foreground n(z) files.", flush=True)

        for ipart_name in survey_part_names:
            if "boss" in ipart_name:
                nofz = np.loadtxt(fore_nofz_fnames_dict[ipart_name], usecols=(1,2,3,5)) # zmin, zmax, nz, shell_vol
            if "2dflens" in ipart_name:
                nofz = np.loadtxt(fore_nofz_fnames_dict[ipart_name], usecols=(1,2,3,4)) # zmin, zmax, nz, shell_vol
            nofz_info = make_nofz_info(nofz_info, ipart_name, np.append(nofz[:,0], nofz[-1,1]), nofz[:,3], nofz[:,2])

        ### FIXME: it seems that BOSS CMASS data has a different number density than that given in nofz
        if 'boss_cmass_ngc' in nofz_info.keys():
            nofz_info['boss_cmass_ngc']['nz_ref'] *= 0.93 
        if 'boss_cmass_sgc' in nofz_info.keys():
            nofz_info['boss_cmass_sgc']['nz_ref'] *= 0.93

        return nofz_info
    
    def _prepare_back_masks(self, mask_fnames):
        masks = {}
        for survey_name, mask_fname in mask_fnames.items():
            # if survey_name in {"KiDS1000-North", "KiDS1000-South"}:
            if survey_name.lower() in {"kids1000_north", "kids1000_south"}:
                # ### FIXME: For test, KiDS-North mask was downloaded from kids-sbi repository
                # ### https://github.com/mwiet/kids_sbi . However, I cannot read the binary type
                # ### file, which may consider some effects depending on position. So I just read
                # ### the mask as a float64 array and convert it to boolean
                with fits.open(mask_fname) as hdus:
                    mask = np.array(hdus[1].data["VALUE"]).flatten()
                mask = np.where(mask > 0, 1, 0)
            elif survey_name.lower() in {
                    "boss_cmass_ngc", "boss_lowz_ngc",
                    "boss_lowze2_ngc", "boss_lowze3_ngc"}:
                mask = pymangle.Mangle(mask_fname)
            elif survey_name.lower() == "fullsky":
                nside = 1024
                mask = np.ones(12*nside*nside)
            else:
                raise ValueError(
                    f"Unsupported background survey mask: {survey_name}"
                )
            masks[survey_name] = mask
        return masks
    
    def _get_back_ngal_tot(self):
        ngal_tot = 0.0
        for ingal in self.back_ngals_dict.values():
            ngal_tot += ingal

        return ngal_tot
    
    def _get_back_area_tot(self, back_masks):
        Area = 0.0
        RADIAN2DEG = 180.0 / np.pi
        for imask in back_masks:
            if isinstance(imask, np.ndarray) and hp.isnpixok(len(imask)):
                nside = hp.npix2nside(len(imask))
                Area += (imask > 0).sum() * hp.nside2pixarea(nside) * RADIAN2DEG**2 # deg^2
            elif isinstance(imask, pymangle.Mangle):
                Area += (imask.areas * imask.weights).sum() # deg^2
            else:
                NotImplementedError
        
        return Area
    
    def _prepare_back_nofzs(self, back_nofz_fnames_dict:dict):
        nofzs = {}

        print("Load background nofz files.", flush=True)

        for tomo_name, nofz_fname in back_nofz_fnames_dict.items():
            tmp = np.loadtxt(nofz_fname)
            nofzs[tomo_name] = make_nofz(tmp[:,0], tmp[:,1])

        return nofzs
    
    def _pick_gen_mock_func(self, survey_name):
        match survey_name:
            case "boss_lowz_ngc":
                gen_func = self.survey_generator.gen_boss_like
            case "boss_lowze2_ngc":
                gen_func = self.survey_generator.gen_boss_like_trim
            case "boss_lowze3_ngc":
                gen_func = self.survey_generator.gen_boss_like_trim
            case "boss_cmass_ngc":
                gen_func = self.survey_generator.gen_boss_like
            case "boss_lowz_sgc":
                gen_func = self.survey_generator.gen_boss_like
            case "boss_lowze2_sgc":
                gen_func = self.survey_generator.gen_boss_like_trim
            case "boss_lowze3_sgc":
                gen_func = self.survey_generator.gen_boss_like_trim
            case "boss_cmass_sgc":
                gen_func = self.survey_generator.gen_boss_like
            case "2dflens_south":
                gen_func = self.survey_generator.gen_2dflens_like

        return gen_func
    
    def _read_fits(self, fname):
        cat = Table.read(fname)
        return cat
    
    def _save_fits(self, fname, array_struc):
        array_tb = Table(array_struc)
        array_tb.write(fname, overwrite=True)
        return
    
    def _read_fits_multi_array(self, fname, key=None, idx=0):
        if key == None:
            key = "TABLE"
        
        hdu = fits.open(fname)
        return hdu[f"{key}{idx}"].data
    
    def _save_fits_multi_array(self, fname, array_list, key=None):
        if key == None:
            key = "TABLE"
        hdus = [fits.PrimaryHDU()]
        assert isinstance(array_list, list)
        for i, arr in enumerate(array_list):
            hdus.append(fits.BinTableHDU(data=arr, name=f"{key}{i}"))

        fits.HDUList(hdus).writeto(fname, overwrite=True)
        return
    
    def _read_json(self, fname):
        with open(fname, "r") as f:
            content = json.load(f)
        return content

    def _save_json(self, fname, content):
        with open(fname, "w+") as f:
            json.dump(content, f)
        return
    
    def _read_ascii(self, fname):
        content = np.loadtxt(fname)
        return content

    def _write_ascii(self, fname, content):
        np.savetxt(fname, content)
        return
    
    # >>> =============     APIs needs to be specifid     ============= <<<
    
    
    def get_cosmo_fname(self, icosmo, irlz, **kwargs):
        pass
    
    def get_halo_fname(self, icosmo, irlz, **kwargs):
        pass

    def get_cosmo_instance(self, icosmo, irlz, **kwargs):
        pass

    def get_hod_params(self, icosmo, ihod, **kwargs):
        pass

    def get_rot_angles(self, irot, **kwargs):
        pass

    def load_hod_halocat(self, icosmo, irlz, **kwargs):
        pass

    def load_shear_maps(self, icosmo, irlz, **kwargs):
        pass

    # >>> ============================================================== <<<
    
    # >>> =================     Single run routines     ================ <<<

    def sample_hod_params(self, hod_halocat, seed_offset):

        hod_params_alive = self.hod_populator.find_hod_params(
            hod_halocat,
            seed_offset=seed_offset,
        )
        
        return hod_params_alive

    def gen_mock_gal(self, cosmo:ccl.Cosmology, hod_halocat, indx, ihod_param:np.ndarray, 
                     irot_ang=None, return_box=False, mask_tbm=None):
        ''' Generate mock catalog pipeline '''
        # >>> =========   1. Input a hod_halocat   =========== <<<
        
        # >>> =========   2. Populate galaxies via HOD   =========== <<<
        OmegaM = cosmo.omega_x(a=1.0, species='matter')
        ihod_param_dict = self._make_hod_param_dict(ihod_param)
        # indx = self._get_hod_seed_offset(icosmo, irlz, ihod)
        dict_of_gsamples = self.hod_populator.populate_galaxies(hod_halocat, ihod_param_dict, indx=indx, OmegaM=OmegaM)
        gsample_arr = self._gsample_dict_to_array(dict_of_gsamples)
        gal_pos, gal_vel, gal_type, host_halo_mvir = (
            self.hod_populator.get_galaxy_features(
                gsample_arr,
                features=[
                    "pos",
                    "vel",
                    "gal_type",
                    "host_halo_mvir",
                ],
            )
        )

        # >>> =========   3. Box to lightcone and apply survey geometry & n(z)   =========== <<<
        galcone_fullsky = self.survey_generator.box_to_lightcone(
            cosmo,
            gal_pos=gal_pos,
            gal_adj_props={
                'gal_vel': gal_vel,
                'gal_type': gal_type,
                'host_halo_mvir': host_halo_mvir,
            },
        )

        if irot_ang is not None:
            galcone_fullsky = self.survey_generator.rotate_catalog(galcone_fullsky, rot_degrees=irot_ang, inv=True)

        galcone_survey = []
        for isurvey_name, isurvey_label in self.fore_survey_labels_dict.items():

            print(f"\nMaking {isurvey_name}-like galaxy mock")

            gen_func = self._pick_gen_mock_func(isurvey_name)
            galcone_curr = gen_func(galcone_fullsky, isurvey_name, isurvey_label)
            galcone_survey.append(galcone_curr)

        galcone_survey = np.concatenate(galcone_survey)

        if mask_tbm is not None:
            galcone_survey = self.survey_generator.match_external_healpix(galcone_survey, external_map=mask_tbm)
        
        if return_box:
            return np.c_[gal_pos, gal_vel, gal_type, host_halo_mvir], galcone_survey

        return galcone_survey

    def gen_mock_gal_allrots(self, cosmo:ccl.Cosmology, hod_halocat, indx, ihod_param:np.ndarray, rot_ang_list=None, mask_tbm=None):
        ''' Generate mock catalog pipeline '''
        # >>> =========   1. Populate galaxies via HOD   =========== <<<
        OmegaM = cosmo.omega_x(a=1.0, species='matter')
        ihod_param_dict = self._make_hod_param_dict(ihod_param)
        # indx = self._get_hod_seed_offset(icosmo, irlz, ihod)
        dict_of_gsamples = self.hod_populator.populate_galaxies(hod_halocat, ihod_param_dict, indx=indx, OmegaM=OmegaM)
        gsample_arr = self._gsample_dict_to_array(dict_of_gsamples)
        gal_pos, gal_vel, gal_type, host_halo_mvir = (
            self.hod_populator.get_galaxy_features(
                gsample_arr,
                features=[
                    "pos",
                    "vel",
                    "gal_type",
                    "host_halo_mvir",
                ],
            )
        )

        # >>> =========   2. Box to lightcone and apply survey geometry & n(z)   =========== <<<
        galcone_fullsky = self.survey_generator.box_to_lightcone(
            cosmo,
            gal_pos=gal_pos,
            gal_adj_props={
                'gal_vel': gal_vel,
                'gal_type': gal_type,
                'host_halo_mvir': host_halo_mvir,
            },
        )

        # >>> =========          3. Loop for all the rotational angles            =========== <<<
        
        galcone_survey_tot = []
        for irot, irot_ang in enumerate(rot_ang_list):

            print("Processing rot{}".format(irot), flush=True)

            galcone_fullsky_rot = self.survey_generator.rotate_catalog(galcone_fullsky, rot_degrees=irot_ang, inv=True)

            galcone_survey = []
            for isurvey_name, isurvey_label in self.fore_survey_labels_dict.items():

                print(f"\nMaking {isurvey_name}-like galaxy mock")

                gen_func = self._pick_gen_mock_func(isurvey_name)
                galcone_curr = gen_func(galcone_fullsky_rot, isurvey_name, isurvey_label)
                galcone_survey.append(galcone_curr)

            galcone_survey = np.concatenate(galcone_survey)

            if mask_tbm is not None:
                galcone_survey = self.survey_generator.match_external_healpix(galcone_survey, external_map=mask_tbm)
            
            galcone_survey_tot.append(galcone_survey)

        return galcone_survey_tot

    def gen_mock_void(self, cosmo:ccl.Cosmology, galcone_survey, dive_input, dive_output, mask_tbm=None):
        ''' Generate mock void pipeline '''

        # >>> =========   1. Find void and apply geometry   =========== <<<
        voidcone_survey = []
        for isurvey_name, isurvey_label in self.fore_survey_labels_dict.items():
            select = (galcone_survey['survey'] == isurvey_label)

            if select.sum() == 0:
                continue

            galcone_curr = galcone_survey[select]

            print(f"\nMaking {isurvey_name}-like void mock")
            
            voidcone_curr = self.void_finder.galcone_to_voidcone(galcone_curr, cosmo, survey=isurvey_label,
                                                      dive_input=dive_input, dive_output=dive_output)

            zcut = (voidcone_curr['z'] >= self.config.zmin_lightcone) & (voidcone_curr['z'] <= self.config.zmax_lightcone)

            voidcone_curr = voidcone_curr[zcut]
            gen_func = self._pick_gen_mock_func(isurvey_name)
            voidcone_curr = gen_func(voidcone_curr, isurvey_name, isurvey_label, make_nz=False)
            
            voidcone_survey.append(voidcone_curr)

        voidcone_survey = np.concatenate(voidcone_survey)

        if mask_tbm is not None:
            voidcone_survey = self.survey_generator.match_external_healpix(voidcone_survey, external_map=mask_tbm)

        return voidcone_survey
    
    def gen_mock_void_boostrap(self, cosmo:ccl.Cosmology,
                      galcone_survey, dive_input, dive_output,
                      bs_nsamples=10, bs_seed=9857
                      ):
        ''' Generate bootstrap resampled void catalog subsamples '''

        rng = np.random.default_rng(seed=bs_seed)
        nsize_origin = len(galcone_survey)
        voidcone_survey_bs_subsamples = []
        for ibs in range(bs_nsamples):
            sub_galcone_survey = rng.choice(galcone_survey, len(galcone_survey), replace=True)
            sampled_indice = rng.choice(np.arange(nsize_origin), nsize_origin, replace=True)
            sampled_indice = np.unique(sampled_indice)
            sub_galcone_survey = galcone_survey[sampled_indice]
            print(f"Bootstrap resampling: {ibs}, curr sample size: {len(sub_galcone_survey)}", flush=True)
            sub_voidcone_survey = self.gen_mock_void(cosmo,
                                                     sub_galcone_survey, dive_input, dive_output,
                                                     )
            # if save:
            #     sub_voidcone_survey = Table(sub_voidcone_survey)
            #     sub_voidcone_survey.write(self.void_ofmt.format(icosmo, irlz, ihod, ibs))
            #     del sub_voidcone_survey
            # else:
                
            voidcone_survey_bs_subsamples.append(sub_voidcone_survey)

        return voidcone_survey_bs_subsamples
    
    def gen_mock_shape(self, shear_maps_curr, seed_Phz_off, seed_SN_off, irot_ang=None):
        ''' Generate mock shape catalog pipeline '''
        # >>> =========   1. Input shear maps   =========== <<<
        
        shear_zmax = 0.0
        for ishell in range(len(shear_maps_curr)):
            shear_zcurr = shear_maps_curr[f'shell{ishell}']['redshift']
            if shear_zcurr > shear_zmax:
                shear_zmax = shear_zcurr

        print("Maximum redshift of shear maps: {:.2f}".format(shear_zmax), flush=True)

        # >>> =========   2. Generate background positions & assign shear   =========== <<<
        shapecone_survey = []
        ### Loop of surveys
        for isurvey_name, isurvey_label in self.back_survey_labels_dict.items():

            print(f"\nMaking {isurvey_name}-like shape mock", flush=True)

            ### Loop of tomographic bins
            for itomo, (itomo_name, itomo_label) in enumerate(self.tomo_labels_dict.items()):

                seed_Phz = seed_Phz_off + itomo
                seed_SN  = seed_SN_off  + itomo

                ### Generate positions
                shapecone_curr = self.shear_assigner.gen_gal_positions(ngal=self.back_ngals_dict[itomo_name], tomo_label=itomo_label,
                                                                       survey_name=isurvey_name, survey_label=isurvey_label, seed_Phz=seed_Phz)
                ### Apply redshift cut
                zcut = (shapecone_curr['z_true'] <= shear_zmax)
                shapecone_curr = shapecone_curr[zcut]
                if irot_ang is not None:
                    ### Apply rotation
                    shapecone_curr = self.shear_assigner.rotate_catalog(shapecone_curr, rot_degrees=irot_ang, inv=False)
                ### Assign shear
                shapecone_curr = self.shear_assigner.assign_shear(shapecone_curr, shear_maps_curr, seed_SN=seed_SN)
                ### FIXME: Support assigning weights by weight map in the future
                shapecone_curr = self.shear_assigner.assign_weights(shapecone_curr, weight_type='unity')
                if irot_ang is not None:
                    ### Apply inverse rotation so that the outputs lies in the same regions as original one
                    shapecone_curr = self.shear_assigner.rotate_catalog(shapecone_curr, rot_degrees=irot_ang, inv=True)

                print(f"Tomo {itomo_label}: {len(shapecone_curr)}", flush=True)

                shapecone_survey.append(shapecone_curr)

        shapecone_survey = np.concatenate(shapecone_survey)

        return shapecone_survey

    # >>> ============================================================== <<<    

    # >>> ====================     Pipeline runs     =================== <<<

    def pipe_run_hod_sampling(self, icosmo, irlz):
        cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
        hod_halocat = self.load_hod_halocat(icosmo, irlz, cosmo=cosmo, ofmt='hod')
        pool_seed_offset = self._get_pool_seed_offset(icosmo)

        self.hod_params_alive = self.sample_hod_params(hod_halocat, seed_offset=pool_seed_offset)

        self._save_json(self.CH_param_fname, self.hod_params_alive)

        return self.hod_params_alive
    
    def pipe_run_gen_mock_galaxy(self, icosmo, irlz, ihod, irot=None):

        cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
        hod_halocat = self.load_hod_halocat(icosmo, irlz, cosmo=cosmo, ofmt='hod')
        indx = self._get_hod_seed_offset(icosmo, irlz, ihod)
        ihod_param = self.get_hod_params(icosmo, ihod)

        if irot is not None:
            irot_ang = self.get_rot_angles(irot)
            
        else:
            irot_ang = None

        galcone = self.gen_mock_gal(cosmo, hod_halocat, indx, ihod_param, irot_ang=irot_ang, return_box=False)

        self._save_fits(self.gfmt.format(icosmo, irlz, ihod, irot), galcone)

    def pipe_run_gen_mock_galaxy_allrots(self, icosmo, irlz, ihod):

        cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
        hod_halocat = self.load_hod_halocat(icosmo, irlz, cosmo=cosmo, ofmt='hod')
        indx = self._get_hod_seed_offset(icosmo, irlz, ihod)
        ihod_param = self.get_hod_params(icosmo, ihod)

        rot_angle_lists = self._read_ascii(self.rot_angle_fname)

        galcone = self.gen_mock_gal_allrots(cosmo, hod_halocat, indx, ihod_param, rot_ang_list=rot_angle_lists, mask_tbm=self.external_map)

        self._save_fits_multi_array(self.gfmt.format(icosmo, irlz, ihod), galcone, key='ROT')

        # for irot, igalcone in enumerate(galcone):
        #     self._save_fits(self.gfmt.format(icosmo, irlz, ihod, irot), igalcone)
    
    def pipe_run_gen_mock_void(self, icosmo, irlz, ihod, irot=None, rank=0):
        if irot is not None:
            gfname = self.gfmt.format(icosmo, irlz, ihod, irot)
            vfname = self.vfmt.format(icosmo, irlz, ihod, irot)
        else:
            gfname = self.gfmt.format(icosmo, irlz, ihod)
            vfname = self.vfmt.format(icosmo, irlz, ihod)

        cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
        galcone = self._read_fits(gfname)
        
        voidcone = self.gen_mock_void(cosmo, galcone, 
                                      self.dive_input_fmt.format(rank),
                                      self.dive_output_fmt.format(rank),
                                      mask_tbm=self.external_map)
        
        self._save_fits(vfname, voidcone)

    def pipe_run_gen_mock_void_allrots(self, icosmo, irlz, ihod, rank=0):
        gfname = self.gfmt.format(icosmo, irlz, ihod)
        vfname = self.vfmt.format(icosmo, irlz, ihod)

        cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
        rot_angle_lists = self._read_ascii(self.rot_angle_fname)

        voidcone_tot = []
        for irot in range(len(rot_angle_lists)):
            galcone = self._read_fits_multi_array(gfname, key="ROT", idx=irot)
            voidcone = self.gen_mock_void(cosmo, galcone, 
                                        self.dive_input_fmt.format(rank),
                                        self.dive_output_fmt.format(rank),
                                        mask_tbm=self.external_map)
            voidcone_tot.append(voidcone)
        
        self._save_fits_multi_array(vfname, voidcone_tot, key="ROT")

    def pipe_run_gen_mock_void_bs(self):
        raise NotImplementedError
    
    def pipe_run_gen_mock_shape(self, icosmo, irlz, irot=None):
        seed_off = self._get_shape_seed(icosmo, irlz)
        seed_Phz_off = seed_off + self.config.seed_Phz_ini
        seed_SN_off  = seed_off + self.config.seed_SN_ini

        shear_maps_curr = self.load_shear_maps(icosmo, irlz)

        if irot is not None:
            irot_ang = self.get_rot_angles(irot)
        else:
            irot_ang = None

        shapecone = self.gen_mock_shape(shear_maps_curr, seed_Phz_off, seed_SN_off, irot_ang)

        self._save_fits(self.spfmt.format(icosmo, irlz, irot), shapecone)

    def pipe_run_gen_mock_shape_allrots(self, icosmo, irlz):
        seed_off = self._get_shape_seed(icosmo, irlz)
        seed_Phz_off = seed_off + self.config.seed_Phz_ini
        seed_SN_off  = seed_off + self.config.seed_SN_ini

        shear_maps_curr = self.load_shear_maps(icosmo, irlz)

        rot_angle_lists = self._read_ascii(self.rot_angle_fname)

        shapecone_tot = []
        for irot_ang in rot_angle_lists:
            shapecone = self.gen_mock_shape(shear_maps_curr, seed_Phz_off, seed_SN_off, irot_ang)
            shapecone_tot.append(shapecone)

        self._save_fits_multi_array(self.spfmt.format(icosmo, irlz), shapecone_tot, key="ROT")
    
    # >>> ============================================================== <<<

class CosmoGridRunner(BaseRunner):

    def set_file_fmts(self, 
                      sim_fmt=None, halo_fmt=None, lb_z_file=None,
                      CH_param_fname=None,
                      rot_angle_fname=None,
                      gfmt=None, vfmt=None,
                      dive_input_fmt='tmp_input_rank{}.tmp',
                      dive_output_fmt='tmp_output_rank{}.tmp',
                      redshift_src_list=None,
                      smfmt=None, # shear maps format
                      spfmt=None  # shape cats format
                      ):
        self.sim_fmt = sim_fmt
        self.halo_fmt = halo_fmt
        self.lb_z_file = lb_z_file
        self.CH_param_fname = CH_param_fname # cosmology-hod parameters file
        self.rot_angle_fname = rot_angle_fname
        self.gfmt = gfmt
        self.vfmt = vfmt
        self.dive_input_fmt = dive_input_fmt
        self.dive_output_fmt = dive_output_fmt
        self.redshift_src_list = redshift_src_list
        self.smfmt = smfmt
        self.spfmt = spfmt

    def get_cosmo_instance(self, icosmo, irlz, otype="ccl") -> Union[dict, ccl.Cosmology]:
        ''' get ccl cosmology instance '''
        fname = self.get_cosmo_fname(icosmo, irlz)
        cosmo_par = {}
        with open(fname, "r") as f:
            for line in f.readlines():
                items = line.split(":")
                cosmo_par[items[0]] = float(items[1])
        
        if otype == "ccl":
            outputs = ccl.Cosmology(
                h=cosmo_par["H0"]/100, 
                Omega_b=cosmo_par["Ob"], 
                Omega_c=cosmo_par["O_cdm"], 
                sigma8=cosmo_par["s8"], 
                n_s=cosmo_par["ns"], 
                w0=cosmo_par["w0"], 
                wa=cosmo_par["wa"],
                m_nu=cosmo_par["m_nu"]*3
            )
        elif otype == "dict":
            outputs = cosmo_par
        else:
            raise NotImplementedError(f"Output type {otype} not implemented!")

        return outputs

    def get_hod_params(self, icosmo, ihod):
        if self.hod_params_alive is not None:
            pass
        else:
            self.hod_params_alive = self._read_json(self.CH_param_fname)
        
        return self.hod_params_alive[f'cosmo_{icosmo:06d}'][f'HOD{ihod}']
    
    def get_rot_angles(self, irot):
        if self.rot_angle_lists is not None:
            pass
        else:
            self.rot_angle_lists = self._read_ascii(self.rot_angle_fname)

        self.rot_angle_lists = np.atleast_2d(self.rot_angle_lists)

        return self.rot_angle_lists[irot]

    def get_redshift_label(self, redshift, lb_z_file):
        label_z_table = np.loadtxt(lb_z_file) # col0: label; col1: redshift
        zdiff = np.abs(label_z_table[:,1] - redshift)
        nearest_idx = np.argmin(zdiff)
        redshift_label = int(label_z_table[nearest_idx][0])

        print("Nearest redshift: {:.4f}".format(label_z_table[redshift_label, 1]))

        return redshift_label
    
    def get_cosmo_fname(self, icosmo, irlz):
        return os.path.join(self.sim_fmt.format(icosmo, irlz), "params.yml")

    def get_halo_fname(self, icosmo, irlz):

        redshift_label = self.get_redshift_label(self.config.redshift, self.lb_z_file)
        return os.path.join(
            self.sim_fmt.format(icosmo, irlz),
            self.halo_fmt.format(redshift_label),
        )

    def load_hod_halocat(self, icosmo, irlz, ofmt='hod', cosmo=None, clean=False):
        '''
        Load halo catalog, and transfer to HOD type
        '''

        Lbox = self.config.Lbox
        redshift = self.config.redshift
        Npart = self.config.Npart

        halo_fname = self.get_halo_fname(icosmo, irlz)
        
        print(f"Load PKD halo from file {halo_fname}")
        
        pkd_halo_infos = get_pkd_halo_attrs(halo_fname, attrs=["pos","vel","mass","rHalf"], Lbox=Lbox, redshift=redshift)

        if clean:
            phys_cut = (
                pkd_halo_infos['rHalf'] > 0.1
            )

            for iattr in pkd_halo_infos.keys():
                pkd_halo_infos[iattr] = pkd_halo_infos[iattr][phys_cut]

        if ofmt == 'pkd':
            return pkd_halo_infos

        if ofmt == 'hod':
            if cosmo is None:
                cosmo = self.get_cosmo_instance(icosmo, irlz, otype='ccl')
            OmegaM = cosmo.omega_x(a=1.0, species='matter')
            pmass = rhoc0*OmegaM*(Lbox/Npart)**3 # Msun/h
            ## Initialize HOD model class
            halocat = pkd_to_hod_type(pkd_halo_infos, cosmo=cosmo, pmass=pmass, boxsize=Lbox, redshift=redshift)
            
            return halocat

    def load_shear_maps(self, icosmo, irlz=0):

        print("Load shear maps", flush=True)

        shear_map_dict = {}
        for ishell in range(len(self.redshift_src_list)):
            redshift_src = self.redshift_src_list[ishell]

            shear_map_dict[f"shell{ishell}"] = {}
            shear_map_dict[f"shell{ishell}"]['redshift'] = redshift_src

            shear_sim_fname = self.smfmt.format(icosmo, redshift_src)
            with h5py.File(shear_sim_fname, 'r') as f:
                A = np.array(f["Distortion_matrix"]["Raytraced"])

            gamma1 = -(A[0][0] - A[1][1]) / 2
            gamma2 = -(A[0][1] + A[1][0]) / 2

            shear_map_dict[f"shell{ishell}"]['gamma1'] = gamma1
            shear_map_dict[f"shell{ishell}"]['gamma2'] = gamma2

        return shear_map_dict

class FastPMRunner(BaseRunner):

    def set_file_fmts(self, 
                      cosmo_file=None, halo_fmt=None,
                      CH_param_fname=None,
                      rot_angle_fname=None,
                      gfmt=None, vfmt=None,
                      dive_input_fmt='tmp_input_rank{}.tmp',
                      dive_output_fmt='tmp_output_rank{}.tmp',
                      smfmt=None, # shear maps format
                      spfmt=None  # shape cats format
                      ):
        self.cosmo_file = cosmo_file
        self.halo_fmt = halo_fmt
        self.CH_param_fname = CH_param_fname # cosmology-hod parameters file
        self.rot_angle_fname = rot_angle_fname
        self.gfmt = gfmt
        self.vfmt = vfmt
        self.dive_input_fmt = dive_input_fmt
        self.dive_output_fmt = dive_output_fmt
        self.smfmt = smfmt
        self.spfmt = spfmt

    def get_cosmo_instance(self, icosmo, irlz=0, otype="ccl"):
        fname = self.cosmo_file

        params = {}
        with open(fname, "r") as file_obj:
            fixed_line = file_obj.readline()
            fixed_line = fixed_line.strip("# ").strip("\n")
            fixed_line = fixed_line.split(" ")
            fixed_param_names = [part.split("=")[0] for part in fixed_line]
            fixed_param_vals  = [float(part.split("=")[1]) for part in fixed_line]
            for key, val in zip(fixed_param_names, fixed_param_vals):
                params[key] = val

            varied_line = file_obj.readline()
            varied_param_names = varied_line.strip("# ").strip("\n").split(" ")

        varied_params = np.loadtxt(fname, comments="#")
        varied_params = np.atleast_2d(varied_params)
        varied_params_curr = varied_params[icosmo]
        for j in range(len(varied_param_names)):
            params[varied_param_names[j]] = varied_params_curr[j]

        if "OmegaM" in (fixed_param_names + varied_param_names):
            params['Omegac'] = params['OmegaM'] - params['Omegab']

        if "S8" in (fixed_param_names + varied_param_names):
            params['sigma8'] = params['S8']/np.sqrt(params['OmegaM']/0.3)

        if otype == "dict":
            return params
        if otype == "ccl":
            return ccl.Cosmology(
                h=params["hubble"],
                Omega_b=params["Omegab"],
                Omega_c=params["Omegac"],
                sigma8=params["sigma8"],
                n_s=params["ns"],
                w0=-1.0,
                wa=0.0,
                m_nu=0.0,
            )
        raise NotImplementedError(f"Output type {otype} not implemented")
    
    def get_hod_params(self, icosmo, ihod):
        if self.hod_params_alive is not None:
            pass
        else:
            self.hod_params_alive = self._read_json(self.CH_param_fname)
        
        return self.hod_params_alive[f'cosmo_{icosmo:06d}'][f'HOD{ihod}']
    
    def get_rot_angles(self, irot):
        if self.rot_angle_lists is not None:
            pass
        else:
            self.rot_angle_lists = self._read_ascii(self.rot_angle_fname)

        self.rot_angle_lists = np.atleast_2d(self.rot_angle_lists)

        return self.rot_angle_lists[irot]

    def get_halo_fname(self, icosmo: int, redshift) -> str:
        scale_factor = 1./(1+redshift)
        halo_fname = self.halo_fmt.format(icosmo, scale_factor)
        return halo_fname

    def load_hod_halocat(
            self, icosmo, irlz=0,
            cosmo=None,
            ofmt='hod', clean=True, host_only=True):
        '''
        Load a Rockstar halo catalog and optionally transfer it to HOD type.

        The ``clean`` argument is retained for API compatibility with
        ``load_pkd_halocat``; Rockstar halos are not filtered by ``rHalf``.
        '''
        Lbox = self.config.Lbox
        redshift = self.config.redshift
        Npart = self.config.Npart

        halo_fname = self.get_halo_fname(icosmo, redshift)

        print(f"Load Rockstar halo from file {halo_fname}")

        rstar_halo_infos = get_rstar_halo_attrs(
            halo_fname,
            attrs=[
                "pos",
                "vel",
                "mass",
                "rvir",
                "rHalf",
                "concentration",
                "ID",
                "PID",
            ],
            host_only=host_only,
        )

        if ofmt == 'rstar':
            return rstar_halo_infos

        if ofmt == 'hod':
            if cosmo is None:
                cosmo = self.get_cosmo_instance(icosmo, otype='ccl')
            OmegaM = cosmo.omega_x(a=1.0, species='matter')
            pmass = rhoc0*OmegaM*(Lbox/Npart)**3  # Msun/h
            halocat = rstar_to_hod_type(
                rstar_halo_infos,
                pmass=pmass,
                boxsize=Lbox,
                redshift=redshift,
            )

            return halocat

    def load_shear_maps(self, icosmo, irlz=0):
        if self.smfmt is None:
            raise ValueError("shear_sim_fmt is required to load shear maps")
        shear_fname = self.smfmt.format(icosmo)

        shear_map_dict = {}
        with np.load(shear_fname) as file_obj:
            zgrid = file_obj['zgrid']
            gamma1s = file_obj['gamma1s']
            gamma2s = file_obj['gamma2s']

            for ishell in range(len(zgrid)-1):
                redshift_src = zgrid[ishell+1]

                shear_map_dict[f"shell{ishell}"] = {}
                shear_map_dict[f"shell{ishell}"]['redshift'] = redshift_src

                shear_map_dict[f"shell{ishell}"]['gamma1'] = gamma1s[ishell]
                shear_map_dict[f"shell{ishell}"]['gamma2'] = gamma2s[ishell]

        return shear_map_dict
    
# class AbacusRunner(BaseRunner):