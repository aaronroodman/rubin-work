"""LSSTCam EO-analysis helpers for the camera studies.

Moved from Aaron's ``~/notebooks/Camera/myutils.py`` (July 2025 version): the subset the
camera commissioning studies use to read ``eo_pipe`` outputs (`getAllEO`,
`eopipe_DictToDfz`, `merge_dataframes`), compare two runs amplifier by amplifier
(`compare_tworuns`), select and read raws (`build_where`, `get_raw`) and plot
(`plotCCD`, `add_colorbar`), read run information (`get_run_info`, `get_dsrefs`,
`get_eodf`), with the raft and slot lists they rely on. Function bodies are unchanged from
that file, except that `getAllEO` and `get_eodf` default to ``repo='/repo/main'``: the
``u/lsstccs`` eo_pipe collections moved there from ``/repo/embargo_new``.

Module attributes
-----------------
camera : `lsst.afw.cameraGeom.Camera`
    The LSSTCam camera from ``lsst.obs.lsst``.
det_names, det_nums : `dict`
    Detector number to name, and name to number.
segments : `list` [`str`]
    Amplifier names in amplifier order (``C10`` ... ``C07``).
corner_bayslots : `list` [`str`]
    The four corner-raft sensor slots of raft R00.
"""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib import lines
from mpl_toolkits import axes_grid1
from astropy.visualization import imshow_norm, LinearStretch, ManualInterval

import lsst.daf.butler as daf_butler
import lsst.eo.pipe as eo_pipe
from lsst.obs.lsst import LsstCam

__all__ = ["camera", "det_names", "det_nums", "segments", "corner_bayslots",
           "getAllEO", "eopipe_DictToDfz", "fix_keys", "merge_dataframes",
           "compare_tworuns", "build_where", "get_raw", "plotCCD", "add_colorbar",
           "bayslot_segments", "get_slots", "get_cslots", "get_cslots_raft_TS8",
           "get_crtms", "get_rtms", "get_allrtmtype", "get_slots_per_bay",
           "get_rtmids", "get_dsrefs", "get_refs_info", "get_run_info", "get_eodf"]

camera = LsstCam.getCamera()
det_names = {i: det.getName() for i, det in enumerate(camera)}
det_nums = {det.getName(): i for i, det in enumerate(camera)}
segments = [amp.getName() for amp in camera[1].getAmplifiers()]
corner_bayslots = ['R00_SW0', 'R00_SW1', 'R00_SG0', 'R00_SG1']


def get_slots():
    slots = ['S00','S01','S02','S10','S11','S12','S20','S21','S22']
    return slots


def get_crtms():
    crtms = ['R00','R04','R40','R44']
    return crtms


def get_cslots():
    cslots = ['SG0','SG1','SW0','SW1']  #fixed to SW0,SW1
    return cslots


def get_cslots_raft_TS8():
    cslots = ['GREB0','GREB1','WREB0','WREB1']
    return cslots


def get_rtms(rtm_count=21):
    if rtm_count == 9:
        rtms = ['R01','R02','R10','R11','R12','R20','R21','R22','R30']
    else:
        rtms = ['R01','R02','R03',
                'R10','R11','R12','R13','R14',
                'R20','R21','R22','R23','R24',
                'R30','R31','R32','R33','R34',
                'R41','R42','R43']

    return rtms


def get_allrtmtype():
    rtm_type = {'R00':'corner','R01':'itl','R02':'itl','R03':'itl','R04':'corner',
                'R10':'itl','R11':'e2v','R12':'e2v','R13':'e2v','R14':'e2v',
                'R20':'itl','R21':'e2v','R22':'e2v','R23':'e2v','R24':'e2v',
                'R30':'e2v','R31':'e2v','R32':'e2v','R33':'e2v','R34':'e2v',
                'R40':'corner','R41':'itl','R42':'itl','R43':'itl','R44':'corner'}
    return rtm_type


def get_slots_per_bay(abay,BOTnames=True):
    if abay=='R00' or abay=='R04' or abay=='R40' or abay=='R44':
        if BOTnames:
            slots = get_cslots()
        else:
            slots = get_cslots_raft_TS8()
    else:
        slots = get_slots()
    return slots


def get_rtmids():
    rtmids = {'R00':'CRTM-0002','R40':'CRTM-0003','R04':'CRTM-0004','R44':'CRTM-0005',
                'R10':'RTM-023','R20':'RTM-014','R30':'RTM-012',
                'R01':'RTM-011','R11':'RTM-020','R21':'RTM-025','R31':'RTM-007','R41':'RTM-021',
                'R02':'RTM-013','R12':'RTM-009','R22':'RTM-024','R32':'RTM-015','R42':'RTM-018',
                'R03':'RTM-017','R13':'RTM-019','R23':'RTM-005','R33':'RTM-010','R43':'RTM-022',
                'R14':'RTM-006','R24':'RTM-016','R34':'RTM-008'}

    return rtmids


def bayslot_segments(bayslot):
    """ return list of segments, in order, given the bayslot
    """
    segments = ['C%02d' % (i) for i in list(range(10,17+1)) + list(range(7,0-1,-1))]

    corner_bays = ['R00','R04','R40','R44']
    guiderslots = ['SG0','SG1']
    waveslots = ['SW0','SW1']
        
    bay = bayslot[0:3]
    slot = bayslot[4:]
    if bay in corner_bays:
        if slot in waveslots:
            segs = ['C%02d' % (i) for i in list(range(10,17+1))]
        elif slot in guiderslots:
            segs = segments
    else:
        segs = segments
        
    return segs


def add_colorbar(im, aspect=20, pad_fraction=0.5, **kwargs):
    """Add a vertical color bar to an image plot."""
    divider = axes_grid1.make_axes_locatable(im.axes)
    width = axes_grid1.axes_size.AxesY(im.axes, aspect=1./aspect)
    pad = axes_grid1.axes_size.Fraction(pad_fraction, width)
    current_ax = plt.gca()
    cax = divider.append_axes("right", size=width, pad=pad)
    plt.sca(current_ax)
    return im.axes.figure.colorbar(im, cax=cax, **kwargs)


def get_raw(raw0,skippre=True):
    """Get a dictionary of the raw amps in readout order, ie. with the Readout Node in the Lower Left""" 
    raw = {}
    data = {}
    serial_overscan = {}   #includes the parallel overscan region!
    parallel_overscan = {}  #only includes the data region, no pre or overscan
    
    det = raw0.getDetector()
    
    ccdid = det.getId()
    camdet = camera[ccdid]
    
    for seg in segments:
        
        # for raw images, get the imaging section and the serial/parallel overscan regions        
        amp = det[seg]
        rawamp = camdet[seg]
        
        raw_arr = raw0[amp.getRawBBox()].getImage().array

        # if need to flip X or Y, do it
        if rawamp.getRawFlipX():
            raw_arr = np.fliplr(raw_arr)
        if rawamp.getRawFlipY():
            raw_arr = np.flipud(raw_arr)

        # if desired, clip out Serial prescan
        if skippre:
            sprebb = rawamp.getRawSerialPrescanBBox()
            raw[seg] = raw_arr[:,sprebb.getMaxX()+1:]
        else:
            raw[seg] = raw_arr
                
        rawbb = rawamp.getRawBBox()
        databb = rawamp.getRawDataBBox()
        data[seg] = raw_arr[databb.getMinY():databb.getMaxY()+1,databb.getMinX():databb.getMaxX()+1]
        
        soverbb = rawamp.getRawSerialOverscanBBox()
        poverbb = rawamp.getRawParallelOverscanBBox()
        
        serial_overscan[seg] = raw_arr[rawbb.getMinY():rawbb.getMaxY()+1,soverbb.getMinX():soverbb.getMaxX()+1]
        parallel_overscan[seg] = raw_arr[poverbb.getMinY():poverbb.getMaxY()+1,poverbb.getMinX():poverbb.getMaxX()+1]
        
    return raw,data,serial_overscan,parallel_overscan


def fix_keys(amp_data):
    
    fixed_data = amp_data.copy()
    datakeys = list(amp_data.keys())
    keylut = {'SDSSi':'HIGH','SDSSi~ND_OD1.0':'LOW'}  # set these by hand
    for akey in datakeys:
        if type(akey) is tuple:
            if akey[1] in keylut:
                suffix = keylut[akey[1]]
            else:
                suffix = akey[1]
            newkey = akey[0]+"_"+suffix
            fixed_data[newkey] = fixed_data.pop(akey)

    return fixed_data


def eopipe_DictToDfz(amp_data):
    """ convert summary data from amp_data to a dataframe    
    """
    
    # some prep
    rtmtypes = get_allrtmtype()
    cornerbays = get_crtms()
    
    # here are all the data keys, need to fix the ones that are tuples
    amp_data = fix_keys(amp_data)
    datakeys = amp_data.keys()
        
    # get set of bayslot's present in any of the keys
    bayslot_set = {}
    for akey in datakeys:
        keyset = amp_data[akey]
        for bayslot in keyset:
            if type(bayslot)==int:
                print(akey,bayslot)
            #if len(bayslot)!=7:
            #    print(akey,bayslot)
        bayslot_set =  bayslot_set | amp_data[akey].keys()
    #print(bayslot_set)
    bayslot_list = sorted(list(bayslot_set))
        
    # output dictionary
    cdf = {}

    # fill lists of the data
    for akey in datakeys:
        cdf[akey] = []        
        for bayslot in bayslot_list:            
            seglist = bayslot_segments(bayslot)
            for seg in seglist:
                if bayslot in amp_data[akey]:
                    try:
                        cdf[akey].append(amp_data[akey][bayslot][seg])
                    except:
                        cdf[akey].append(np.nan)
                        #print(akey,bayslot,seg)
                else:
                    cdf[akey].append(np.nan)

    # fill lists with bay,slot,segment for the data
    allbay = []
    allslot = []
    allbayslot = []
    allamp = []      # 1 to 16 amp numbering
    allbaytype = []  # S or C
    allrtmtype = []  # itl or e2v
    allsegment = []  # Cxx 
    for bayslot in bayslot_list:
        seglist = bayslot_segments(bayslot)
        for i,seg in enumerate(seglist):
            allbayslot.append(bayslot)
            allbay.append(bayslot[0:3])
            allslot.append(bayslot[4:])
            allamp.append(i)
            allsegment.append(seg)
            allrtmtype.append(rtmtypes[bayslot[0:3]])
            if bayslot[0:4] in cornerbays:
                allbaytype.append('C')
            else:
                allbaytype.append('S')
            
            
    # add to DF with ccd info
    cdf['BAY'] = allbay
    cdf['SLOT'] = allslot
    cdf['AMP'] = allamp
    cdf['BAYTYPE'] = allbaytype
    cdf['BAY_SLOT'] = allbayslot
    cdf['SEGMENT'] = allsegment
    cdf['RTMTYPE'] = allrtmtype
            
        
    # fill 
    df = pd.DataFrame(cdf)
    df.columns = df.columns.str.upper()
    return df


def merge_dataframes(dfs, suffixes, keys):
    """
    Merges a list of pandas DataFrames based on specified keys, with a suffix added
    to their column names, except for the specified columns that should not receive the suffix.
    
    Parameters:
    - dfs: List of DataFrames to be merged.
    - suffixes: List of suffixes to be appended to column names of corresponding DataFrames.
    - keys: List of column names to be used as keys for the merge.
    - exclude_columns: List of column names that should not receive suffixes (e.g., key columns).
    
    Returns:
    - A single DataFrame with merged columns having appropriate suffixes.
    """
    # Ensure the length of suffixes matches the number of dataframes
    if len(dfs) != len(suffixes):
        raise ValueError("Number of suffixes must match the number of dataframes.")

    exclude_columns = keys
    
    # Iterate through the remaining DataFrames
    for i in range(len(dfs)):
        # Add suffix to columns of current DataFrame, excluding the specified columns
        current_df = dfs[i].copy()
        cols_to_suffix = [col for col in current_df.columns if col not in exclude_columns]
        current_df = current_df[cols_to_suffix].add_suffix(f'_{suffixes[i]}')
        
        # Add the columns that should not receive suffix to the current DataFrame
        for col in exclude_columns:
            if col in dfs[i].columns:
                current_df[col] = dfs[i][col]

        print(current_df.columns)
        
        # Merge with the previous DataFrame using the specified keys
        if i==0:
            merged_df = current_df
        else:
            merged_df = pd.merge(merged_df, current_df, on=keys, how='outer')
    
    return merged_df


def getAllEO(acq_run,repo = '/repo/main',operator = 'lsstccs',weekly = 'w_2024_35',special = ''):

    # We use the collection naming scheme to find all of the chained collections for an eo_pipe analysis of 
    # the specified run.  For our dataset queries, we'll use these collections.
    butler = daf_butler.Butler(repo)
    collections_ref = butler.registry.queryCollections(f"u/{operator}/eo*{special}_{acq_run}_{weekly}",
                                               collectionTypes=daf_butler.CollectionType.CHAINED)
    for item in collections_ref:
        print(item)
    
    amp_data = eo_pipe.get_amp_data(repo, collections_ref)
    for quantity in amp_data.keys():
        print(quantity)
    
    df_data = eopipe_DictToDfz(amp_data)
    print(df_data.columns)

    # Many of the eo_pipe pipelines produce other data products, mostly in the form of data frames.
    # Using the dataset type names, we can retrieve these data products using the butler.
    butler_col = daf_butler.Butler(repo, collections=collections_ref)

    dstypes = ('eo_read_noise','eo_read_noise_5x5_rebin', 'bright_defects_results', 'dark_defects_results', 'dark_current_stats',
           'divisadero_stats', 'divisadero_response', 'ptc_summary', 'eper_stats', 'linearity_results',
           'bf_stats', 'bias_stability_stats', 'eo_bias_stability','eo_bias_stability_no_parallel_oscan','cti_vs_flux', 'flat_gain_stability_stats', 
           'persistence_data','ptc')

    
    # Because of how the parallelization works with LSST middleware, some of the pipeline algorithms produce
    # output separate data frames for each CCD.  Other algorithms work on all of the CCDs in one process, so 
    # produce a single data frame for the entire focal plane.
    #
    # Here we loop over the datasets and print out the .info() for the datasets that are data frames.  Some
    # of the datasets return zero references since they are derived from the PTC analysis in cp_pipe, and
    # that pipeline was run on the densely sampled PTC data in run 13144.
    df_dict = {}
    for i, dstype in enumerate(dstypes, 1):
        refs = list(set(butler_col.registry.queryDatasets(dstype, findFirst=True).expanded()))
        if len(refs)==1:
            ds = butler_col.get(refs[0])
            df_dict[dstype] = ds
        elif len(refs)>1:

            ds_refs = list(set(butler_col.registry.queryDatasets(dstype, findFirst=True).expanded()))
            
            # make a dictionary keyed by detector number
            ds_dfs = {}
            for aref in ds_refs:
                ds_dfs[aref.dataId.detector.id] = butler.get(aref)
            df_dict[dstype] = ds_dfs

    return df_data,df_dict


def compare_tworuns(df1,df2,run1,run2,minxy,maxxy,quantity='READ_NOISE',draw_line=True,legend_loc='lower right',scale='linear',save=None):

    rtms = get_rtms()
    crtms = get_crtms()
    rtmids = get_rtmids()
    allrtms = rtms + crtms

    f,ax = plt.subplots(5,5,figsize=(22,22),constrained_layout=True)
    axf = ax

    for i,abay in enumerate(allrtms):

        thertm = rtmids[abay]
        ix = 4-int(abay[1:2])
        iy = int(abay[2:3])

        # get the desired quantity, filtered by raft
        df1f = df1[df1.BAY==abay]
        df2f = df2[df2.BAY==abay]

        for aslot in get_slots_per_bay(abay):

            # filter by slot
            df1fs = df1f[df1f.SLOT==aslot]
            df2fs = df2f[df2f.SLOT==aslot]

            quant1 = df1fs[quantity]
            quant2 = df2fs[quantity]

            # make sure we have entries
            if len(quant1)>0 and len(quant1)==len(quant2):
                axf[ix,iy].scatter(quant1,quant2,label=aslot)


        axf[ix,iy].text(0.07,0.9,'%s %s' % (abay,thertm),transform=axf[ix,iy].transAxes)
        axf[ix,iy].set_xlabel('%s Run %s' % (quantity,run1))
        axf[ix,iy].set_ylabel('%s Run %s' % (quantity,run2))

        axf[ix,iy].set_xlim(minxy,maxxy)
        axf[ix,iy].set_ylim(minxy,maxxy)

        ax[ix,iy].set_xscale(scale)
        ax[ix,iy].set_yscale(scale)

        if (ix==0 and iy==0) or (ix==0 and iy==1):
            axf[ix,iy].legend(loc=legend_loc)

        if draw_line:
            line = lines.Line2D([minxy,maxxy], [minxy,maxxy], lw=2., color='r', alpha=0.4)
            axf[ix,iy].add_line(line)
            
    if save:
        f.savefig(save)


def build_where(instrument='LSSTCam',acq_run=None,physical_filter=None,obs_id=None,observation_type=None,observation_reason=None):
    
    select = " \n instrument='%s' " % (instrument)
    if acq_run:
        select += " and exposure.science_program='%s' "%(acq_run)
    if physical_filter:
        select += " and physical_filter='%s' "%(physical_filter)
    if obs_id:
        select += " and exposure.obs_id in ( '%s' ) "%(obs_id)
    if observation_type:
        select += " and exposure.observation_type in ( '%s' ) "%(observation_type)
    if observation_reason:
        select += " and exposure.observation_reason in ( '%s' ) "%(observation_reason)
    select += "\n"
    
    return select


def plotCCD(imarr,pixrange=None,interpolation='None',title='Title',filename=None,plo=2.5,phi=97.5,lo=None,hi=None,filterrad=4.0):


    if pixrange==None:
        p_lo,p_hi = np.nanpercentile(imarr,[plo,phi])
    else:
        p_lo,p_hi = np.nanpercentile(imarr[pixrange[1][0]:pixrange[1][1],pixrange[0][0]:pixrange[0][1]],[plo,phi])

    if lo==None:
        lo = p_lo
    if hi==None:
        hi = p_hi

    print(lo,hi)

    f,ax = plt.subplots(1,1,figsize=(10.,10.))

    im, norm = imshow_norm(imarr, ax, origin='lower', interpolation=interpolation,filterrad=filterrad,cmap='plasma',
                       interval=ManualInterval(lo,hi),
                       stretch=LinearStretch())
    ax.set_title(title)
    add_colorbar(im)

    if pixrange!=None:
        ax.set_xlim(pixrange[0][0],pixrange[0][1])
        ax.set_ylim(pixrange[1][0],pixrange[1][1])

    if filename !=None:
        f.savefig(filename)

    return f,ax


def get_dsrefs(run,butler,detector=1):
    
    # get references to data
    #where = "exposure.science_program='%s'" % (run)
    
    where = "exposure.science_program=myrun"    
    dsrefs = list(set(butler.registry.queryDatasets('raw', where=where,  bind={"myrun": run}, detector=detector).expanded()))
    return dsrefs


def get_refs_info(dsrefs):
        
    varsa = ['physical_filter','id','obs_id','exposure_time','dark_time','observation_type','observation_reason','day_obs','seq_num']
    varsb = ['mjd_begin','mjd_end']
    dfdict = {}
    
    for var in varsa:
        dfdict[var] = []
        
    for var in varsb:
        dfdict[var] = []
    
    # loop over references, get info
    for aref in dsrefs:
        
        ddict = aref.dataId.records['detector']
        dfdict['detector'] = ddict.id
        
        edict = aref.dataId.records['exposure'].toDict()
        for var in varsa:
            dfdict[var].append(edict[var])

        tbegin = edict['timespan'].begin
        tend = edict['timespan'].end
        dfdict['mjd_begin'].append(tbegin.mjd)
        dfdict['mjd_end'].append(tend.mjd)
        
    # make a Data Frame
    df = pd.DataFrame(dfdict)
    
    # sort by detector and then by time
    dfsort = df.sort_values(by=['detector','mjd_begin'])
    return dfsort


def get_run_info(run,butler,detector=1):
    
    # get references to data
    #where = "exposure.science_program='%s'" % (run)
    
    where = "exposure.science_program=myrun"    
    dsrefs = list(set(butler.registry.queryDatasets('raw', where=where,  bind={"myrun": run}, detector=detector).expanded()))
        
    df = get_refs_info(dsrefs)
    
    return df


def get_eodf(acq_run,repo='/repo/main',weekly='w_2024_35',operator='lsstccs',verbose=False):

    # We use the collection naming scheme to find all of the chained collections for an eo_pipe analysis of 
    # the specified run.  For our dataset queries, we'll use these collections.
    butler = daf_butler.Butler(repo)
    collections = butler.registry.queryCollections(f"u/{operator}/eo_*_{acq_run}_{weekly}",
                                               collectionTypes=daf_butler.CollectionType.CHAINED)
    if verbose:
        for item in collections:
            print(item)
    
    amp_data = eo_pipe.get_amp_data(repo, collections)
    if verbose:
        for quantity in amp_data.keys():
            print(quantity)
    
    df_data = eopipe_DictToDfz(amp_data)
    if verbose:
        print(df_data.columns)

    return df_data
