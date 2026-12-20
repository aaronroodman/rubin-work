"""Unfinished dev code: Batoid WCS and wavefront-map replacement for the Zemax ZernikeMaps.

Ported as-is from ~/notebooks/StarColor/zernikemaps_Batoid.ipynb (Aaron Roodman, 2024),
kept for reference only — **not run, not polished, not a runnable script**. It was
written interactively and several names are used before being defined in this linear
form (`rfpg480`, `xtheta`, `dxdr`, `z2vals`) because later cells referenced earlier
interactive state that changed between runs. Needs `piff` in addition to `batoid` and
`galsim`.

Goal explored here: build a Batoid-based WCS and per-wavelength Zernike wavefront maps
as a replacement for the Zemax `ZernikeMaps/` files that `zemax_zernikemaps.py` reads,
then use PIFF's `Optical` model to draw stars and see how much of the color-dependent
centroid motion survives removing Z2/Z3 (tip/tilt). The finding recorded in the
notebook: about 0.05 arcsec of centroid motion remains in the mean image after
removing Z2/Z3 across the 400-550nm g-band range — tip/tilt reduces but does not
eliminate the lateral color shift.

Open TODOs noted in the source: get the WCS and wavefront interpolation schemes
working from the Batoid maps, compare to Zemax, and run a simulation adding stars at
multiple wavelengths with both the position and wavefront shift applied together.
"""
#!/usr/bin/env python
# coding: utf-8

# # Make ZernikeMaps for DES (and LSST) using Batoid


# only need for the time being
get_ipython().system('pip install batoid --user')


import numpy as np
from numpy.polynomial import Polynomial
import pandas as pd
import copy
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import batoid
import piff
import galsim
decaminfo = piff.des.DECamInfo()
from piff import Star, StarData, StarFit
from piff.util import calculateSNR
from piff.wavefront import Wavefront
from astropy.modeling import models, fitting

from scipy.interpolate import CubicSpline
from scipy.interpolate import CloughTocher2DInterpolator

from tqdm import tqdm


print(batoid.__file__)
print(batoid.__version__)

print(piff.__file__)
print(piff.__version__)


from mpl_toolkits import axes_grid1

def add_colorbar(im, aspect=20, pad_fraction=0.5, **kwargs):
    """Add a vertical color bar to an image plot."""
    divider = axes_grid1.make_axes_locatable(im.axes)
    width = axes_grid1.axes_size.AxesY(im.axes, aspect=1./aspect)
    pad = axes_grid1.axes_size.Fraction(pad_fraction, width)
    current_ax = plt.gca()
    cax = divider.append_axes("right", size=width, pad=pad)
    plt.sca(current_ax)
    return im.axes.figure.colorbar(im, cax=cax, **kwargs)


# # Code to make the Maps


def mypolyfit(x, y, terms, rcond=None):
    """Like polyfit, but only fit given terms instead of 0..order.
    """
    # Cribbing from np.polyfit implementation
    import numpy.core.numeric as NX
    from numpy.linalg import lstsq
    from numpy.core import finfo
    if rcond is None:
        rcond = len(x)*finfo(x.dtype).eps

    max_order = np.max(terms)+1
    lhs = np.vander(x, max_order)
    degrees = np.arange(max_order)[::-1]
    select = np.isin(degrees, terms)
    lhs = lhs[:, select]
    rhs = y
    scale = NX.sqrt((lhs*lhs).sum(axis=0))
    lhs /= scale
    c, resids, rank, s = lstsq(lhs, rhs, rcond)
    c = (c.T/scale).T  # broadcast scale coefficients
    out = np.zeros(max_order)
    out[select] = c
    return out

# get WCS, so I can make maps in terms of FP position
# for starters assume axial symmetry
def makeWCS(scope,wavelength=700.0e-9,pupil_radius=2.00,order=7,angle_max=1.1,npts=100):

    # Trace a bunch of rays at increasing field angles.
    # Get their mean focal plane position in mm.
    # Fit a polynomial
    anglesDeg = np.linspace(0.0, angle_max, npts)
    positions = np.empty_like(anglesDeg)
    for iangle, angle in enumerate(tqdm(anglesDeg)):
        rays = batoid.RayVector.asPolar(
            optic=scope,
            wavelength=wavelength,
            outer=pupil_radius - 1e-8,
            theta_x=np.deg2rad(angle),  # just move out in the x-direction.
            theta_y=0.,
            # nrad=60, naz=360 # Medium number of rays
            nrad=200, naz=1200, # Large number of rays
            # nrad=600, naz=3600 # Huge number of rays
            projection='gnomonic')
        scope.trace(rays)
        w = ~rays.vignetted
        positions[iangle] = np.mean(rays.x[w])*1000  # m -> mm

    # now fit these to an odd-termed polynomial
    terms = np.arange(1, order+1, 2) # omit even-terms
    # get linear fit 
    angles = np.deg2rad(anglesDeg)
    fit = mypolyfit(positions, angles, terms)
    angles_fit = np.polyval(fit, positions)

    # get a WCS spline
    wcs_pos2ang = CubicSpline(positions,angles)
    wcs_ang2pos = CubicSpline(angles,positions)

    # done
    return wcs_pos2ang,wcs_ang2pos,positions,angles,angles_fit


# get WCS, so I can make maps in terms of FP position
def makeWCS2D(scope,wavelength=700.0e-9,pupil_radius=2.00,angle_max=1.1,npts=100):

    # Trace a bunch of rays at increasing field angles.
    # Get their mean focal plane position in mm.
    # Fit a polynomial
    anglesDeg = np.linspace(-angle_max, angle_max, npts)
    xfp = np.zeros((npts,npts))
    yfp = np.zeros((npts,npts))
    xtheta = np.zeros((npts,npts))
    ytheta = np.zeros((npts,npts))
    good = np.zeros((npts,npts))
    for jangle, yangle in enumerate(tqdm(anglesDeg)):
        for iangle, xangle in enumerate(anglesDeg):
            rays = batoid.RayVector.asPolar(
                optic=scope,
                wavelength=wavelength,
                outer=pupil_radius - 1e-8,
                theta_x=np.deg2rad(xangle), 
                theta_y=np.deg2rad(yangle),
                nrad=60, naz=360, # Medium number of rays
                # nrad=200, naz=1200, # Large number of rays
                # nrad=600, naz=3600 # Huge number of rays
                projection='gnomonic')
            scope.trace(rays)
            w = ~rays.vignetted
            xtheta[jangle,iangle] = np.deg2rad(xangle)
            ytheta[jangle,iangle] = np.deg2rad(yangle)
            if len(rays.x[w])!=0:      
                good[jangle,iangle] = 1
                xfp[jangle,iangle] = np.mean(rays.x[w])*1000  # m -> mm
                yfp[jangle,iangle] = np.mean(rays.y[w])*1000  # m -> mm
            else:
                good[jangle,iangle] = 0

    # get a WCS interpolant
    interpXfp = CloughTocher2DInterpolator(list(zip(xtheta.flatten(), ytheta.flatten())), xfp.flatten())
    interpYfp = CloughTocher2DInterpolator(list(zip(xtheta.flatten(), ytheta.flatten())), yfp.flatten())

    # fill a DataFrame
    dfdict = {}
    dfdict['xfp'] = xfp.flatten()
    dfdict['yfp'] = yfp.flatten()
    dfdict['xtheta'] = xtheta.flatten()
    dfdict['ytheta'] = ytheta.flatten()
    dfdict['good'] = good.flatten()
    df = pd.DataFrame(dfdict)

    # done
    return df,interpXfp,interpYfp


# # DECam+Blanco


decam = batoid.Optic.fromYaml("DECam.yaml")  # Just do r-band for now.  Investigate more later


# ## make WCS


wcs_pos2ang,wcs_ang2pos,positions,angles,angles_fit =   makeWCS(decam)


# Plot full and non-linear parts of position -> angle
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(8, 4))
axes[0].plot(positions, np.rad2deg(angles))
axes[0].set_xlabel("focal plane radius (mm)")
axes[0].set_ylabel("field angle (deg)")

# get linear fit and subtract it
fit = np.polyfit(positions,np.rad2deg(angles) , 1)
fitAngles = np.polyval(fit, positions)
axes[1].plot(positions, np.rad2deg(angles) - fitAngles)
axes[1].set_xlabel("focal plane radius (mm)")
axes[1].set_ylabel("non-linear part (deg)")

plt.tight_layout()
plt.show()


f,ax = plt.subplots(1,1)
ax.plot(positions, np.rad2deg(angles_fit - angles)*3600,label='fit residual')
ax.plot(positions,(wcs_pos2ang(positions)-angles)*3600,label='spline residual')
ax.set_xlabel("focal plane position (mm)")
ax.set_ylabel("residual (arcsec)")
ax.legend()


# ## make 2d WCS in case the X,Y are not axially symmetric


df,interpXfp,interpYfp = makeWCS2D(decam)


df480,interpXfp480,interpYfp480 = makeWCS2D(decam,wavelength=480.0e-9)


# make masked arrays to remove unwanted points
good1d480 = np.where(df480.good==1.0,True,False)

xfp480 = np.ma.masked_array(df480.xfp.to_numpy(),~good1d480,fill_value=np.nan)
yfp480 = np.ma.masked_array(df480.yfp.to_numpy(),~good1d480,fill_value=np.nan)
# convert to arcsec
xtheta480 = np.ma.masked_array(np.rad2deg(df480.xtheta.to_numpy())*3600.,~good1d480,fill_value=np.nan)
ytheta480 = np.ma.masked_array(np.rad2deg(df480.ytheta.to_numpy())*3600.,~good1d480,fill_value=np.nan)

xfpg480 = df480.xfp.to_numpy()[good1d480]
yfpg480 = df480.yfp.to_numpy()[good1d480]
xthetag480 = np.rad2deg(df480.xtheta.to_numpy()[good1d480])*3600.
ythetag480 = np.rad2deg(df480.ytheta.to_numpy()[good1d480])*3600.
rfpg480 = np.sqrt(xfpg480**2 + yfpg480**2)


f,ax = plt.subplots(1,1)
h = ax.scatter(rfpg480,xthetag480/xfpg480,s=0.1)
h = ax.scatter(rfpg,xthetag/xfpg,s=0.1)


# make masked arrays to remove unwanted points
good1d = np.where(df.good==1.0,True,False)

xfp = np.ma.masked_array(df.xfp.to_numpy(),~good1d,fill_value=np.nan)
yfp = np.ma.masked_array(df.yfp.to_numpy(),~good1d,fill_value=np.nan)
# convert to arcsec
xtheta = np.ma.masked_array(np.rad2deg(df.xtheta.to_numpy())*3600.,~good1d,fill_value=np.nan)
ytheta = np.ma.masked_array(np.rad2deg(df.ytheta.to_numpy())*3600.,~good1d,fill_value=np.nan)

# get linear fit and subtract it
fitX = np.polyfit(xfp,xtheta, 1)
print(fitX)
xtheta_fit = np.polyval(fitX, xfp)

fitY = np.polyfit(yfp,ytheta, 1)
print(fitY)
ytheta_fit = np.polyval(fitY, yfp)

# WCS linear conversion in arcsec/mm
plate_scale = 0.263/0.015

print('Expected slope = ',plate_scale,' and we find = ',fitX[0],' ',fitY[0])


f,ax = plt.subplots(2,2,figsize=(8,8))

h = ax[0,0].scatter(xfp,yfp, c=xtheta, cmap='RdBu_r',s=1.0)
ax[0,0].set_xlabel('focal plane x [mm]')
ax[0,0].set_ylabel('focal plane y [mm]')
ax[0,0].set_title('X Sky Angle [arcsec]')
add_colorbar(h)
ax[0,0].set_aspect('equal')

h = ax[0,1].scatter(xfp,yfp, c=ytheta, cmap='RdBu_r',s=1.0)
ax[0,1].set_xlabel('focal plane x [mm]')
ax[0,1].set_ylabel('focal plane y [mm]')
ax[0,1].set_title('Y Sky Angle [arcsec]')
add_colorbar(h)
ax[0,1].set_aspect('equal')


h = ax[1,0].scatter(xfp,yfp, c=xtheta-xtheta_fit, cmap='RdBu_r',s=1.0)
ax[1,0].set_xlabel('focal plane x [mm]')
ax[1,0].set_ylabel('focal plane y [mm]')
ax[1,0].set_title('X Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[1,0].set_aspect('equal')


h = ax[1,1].scatter(xfp,yfp, c=ytheta-ytheta_fit, cmap='RdBu_r',s=1.0)
ax[1,1].set_xlabel('focal plane x [mm]')
ax[1,1].set_ylabel('focal plane y [mm]')
ax[1,1].set_title('Y Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[1,1].set_aspect('equal')

f.tight_layout()


f,ax = plt.subplots(1,2,figsize=(8,4))

rfp = np.sqrt(xfp**2 + yfp**2)
rtheta = np.sqrt(xtheta**2 + ytheta**2)

rad_resid = (xtheta-xtheta_fit) * xfp/rfp + (ytheta-ytheta_fit) * yfp/rfp
trans_resid = -(xtheta-xtheta_fit) * yfp/rfp + (ytheta-ytheta_fit) * xfp/rfp

h = ax[0].scatter(xfp,yfp, c=rad_resid, cmap='RdBu_r',s=1.0)
ax[0].set_xlabel('focal plane x [mm]')
ax[0].set_ylabel('focal plane y [mm]')
ax[0].set_title('Radial Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[0].set_aspect('equal')


h = ax[1].scatter(xfp,yfp, c=trans_resid, cmap='RdBu_r',s=1.0)
ax[1].set_xlabel('focal plane x [mm]')
ax[1].set_ylabel('focal plane y [mm]')
ax[1].set_title('Transverse Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[1].set_aspect('equal')

f.tight_layout()


# use a 2D interpolator 

xfpg = df.xfp.to_numpy()[good1d]
yfpg = df.yfp.to_numpy()[good1d]
xthetag = np.rad2deg(df.xtheta.to_numpy()[good1d])*3600.
ythetag = np.rad2deg(df.ytheta.to_numpy()[good1d])*3600.

interpX = CloughTocher2DInterpolator(list(zip(xfpg, yfpg)), xthetag)
interpY = CloughTocher2DInterpolator(list(zip(xfpg, yfpg)), ythetag)

xthetag_interp = interpX(xfpg,yfpg)
ythetag_interp = interpY(xfpg,yfpg)

rfpg = np.sqrt(xfpg**2 + yfpg**2)


print(max(rfpg))


# try again with a simpler WCS that fits xtheta/xfp to a polynomial in r
radial_order = 5
radius_max = 226.0  # normalize the radius to be able to evaluate the coefficients

p_radial_x = models.Polynomial1D(degree=radial_order)
fit_p_x = fitting.LinearLSQFitter()
fit_p_x_result = fit_p_x(p_radial_x,rfpg/radius_max,xthetag/xfpg)
xratio_fit = fit_p_x_result(rfpg/radius_max)
print(fit_p_x_result.parameters)

p_radial_y = models.Polynomial1D(degree=radial_order)
fit_p_y = fitting.LinearLSQFitter()
fit_p_y_result = fit_p_y(p_radial_y,rfpg/radius_max,ythetag/yfpg)
yratio_fit = fit_p_y_result(rfpg/radius_max)
print(fit_p_y_result.parameters)

f,ax = plt.subplots(1,2,figsize=(10,5))
h = ax[0].scatter(rfpg,xthetag/xfpg,s=0.1,label='xtheta/xfp')
h = ax[0].scatter(rfpg,xratio_fit,s=0.1,label='x fit')
h = ax[0].scatter(rfpg,ythetag/yfpg,s=0.1,label='ytheta/yfp')
h = ax[0].scatter(rfpg,yratio_fit,s=0.1,label='y fit')
ax[0].set_xlabel('Radius Focal Plane [mm]')
ax[0].set_ylabel('Sky Angle/Focal Plane [arcsec/mm]')
ax[0].legend()

h = ax[1].scatter(rfpg,xfpg*(xthetag/xfpg-xratio_fit),s=0.1,label='X')
h = ax[1].scatter(rfpg,yfpg*(ythetag/yfpg-yratio_fit),s=0.1,label='Y')
ax[1].set_xlabel('Radius Focal Plane [mm]')
ax[1].set_ylabel('Sky Angle Residual [arcsec]')
ax[1].legend()

f.tight_layout()


rarr = np.linspace(0.0,1.0,1000)
xrarr = fit_p_x_result(rarr)
dxdr

f,ax = plt.subplots(1,2,figsize=(10,5))
h = ax[0].scatter(rarr*radius_max,xrarr,s=0.1)


# so a 5th order polynomial in r to fit xtheta/xfp works great


f,ax = plt.subplots(1,2,figsize=(8,8))

h = ax[0].scatter(xfpg,yfpg, c=xthetag-xthetag_interp, cmap='RdBu_r',s=1.0)
ax[0].set_xlabel('focal plane x [mm]')
ax[0].set_ylabel('focal plane y [mm]')
ax[0].set_title('X Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[0].set_aspect('equal')


h = ax[1].scatter(xfpg,yfpg, c=ythetag-ythetag_interp, cmap='RdBu_r',s=1.0)
ax[1].set_xlabel('focal plane x [mm]')
ax[1].set_ylabel('focal plane y [mm]')
ax[1].set_title('Y Sky Angle Residual[arcsec]')
add_colorbar(h)
ax[1].set_aspect('equal')

f.tight_layout()


# ## code devel for Wavefront Maps


thx = 0.0
npts = 100
wavelens = [400.,420.,440.,460.,480.,510.,530.,550.]
nwave = len(wavelens)
angle_max = 1.1
za = np.zeros((38,npts,nwave))
zb = np.zeros((38,npts,nwave))
angles = np.linspace(0.0,angle_max,npts)
for j,wavelen in enumerate(wavelens):
    for i,thy in enumerate(tqdm(angles)):
        za[:,i,j] = batoid.zernike(decam, np.deg2rad(thx), np.deg2rad(thy), wavelen*1e-9,
                jmax=37, nx=64, reference='chief')
        zb[:,i,j] = batoid.zernike(decam, np.deg2rad(thx), np.deg2rad(thy), wavelen*1e-9,
                jmax=37, nx=64, reference='mean')


f,ax = plt.subplots(1,1)
for j,wavelen in enumerate(wavelens):
    h = ax.plot(angles,za[3,:,j],'.')
    h = ax.plot(angles,zb[3,:,j],'s')
ax.set_xlabel('Field Angle')
ax.set_ylabel('Z3 [Waves]')
ax.set_title('Blanco+DECam')


## use Galsim/Piff to make stars from these Zernikes and figure out how to use to get stars with correct color dependent positions


wcs = decaminfo.get_nominal_wcs(1)
print(wcs.dudx)


scale = 10.0
newwcs = galsim.AffineTransform(wcs.dudx/scale,wcs.dudy/scale,wcs.dvdx/scale,wcs.dvdy/scale,origin=wcs.origin,world_origin=wcs.world_origin)
print(newwcs)


def make_blank_star(x, y, chipnum, scale=1.,properties={}, stamp_size=19, **kwargs):
    # make a single empty star object at desired x,y,chipnum
    wcs = decaminfo.get_nominal_wcs(chipnum)
    newwcs = galsim.AffineTransform(wcs.dudx/scale,wcs.dudy/scale,wcs.dvdx/scale,wcs.dvdy/scale,origin=wcs.origin,world_origin=wcs.world_origin)
    properties_in = {'chipnum': chipnum}
    properties_in.update(properties)
    star = piff.Star.makeTarget(x=x, y=y, wcs=newwcs, stamp_size=stamp_size, properties=properties_in, **kwargs)
    return star

def make_blank_stars(nx=45,npixels=19,scale=1.0):
    # make a list of blank stars
    rng = np.random.default_rng(123459)
    chiplist =  [1] + list(range(3,62+1))  # omit chipnum=2 which is S30 and is not present for 20140212s2 Wavefronts

    # random version
    #chipnum = rng.choice(chiplist,nstars)
    #pixedge = 20
    #icen = rng.uniform(1+pixedge,2048-pixedge,nstars)   # random pixel position inside CCD
    #jcen = rng.uniform(1+pixedge,4096-pixedge,nstars)

    # grid version
    ny = 2*nx
    nper = nx*ny
    ntot = nper*len(chiplist)
    nstars = ntot

    xv = np.linspace(1, 2047, nx).astype(int)
    yv = np.linspace(1, 4095, ny).astype(int)
    xvs, yvs = np.meshgrid(xv, yv)

    chipnum = np.zeros(ntot)
    icen = np.zeros(ntot)
    jcen = np.zeros(ntot)


    for i,achip in enumerate(chiplist):
        first = i*nper
        last = first + nper
        chipnum[first:last] = achip
        icen[first:last] = xvs.flatten()
        jcen[first:last] = yvs.flatten()


    # fill the blank stars
    blank_stars = []
    for i in range(nstars):
        # make the shell of a Star object
        blank_stars.append(make_blank_star(icen[i],jcen[i],chipnum[i],scale=scale,stamp_size=npixels))

    return blank_stars


optmodel = piff.Optical(template='des_128',gsparams='faster',atmo_type='VonKarman')


stars = make_blank_stars(nx=3,npixels=19,scale=1.0)


stars[1].image


astar = stars[1]

def study(astar):
    astar = stars[1]
    n = len(angles)
    nwl = len(wavelens)
    outstars = {}
    xarr = np.zeros((n,nwl))
    yarr = np.zeros((n,nwl))
    sigarr = np.zeros((n,nwl))
    g1arr = np.zeros((n,nwl))
    g2arr = np.zeros((n,nwl))

    for j,wavelen in enumerate(wavelens):
        for i,thy in enumerate(tqdm(angles)):
            zerns = copy.copy(zb[:,i,j])
            astar.fit.params = optmodel.kwargs_to_params(zernike_coeff=zerns, r0=0.35, L0=1000.0, g1=0.0, g2=0.0)
            model_star = optmodel.draw(astar)
            f,x,y,sig,g1,g2,flag = model_star.hsm  #units are arcsec, arcsec^2 for x,y and sig, using WCS
            xarr[i,j] = x
            yarr[i,j] = y
            sigarr[i,j] = sig
            g1arr[i,j] = g1
            g2arr[i,j] = g2
            outstars[(i,j)] = copy.copy(model_star.image.array)

    return xarr,yarr,sigarr,g1arr,g2arr,outstars


print(zb[2:12,99,0])
print(zb[2:12,99,7])


xarr,yarr,sigarr,g1arr,g2arr,outstars = study(astar)


len(angles)


f,ax = plt.subplots(1,1)
for j,wavelen in enumerate(wavelens):
    h = ax.scatter(angles,yarr[:,j])

print(z2vals[49:52])
print(yarr[49:52])


f,ax = plt.subplots(1,1)
for j,wavelen in enumerate(wavelens):
    h = ax.scatter(angles,g1arr[:,j])

print(z2vals[49:52])
print(yarr[49:52])


# f,ax = plt.subplots(1,1)
# for j,wavelen in enumerate(wavelens):
#     h = ax.scatter(angles,g1arr[:,j])
# 
# print(z2vals[49:52])
# print(yarr[49:52])


# this means that there is still 0.05 arcsec worth of movement in the mean image in the wavefront

# Z2 and Z3 actually reduce the amount of motion of the centroid 

# TODO: get WCS and Wavefront interpolation schemes setup from Batoid maps
# compare maps to Zemax
# GOAL: run a simulation with wavelenth star addition, with both position and 


f,ax = plt.subplots(2,4,figsize=(12,6))
axf = ax.flatten()
for j,wavelen in enumerate(wavelens):
    h = axf[j].imshow(outstars[(99,j)],origin='lower',norm=LogNorm(vmin=1e-5, vmax=0.3))


# # now repeat but looking at a range of angles and wavelengths in g band

# ## Spot diagrams at one location, several wavelengths


def getSpotsatAngle(scope,radius=2.05,wls=[620.e-9,640.e-9],anangle=1.75):
    # Trace a bunch of rays at increasing field angles.
    # Get their mean focal plane position in mm.
    raylist = []
    for i,wl in enumerate(tqdm(wls)):
        rays = batoid.RayVector.asPolar(
              optic=scope,
              outer=radius - 1e-8,
              wavelength=wl,  
              theta_y=np.deg2rad(anangle),  # just move out in the x-direction.
              theta_x=0.,
              # nrad=60, naz=360 # Medium number of rays
              nrad=200, naz=1200, # Large number of rays
              # nrad=600, naz=3600 # Huge number of rays
              projection='gnomonic'
        )
        scope.trace(rays)

        raylist.append(rays)        

    return raylist


wavelens


raylist = getSpotsatAngle(decam,wls=np.array(wavelens)*1.0e-9,anangle=1.0,radius=2.0)


print(len(raylist))


f,ax = plt.subplots(1,1,figsize=(10,10))

for i,rays in enumerate([raylist[0],raylist[-1]]):

    w = ~rays.vignetted

    if i==0:
        xmean = np.mean(rays.x[w])
        ymean = np.mean(rays.y[w])

    h = ax.scatter(rays.x[w]-xmean,rays.y[w]-ymean,s=0.1,alpha=0.5,label='%d' % (wavelens[i]))

ax.set_aspect('equal')
ax.legend(loc='lower left')
ax.set_title('DECam Spot digrams, Field=1.0 deg, Batoid model')


f,ax = plt.subplots(1,1,figsize=(8,8))

for i,rays in enumerate(raylist):

    w = ~rays.vignetted

    if i==0:
        xmean = np.mean(rays.x[w])
        ymean = np.mean(rays.y[w])

    h = ax.hist((rays.y[w]-ymean)*1.0e6,bins=100,range=(-60,60),histtype='step',label='%d' % (wavelens[i]))

ax.set_xlabel('Relative Y position [microns]')
ax.legend()
ax.set_title('DECam Focal Plane Position, Field=1.0deg, Batoid model')


# # now repeat for LSST


