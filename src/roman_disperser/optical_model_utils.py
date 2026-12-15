"""
Utilities for Roman Optical Model

Adapted from an earlier version of the GDPS optical model's utilities,
https://github.com/RomanSpaceTelescope/GDPS_optical_model
(roman_gdps_optical_model/optical_model_utils.py, by Vihang Mehta, SSC/IPAC);
see docs/optical_model.md, "Provenance of the class-based model".
"""

import warnings

import numpy as np
import pandas as pd

from matplotlib.patches import Rectangle
from numpy.polynomial.polynomial import polyval2d


class RomanDetectorCoordinates:
    """
    Helper class to handle all the coordinate transformations for WFI

    ``chip_distortion`` (optional, per SCA; ``distortion`` is accepted as an
    alias) maps the pre-flight pixel grid of the optical model onto the
    in-flight one, as in the ``detector_model`` block of the GDPS in-flight
    optical model (https://github.com/RomanSpaceTelescope/GDPS_optical_model).
    Two forms are read:

    * ``xdist_ij_coeff``, ``ydist_ij_coeff`` (forward) and
      ``xdist_inv_ij_coeff``, ``ydist_inv_ij_coeff`` (inverse): 2D
      polynomials in the normalised offsets ``u = (x - crpix1) / naxis1``,
      ``v = (y - crpix2) / naxis2``, ``x' = crpix1 + naxis1 * sum_ij
      C[i, j] u^i v^j`` (and y);
    * ``Aff_coeff`` (2x2) and ``dpx_coeff`` (2): an affine map about the
      reference pixel.

    Both are held internally as normalised polynomials
    (:meth:`distortion_coeffs`), which is what the JAX payload uses. SCA
    pixel positions returned by the ``convert_*`` methods are in-flight
    (distorted) positions unless ``distortion=False``.
    """

    def __init__(
        self,
        naxis1,
        naxis2,
        crpix1,
        crpix2,
        pos_angle_detector,
        pixel_scale,
        plate_scale,
        xy_centers,
        chip_distortion=None,
        distortion=None,
    ):  # pylint: disable=too-many-positional-arguments
        ### Basic parameters
        self.naxis1 = naxis1
        self.naxis2 = naxis2
        self.crpix1 = crpix1
        self.crpix2 = crpix2
        self.pos_angle_detector = pos_angle_detector
        self.pixel_scale = pixel_scale
        self.plate_scale = plate_scale
        self.xy_centers = xy_centers
        if chip_distortion is not None and distortion is not None:
            raise ValueError("Give the SCA distortion as chip_distortion or "
                             "distortion, not both")
        self.chip_distortion = (chip_distortion if chip_distortion is not None
                                else distortion)
        self.distortion = self.chip_distortion          # the older name

        if isinstance(self.xy_centers, dict):
            ### Convert the dictionary of (x,y) centers to a table
            self.sca_list = np.array(
                sorted(list(self.xy_centers.keys())),
                dtype=int,
            )
            self.xy_centers_tbl = pd.DataFrame(
                self.xy_centers, index=["x", "y"]
            ).T
        elif isinstance(self.xy_centers, pd.DataFrame):
            self.sca_list = self.xy_centers.index.to_numpy()
            self.xy_centers_tbl = self.xy_centers
        else:
            raise Exception("Provide xy_centers as a dict or pd.Dataframe")

        ### Define the Polygons for each SCA
        self.sca_polygons = self.define_sca_polygons()

        ### Per-SCA distortion as normalised polynomials (None: no distortion)
        self._dist = {
            int(sca): self._normalise_distortion(sca)
            for sca in self.sca_list
        }

    def get_sca_center(self, sca):
        """
        Returns the center(s) for given SCAs
        """
        xcen = self.xy_centers_tbl.loc[sca, "x"]
        ycen = self.xy_centers_tbl.loc[sca, "y"]
        if len(np.atleast_1d(sca)) > 1:
            return xcen.to_numpy(), ycen.to_numpy()
        else:
            return xcen, ycen

    def define_sca_polygons(
        self, lw=2, facecolor="none", edgecolor="k", alpha=0.9, zorder=10
    ):  # pylint: disable=too-many-positional-arguments
        """
        Defines the SCA locations on the MPA (in mm) and their sizes (in pix)
        """
        sca_polygons = {}
        for sca in self.sca_list:

            xy_cen = self.xy_centers_tbl.loc[sca]
            xy_vrt = np.array(xy_cen) - (
                self.crpix1 / self.plate_scale,
                self.crpix2 / self.plate_scale,
            )
            dx = self.naxis1 / self.plate_scale
            dy = self.naxis2 / self.plate_scale

            sca_polygons[sca] = Rectangle(
                xy_vrt,
                dx,
                dy,
                angle=self.pos_angle_detector,
                rotation_point="center",
                lw=lw,
                facecolor=facecolor,
                edgecolor=edgecolor,
                alpha=alpha,
                zorder=zorder,
            )
        return sca_polygons

    def calculate_fpa_pos(
        self,
        ra,
        dec,
        pointing_ra,
        pointing_dec,
        pointing_pa,
        *,
        focal_pa=0,
        va_scale_factor=1.0,
    ):  # pylint: disable=too-many-positional-arguments
        """Project (ra, dec) onto a tangent plane at a reference pointing.

        Uses the gnomonic (tangent-plane) projection with an optional
        position-angle rotation and focal plane rotation, divided by the
        velocity-aberration scale.

        Parameters
        ----------
        ra, dec : array_like
            Right ascension and declination of the source(s) in degrees.
        pointing_ra, pointing_dec : float
            Reference point (field center) in degrees.
        pointing_pa : float, optional
            Position angle in degrees, measured East of North (default 0).
        focal_pa : float, optional
            Physical orientation of the focal plane coordinate system in
            degrees, measured East of North relative to the telescope
            (default 0). When using the Roman WFI's pa_aperture, this is
            set to 0 degrees.
        va_scale_factor : float, optional
            Velocity-aberration scale ``k`` (``meta.velocity_aberration.
            scale_factor``); the result is divided by it (default 1: no
            aberration).

        Returns
        -------
        x, y : ndarray
            Focal-plane coordinates in degrees.  With PA=0 and focal_pa=0,
            x points East and y points North.

        Notes
        -----
        The JAX functions (``optical_model_jax.get_fpa_pos`` and friends)
        default to ``focal_pa = FOCAL_PA_DEG = -60`` for pointings given as a
        V3 position angle; this method keeps the reader's default of 0.
        ``optical_model_jax.l2_pointing`` returns the WFI_CEN pointing of an
        L2 file with ``focal_pa = 0`` and its ``va_scale_factor``.

        With ``focal_pa = 0`` this is GDPS's ``calculate_fpa_pos``
        (``calc_pointing.sky_to_field``). ``focal_pa`` and
        ``va_scale_factor`` are keyword-only: GDPS passes the scale as the
        sixth positional argument, which here would be ``focal_pa``.
        """
        # Convert everything to radians
        ra_rad = np.deg2rad(np.asarray(ra, dtype=float))
        dec_rad = np.deg2rad(np.asarray(dec, dtype=float))
        ra0 = np.deg2rad(pointing_ra)
        dec0 = np.deg2rad(pointing_dec)
        pa = np.deg2rad(-(pointing_pa + focal_pa))

        # ------------------------------------------------------------------
        # Step 1 + 2a: Shift RA so the reference point is at RA = 0,
        # then convert to 3D Cartesian coordinates on the unit sphere.
        # ------------------------------------------------------------------
        da = ra_rad - ra0  # relative RA
        cos_dec = np.cos(dec_rad)
        x = cos_dec * np.cos(da)
        y = cos_dec * np.sin(da)
        z = np.sin(dec_rad)

        # ------------------------------------------------------------------
        # Step 2b: Rotate about the y-axis by angle = dec0 - pi/2
        # to bring the reference point (which is now at dec=dec0, RA=0)
        # to the North Pole.
        #
        # The rotation angle is  theta_y = dec0 - pi/2, so:
        #   cos(theta_y) =  cos(dec0 - pi/2) =  sin(dec0)
        #   sin(theta_y) =  sin(dec0 - pi/2) = -cos(dec0)
        # ------------------------------------------------------------------
        sin_dec0 = np.sin(dec0)
        cos_dec0 = np.cos(dec0)

        # Apply R_y(dec0 - pi/2):
        #   x' =  cos(theta_y) * x + sin(theta_y) * z =  sin(dec0)*x - cos(dec0)*z
        #   y' =  y                                     (unchanged)
        #   z' = -sin(theta_y) * x + cos(theta_y) * z =  cos(dec0)*x + sin(dec0)*z
        xr = sin_dec0 * x - cos_dec0 * z
        yr = y
        zr = cos_dec0 * x + sin_dec0 * z

        # ------------------------------------------------------------------
        # Step 3: Gnomonic projection onto the tangent plane at the pole.
        # The y-axis rotation leaves yr pointing East, and xr points -Dec.
        # So to get xi=East, eta=North:
        #   xi  =  yr / zr   (East)
        #   eta = -xr / zr   (North)
        # ------------------------------------------------------------------
        xi = yr / zr
        eta = -xr / zr

        # ------------------------------------------------------------------
        # Step 4: Rotate by -(PA + focal_pa).
        # The FPA is oriented at (PA + focal_pa) on the sky. To transform
        # from sky to FPA, we apply the inverse: -(PA + focal_pa).
        # The matrix [cos, sin; -sin, cos] rotates N toward E for positive
        # angles.
        # ------------------------------------------------------------------
        cos_pa = np.cos(pa)
        sin_pa = np.sin(pa)
        x_out = cos_pa * xi + sin_pa * eta
        y_out = -sin_pa * xi + cos_pa * eta

        # Convert from radians to degrees
        # Step 5: velocity aberration scales focal-plane angles by 1/k.
        inv_k = 1.0 / va_scale_factor
        return np.rad2deg(x_out) * inv_k, np.rad2deg(y_out) * inv_k

    def get_pa_rotation(self, pa):
        """
        Returns the rotation matrix for given rotation pa
        Units are in 'deg'
        """
        theta = np.deg2rad(
            pa + 180 - 60
        )  # on-sky PA to focal plane coordinate system
        return np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ]
        )

    def match_pos_to_sca(self, xmpa, ympa):
        """
        SCA number of each MPA position [mm]; 0 for a position in a chip gap.

        Returns an int for scalar input and an int array (one per position)
        otherwise. A position inside two SCA outlines raises ValueError.
        """
        scalar = np.ndim(xmpa) == 0 and np.ndim(ympa) == 0
        xmpa, ympa = np.atleast_1d(xmpa), np.atleast_1d(ympa)
        pos = np.array([xmpa, ympa], dtype=float).T
        cond = np.array(
            [
                self.sca_polygons[sca].contains_points(
                    self.sca_polygons[sca].get_data_transform().transform(pos)
                )
                for sca in self.sca_list
            ],
            dtype=bool,
        )  # [n_sca, n_pos]
        n_hits = cond.sum(axis=0)
        if np.any(n_hits > 1):
            bad = np.flatnonzero(n_hits > 1)
            raise ValueError(f"MPA position(s) {pos[bad].tolist()} lie inside "
                             f"more than one SCA outline")
        sca_list = np.asarray(self.sca_list, dtype=int)
        sca_match = np.where(n_hits == 1, sca_list[np.argmax(cond, axis=0)], 0)
        return int(sca_match[0]) if scalar else sca_match

    def _single_sca(self, xmpa, ympa):
        """The one SCA holding every given MPA position, for ``sca=None``."""
        match = np.atleast_1d(self.match_pos_to_sca(xmpa, ympa))
        if np.any(match == 0):
            raise ValueError("position(s) fall in a chip gap, on no SCA; "
                             "pass sca= explicitly")
        unique = np.unique(match)
        if unique.size > 1:
            raise ValueError(f"positions lie on several SCAs {unique.tolist()}; "
                             f"pass sca= explicitly")
        return int(unique[0])

    def _normalise_distortion(self, sca):
        """Distortion of ``sca`` as normalised polynomials, or None.

        Returns ``{"fwd": (Cx, Cy), "inv": (Cx, Cy)}`` (float64), with
        ``x' = crpix1 + naxis1 * polyval2d(u, v, Cx)`` and likewise y, see
        the class docstring.
        """
        if self.chip_distortion is None:
            return None
        spec = self.chip_distortion.get(int(sca),
                                        self.chip_distortion.get(str(sca)))
        if spec is None:
            warnings.warn(f"No distortion coefficients for SCA {sca}; "
                          f"its positions are not distorted.")
            return None
        poly_keys = ("xdist_ij_coeff", "ydist_ij_coeff")
        inv_keys = ("xdist_inv_ij_coeff", "ydist_inv_ij_coeff")
        if all(spec.get(k) is not None for k in poly_keys):
            if not all(spec.get(k) is not None for k in inv_keys):
                raise ValueError(f"SCA {sca}: polynomial distortion without "
                                 f"its inverse ({', '.join(inv_keys)})")
            as_array = lambda k: np.asarray(spec[k], dtype=float)
            return {"fwd": (as_array(poly_keys[0]), as_array(poly_keys[1])),
                    "inv": (as_array(inv_keys[0]), as_array(inv_keys[1]))}
        if spec.get("Aff_coeff") is not None and spec.get("dpx_coeff") is not None:
            aff = np.asarray(spec["Aff_coeff"], dtype=float)
            d_px = np.asarray(spec["dpx_coeff"], dtype=float)
            aff_inv = np.linalg.inv(aff)
            return {"fwd": self._affine_as_poly(aff, d_px),
                    "inv": self._affine_as_poly(aff_inv, -aff_inv @ d_px)}
        raise ValueError(f"SCA {sca}: unrecognised distortion keys "
                         f"{sorted(spec)}")

    def _affine_as_poly(self, aff, d_px):
        """``x' - crpix = aff @ (x - crpix) + d_px`` as normalised polynomials."""
        n1, n2 = float(self.naxis1), float(self.naxis2)
        cx = np.zeros((2, 2))
        cy = np.zeros((2, 2))
        cx[0, 0], cx[1, 0], cx[0, 1] = d_px[0] / n1, aff[0, 0], aff[0, 1] * n2 / n1
        cy[0, 0], cy[1, 0], cy[0, 1] = d_px[1] / n2, aff[1, 0] * n1 / n2, aff[1, 1]
        return cx, cy

    def distortion_coeffs(self, sca):
        """Normalised distortion polynomials of ``sca`` (see
        :meth:`_normalise_distortion`), or None if it has no distortion."""
        return self._dist[int(sca)]

    def _apply_poly(self, xsca, ysca, coeffs):
        cx, cy = coeffs
        u = (np.asarray(xsca, dtype=float) - self.crpix1) / self.naxis1
        v = (np.asarray(ysca, dtype=float) - self.crpix2) / self.naxis2
        return (polyval2d(u, v, cx) * self.naxis1 + self.crpix1,
                polyval2d(u, v, cy) * self.naxis2 + self.crpix2)

    def apply_chip_distortion(self, xsca, ysca, sca):
        """
        Returns the distorted SCA position [pixel] for a given reference position
        in the SCA [pixel]
        Input: xsca, ysca are pre-flight SCA position, in px, in detector plane (SCA)
        Output: xsca_dist, ysca_dist are the distorted in-flight SCA position, in px
        """
        dist = self._dist[int(sca)]
        if dist is None:
            return xsca, ysca
        return self._apply_poly(xsca, ysca, dist["fwd"])

    def remove_chip_distortion(self, xsca, ysca, sca):
        """
        Returns the undistorted SCA position [pixel] for a given distorted position
        in the SCA [pixel]
        Input: xsca, ysca are distorted SCA position, in px, in detector plane (SCA)
        Output: xsca_undist, ysca_undist are the undistorted pre-flight SCA position, in px
        """
        dist = self._dist[int(sca)]
        if dist is None:
            return xsca, ysca
        return self._apply_poly(xsca, ysca, dist["inv"])

    def convert_sca_to_mpa(self, xsca, ysca, sca, distortion=True):
        """
        Returns MPA position [mm] for reference position in the SCA [pixel]
        Input: xsca, ysca are source position, in px, in detector plane (SCA)
        Output: xmpa, ympa are source position, in mm, in focal plane (MPA)
        """
        if distortion:
            xsca, ysca = self.remove_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        dx = (xsca - self.crpix1) * -1
        dy = ysca - self.crpix2

        xoff = dx / self.plate_scale
        yoff = dy / self.plate_scale

        # Rotation terms might be needed here
        xmpa = xoff + self.xy_centers_tbl.loc[sca, "x"]
        ympa = yoff + self.xy_centers_tbl.loc[sca, "y"]

        return xmpa, ympa

    def convert_mpa_to_sca(self, xmpa, ympa, sca=None, distortion=True):
        """
        Returns SCA position [pixel] for reference position in the MPA [mm]
        Input: xmpa, ympa are source position, in mm, in focal plane (MPA)
        Output: xsca, ysca are source position, in px, in detector plane (SCA)
        """
        if sca is None:
            sca = self._single_sca(xmpa, ympa)

        xcen, ycen = self.get_sca_center(sca=sca)
        xoff = xmpa - xcen
        yoff = ympa - ycen

        # Rotation terms might be needed here
        xrot = xoff * self.plate_scale
        yrot = yoff * self.plate_scale

        xsca = -xrot + self.crpix1
        ysca = yrot + self.crpix2

        if distortion:
            xsca, ysca = self.apply_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        return xsca, ysca

    def convert_sca_to_fpa(self, xsca, ysca, sca, distortion=True):
        """
        Returns FPA position [degree] for reference position in the SCA [px]
        Input: xsca, ysca are source position, in px, in detector plane (SCA)
        Output: xfpa, yfpa are source position, in deg, in focal plane (FPA)
        """
        if distortion:
            xsca, ysca = self.remove_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        dx = (xsca - self.crpix1) * -1
        dy = ysca - self.crpix2

        xcen, ycen = self.get_sca_center(sca=sca)
        xfpa = (xcen * self.plate_scale + dx) * self.pixel_scale / 3600
        yfpa = (ycen * self.plate_scale + dy) * self.pixel_scale / 3600

        return xfpa, yfpa

    def convert_fpa_to_sca(self, xfpa, yfpa, sca=None, distortion=True):
        """
        Returns SCA position [pixel] for reference position in the FPA [degree]
        Input: xfpa, yfpa are source position, in deg, in focal plane (FPA)
        Output: xsca, ysca are source position, in px, in detector plane (SCA)
        """
        if sca is None:
            xmpa, ympa = self.convert_fpa_to_mpa(xfpa=xfpa, yfpa=yfpa)
            sca = self._single_sca(xmpa, ympa)

        xcen, ycen = self.get_sca_center(sca=sca)
        dx = (xfpa * 3600 / self.pixel_scale) - (xcen * self.plate_scale)
        dy = (yfpa * 3600 / self.pixel_scale) - (ycen * self.plate_scale)

        xsca = -dx + self.crpix1
        ysca = dy + self.crpix2

        if distortion:
            xsca, ysca = self.apply_chip_distortion(
                xsca=xsca, ysca=ysca, sca=sca
            )

        return xsca, ysca

    def convert_fpa_to_mpa(self, xfpa, yfpa):

        xmpa = xfpa * 3600 / self.pixel_scale / self.plate_scale
        ympa = yfpa * 3600 / self.pixel_scale / self.plate_scale

        return xmpa, ympa

    def convert_mpa_to_fpa(self, xmpa, ympa):

        xfpa = xmpa * self.plate_scale * self.pixel_scale / 3600
        yfpa = ympa * self.plate_scale * self.pixel_scale / 3600

        return xfpa, yfpa

    def generate_xyfpa_grid(self, npts, custom_slice=None):
        """
        Utility function to generate a grid of (x,y) in FPA coords
        """
        xref_fpa, yref_fpa, ref_sca = [], [], []
        for sca in self.sca_list:

            xref, yref = np.mgrid[
                0 : self.naxis1 : npts * 1j,
                0 : self.naxis2 : npts * 1j,
            ]

            if custom_slice is not None:
                xref = xref[custom_slice, custom_slice]
                yref = yref[custom_slice, custom_slice]

            xyref_fpa = self.convert_sca_to_fpa(
                xsca=xref.ravel(),
                ysca=yref.ravel(),
                sca=sca,
            )
            xref_fpa = np.concatenate([xref_fpa, xyref_fpa[0]])
            yref_fpa = np.concatenate([yref_fpa, xyref_fpa[1]])
            ref_sca = np.concatenate([ref_sca, [sca] * len(xyref_fpa[0])])

        return xref_fpa, yref_fpa, ref_sca


def transform_wl(wl, wl_reference, kind, inverse=False):
    """
    Helper function to transform the wllengths for use in the optical model
    """
    if kind == "linear":
        if not inverse:
            return wl - wl_reference
        else:
            return wl + wl_reference
    elif kind == "log":
        if not inverse:
            return np.log10(wl / wl_reference)
        else:
            return 10**wl * wl_reference
    else:
        raise Exception("Invalid kind provided: choose from 'linear' or 'log'.")
