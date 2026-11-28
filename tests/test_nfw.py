from io import StringIO

# import lenstronomy.Util.param_util as param_util
from astropy.cosmology import FlatLambdaCDM as FlatLambdaCDM_AP
from astropy.cosmology import default_cosmology

# next three imports to get Rs_angle and alpha_Rs in arcsec for lenstronomy
from lenstronomy.Cosmo.lens_cosmo import LensCosmo
from lenstronomy.LensModel.lens_model import LensModel
from utils import lens_test_helper, setup_grids

from caustics.cosmology import FlatLambdaCDM as CausticFlatLambdaCDM
from caustics.lenses import NFW
from caustics.lenses.func.nfw import _f_nfw, _h_nfw, _nfw_F_and_ratio
from caustics.sims import build_simulator
from caustics.backend_obj import backend

import numpy as np
import pytest

h0_default = float(default_cosmology.get().h)
Om0_default = float(default_cosmology.get().Om0)
Ob0_default = float(default_cosmology.get().Ob0)


@pytest.mark.parametrize("mass", [1e8, 1e10, 1e12])
@pytest.mark.parametrize("c", [1.0, 8.0, 20.0])
def test_nfw(sim_source, device, mass, c):
    atol = 1e-5
    rtol = 3e-2
    z_l = backend.as_array(0.1)
    z_s = backend.as_array(0.5)

    if sim_source == "yaml":
        yaml_str = f"""\
        cosmology: &cosmology
            name: cosmo
            kind: FlatLambdaCDM
        lens: &lens
            name: nfw
            kind: NFW
            init_kwargs:
                z_l: {float(z_l)}
                z_s: {float(z_s)}
                cosmology: *cosmology
        """
        with StringIO(yaml_str) as f:
            lens = build_simulator(f)
    else:
        # Models
        cosmology = CausticFlatLambdaCDM(name="cosmo")
        lens = NFW(name="nfw", cosmology=cosmology, z_l=z_l, z_s=z_s)
    lens_model_list = ["NFW"]
    lens_ls = LensModel(lens_model_list=lens_model_list)

    print(lens)

    # Parameters

    thx0 = 0.457
    thy0 = 0.141
    # m = 1e12
    # c = 8.0
    x = backend.as_array([thx0, thy0, mass, c])

    # Lenstronomy
    cosmo = FlatLambdaCDM_AP(H0=h0_default * 100, Om0=Om0_default, Ob0=Ob0_default)
    lens_cosmo = LensCosmo(z_lens=z_l.item(), z_source=z_s.item(), cosmo=cosmo)
    Rs_angle, alpha_Rs = lens_cosmo.nfw_physical2angle(M=mass, c=c)

    # lenstronomy params ['Rs', 'alpha_Rs', 'center_x', 'center_y']
    kwargs_ls = [
        {"Rs": Rs_angle, "alpha_Rs": alpha_Rs, "center_x": thx0, "center_y": thy0}
    ]

    lens_test_helper(
        lens,
        lens_ls,
        x,
        kwargs_ls,
        atol,
        rtol,
        shear_egregious=True,  # not why match is so bad
        device=device,
    )


def test_runs(sim_source, device):
    z_l = backend.as_array(0.1)
    z_s = backend.as_array(0.5)
    if sim_source == "yaml":
        yaml_str = f"""\
        cosmology: &cosmology
            name: cosmo
            kind: FlatLambdaCDM
        lens: &lens
            name: nfw
            kind: NFW
            init_kwargs:
                z_l: {float(z_l)}
                z_s: {float(z_s)}
                cosmology: *cosmology
        """
        with StringIO(yaml_str) as f:
            lens = build_simulator(f)
    else:
        # Models
        cosmology = CausticFlatLambdaCDM(name="cosmo")
        lens = NFW(name="nfw", cosmology=cosmology, z_l=z_l, z_s=z_s)
    lens.to(device=device)
    # Parameters

    thx0 = 0.457
    thy0 = 0.141
    mass = 1e12
    rs = 8.0
    x = backend.as_array([thx0, thy0, mass, rs])

    thx, thy, thx_ls, thy_ls = setup_grids(device=device)

    Psi = lens.potential(thx, thy, x)
    assert backend.all(backend.isfinite(Psi))
    alpha = lens.reduced_deflection_angle(thx, thy, x)
    assert backend.all(backend.isfinite(alpha[0]))
    assert backend.all(backend.isfinite(alpha[1]))
    kappa = lens.convergence(thx, thy, x)
    assert backend.all(backend.isfinite(kappa))


def _nfw_series_reference(x):
    """F(x) and f(x) / (x^2 - 1) from their series in w = x^2 - 1, in float64."""
    w = (x - 1) * (x + 1)
    k = np.arange(80)[:, None]
    F = np.sum((-w) ** k / (2 * k + 1), axis=0)
    ratio = np.sum((-w) ** k / (2 * k + 3), axis=0)
    return F, ratio


@pytest.mark.parametrize("dtype, rtol", [("float32", 2e-5), ("float64", 1e-12)])
def test_nfw_helpers_near_scale_radius(device, dtype, rtol):
    # Regression test for #399: f(x) / (x^2 - 1) and h(x) used to be NaN at
    # x = 1 and wrong by up to ~2x within 1e-6 of it (and by >1% in float32
    # within ~1e-3 of it).
    t = np.geomspace(1e-9, 0.06, 300)
    x = backend.as_array(
        np.concatenate([1 - t[::-1], [1.0], 1 + t]),
        dtype=getattr(backend, dtype),
        device=device,
    )
    x_np = backend.to_numpy(x).astype(np.float64)  # the inputs after rounding
    F_ref, ratio_ref = _nfw_series_reference(x_np)

    _, ratio = _nfw_F_and_ratio(x)
    assert np.allclose(backend.to_numpy(ratio), ratio_ref, rtol=rtol, atol=0)
    assert np.allclose(
        backend.to_numpy(_f_nfw(x)), (x_np - 1) * (x_np + 1) * ratio_ref, rtol=rtol
    )
    h_ref = np.log(x_np / 2) + F_ref
    assert np.allclose(backend.to_numpy(_h_nfw(x)), h_ref, rtol=rtol, atol=0)


def test_nfw_helpers_gradient_at_scale_radius(device):
    x = backend.as_array(
        [1 - 1e-3, 1.0, 1 + 1e-3], dtype=backend.float64, device=device
    )

    def total(x):
        return backend.sum(_nfw_F_and_ratio(x)[1])

    grad = backend.to_numpy(backend.grad(total)(x))
    # d/dx of sum_k (-w)^k / (2k + 3) at w = x^2 - 1 = 0 is -2/5.
    assert np.all(np.isfinite(grad))
    assert np.isclose(grad[1], -0.4, rtol=1e-12)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nfw_convergence_smooth_through_scale_radius(device, dtype):
    dt = getattr(backend, dtype)
    cosmology = CausticFlatLambdaCDM(name="cosmo")
    lens = NFW(
        name="nfw",
        cosmology=cosmology,
        z_l=backend.as_array(0.5, dtype=dt),
        z_s=backend.as_array(1.0, dtype=dt),
    )
    lens.to(device=device, dtype=dt)
    params = backend.as_array([0.0, 0.0, 1e13, 8.0], dtype=dt, device=device)
    # The scale radius of this lens is about 7.4 arcsec.
    theta = backend.as_array(np.linspace(7.0, 8.0, 2001), dtype=dt, device=device)
    kappa = backend.to_numpy(lens.convergence(theta, backend.zeros_like(theta), params))
    assert np.all(np.isfinite(kappa))
    assert np.all(np.diff(kappa) < 0)
