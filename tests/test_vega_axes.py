"""Robustness axes for the Vega sweeps: extra dephasing and a filter model error."""
import numpy as np

from sim import coords as C
from sim.closed_loop import simulate
from sim.laws import Offset
from sim.params import Plant

from .helpers import random_states


def test_dephasing_decays_even_coherence():
    """rho_{00,11} decays as exp(-4 gamma t) under L_i = sqrt(gamma) Z_i, u = 0.

    On the even sector ZZ acts as the identity, so the parity measurement and
    the omega ZZ drift leave rho_{00,11} unchanged, and the path is
    deterministic. Each dephasing channel multiplies the coherence by
    exp(-2 gamma t). The Rouchon-Ralph map is first order in dt, so the
    error at dt = 1e-4, gamma = 0.1, t = 2 is 7.2e-5 relative (7.9 times
    smaller than at dt = 1e-3, so first order).
    """
    gamma, T, dt = 0.1, 2.0, 1e-4
    psi = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho0 = np.repeat(np.outer(psi, psi.conj())[None], 4, axis=0)

    class Zero:
        def reset(self, n):
            pass

        def __call__(self, x):
            return np.zeros((x.shape[0], 4))

    res = simulate(rho0, Zero(), Plant(gamma_deph=gamma), T=T, dt=dt, seed=1)
    got = res.rho_final[:, 0, 3].real
    want = 0.5 * np.exp(-4 * gamma * T)
    assert np.abs(got / want - 1).max() < 1e-4, got


def test_zero_dephasing_is_unchanged():
    """gamma_deph = 0 takes the old code path: results equal the default plant."""
    rho0 = random_states(16, seed=5)
    a = simulate(rho0, Offset(2.0), Plant(), T=1.0, dt=1e-3, seed=7)
    b = simulate(rho0, Offset(2.0), Plant(gamma_deph=0.0), T=1.0, dt=1e-3, seed=7)
    assert np.array_equal(a.rho_final, b.rho_final)


def test_dephasing_keeps_state_physical():
    rho0 = random_states(32, seed=8)
    res = simulate(rho0, Offset(2.0), Plant(gamma_deph=0.1), T=2.0, dt=1e-3, seed=9,
                   check_physical=True)
    assert res.max_trace_err < 1e-12
    assert res.min_eig > -1e-12


def test_filter_model_default_equals_plant_model():
    """prm_obs = None uses the plant parameters: same result as passing them."""
    rho0 = random_states(16, seed=2)
    a = simulate(rho0, Offset(2.0), Plant(), T=1.0, dt=1e-3, seed=3, rho_hat0=rho0.copy())
    b = simulate(rho0, Offset(2.0), Plant(), T=1.0, dt=1e-3, seed=3, rho_hat0=rho0.copy(),
                 prm_obs=Plant())
    assert np.array_equal(a.rho_final, b.rho_final)
    assert np.abs(a.est_err).max() < 1e-12


def test_wrong_filter_model_separates_estimate():
    """A filter with the wrong omega drifts away from the true state."""
    rho0 = random_states(16, seed=2)
    res = simulate(rho0, Offset(2.0), Plant(), T=2.0, dt=1e-3, seed=3, rho_hat0=rho0.copy(),
                   prm_obs=Plant(omega=0.6))
    assert res.est_err[-1].max() > 1e-3
