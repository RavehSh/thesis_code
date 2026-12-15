""" Proteome dynamics following
'Dynamic proteome trade-offs regulate bacterial cell
size and growth in fluctuating nutrient'
By Kratz & Banerjee.
environments"""

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.pyplot import title
from scipy import optimize

from ProteomeSim.paths import OUT_ROOT

AN = 1e-3
AT = 1e-4
kt0 = 2.6
kn_low, kn_high = 4.8, 10
pR_min, pR_max = 0.049, 0.55
mu_ns, mu_X = 0, 0
alpha, beta = 4.5, 1.1  # actually gamma*(alpha,beta)

f = lambda a: 1/(1 + (a/AN)**2)
f_prime = lambda a: -2*a/AN**2/(1 + (a/AN)**2)**2
g = lambda a: (a/AT)**2/(1 + (a/AT)**2)
g_prime = lambda a: 2*a/AT**2/(1 + (a/AT)**2)**2

def _f_R(a, pR_max=None):
    # pR_max param shadows the module global of the same name, so the default
    # must be fetched via globals() explicitly -- lets callers pass a per-cell/
    # time-varying pR_max (e.g. a dynamic fU(t)) without mutating the global.
    if pR_max is None:
        pR_max = globals()['pR_max']
    return (-f_prime(a)*g(a)*pR_max + f(a)*g_prime(a)*pR_min)/(-f_prime(a)*g(a) + f(a)*g_prime(a))


def _f_X(a, pR_max=None):
    if pR_max is None:
        pR_max = globals()['pR_max']
    return alpha*(pR_max - _f_R(a, pR_max)) + beta


_kn0 = lambda c: kn_high if c else kn_low
_kn = lambda c, a: _kn0(c)*f(a)
_kt = lambda a: kt0*g(a)

_Jt = lambda a, pR: _kt(a)*(pR - pR_min)
_kappa = lambda a, pR: _Jt(a, pR) - mu_ns


def a_step_implicit(pR, a, c, dt, pR_max=None, n_iters=10):
    """Backward (implicit) Euler step for a: solves x = a + dt*dAdt(x) for the new
    a via bisection, instead of using dAdt at the start (forward Euler) or a
    start-point linearization (exponential Euler -- both let a overshoot past 0
    into the mirror-unstable a<0 branch under fast pR_max(t) forcing; see
    CLAUDE.md gotcha). For a>0 and pR in [pR_min, pR_max] (an invariant of the
    dynamics), dAdt(x) is strictly decreasing in x, so G(x) = x - a - dt*dAdt(x)
    is strictly increasing and has a unique root, provably bracketed in (0, U)
    with U = a + dt*dAdt(0): G(0) = -a - dt*dAdt(0) < 0 since dAdt(0) =
    kn0*(pR_max-pR) > 0, and G(U) = dt*(dAdt(0)-dAdt(U)) > 0 since dAdt is
    largest at 0. Bisection therefore can never overshoot past a=0."""
    if pR_max is None:
        pR_max = globals()['pR_max']
    lo = np.zeros_like(a)
    hi = a + dt*dAdt(pR, 0, lo, c, pR_max=pR_max)
    for _ in range(n_iters):
        mid = 0.5*(lo + hi)
        below = mid - a - dt*dAdt(pR, 0, mid, c, pR_max=pR_max) < 0
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return 0.5*(lo + hi)


def dpR_dt(pR, a):
    return _Jt(a, pR)*(_f_R(a) - pR)


def dpX_dt(pR, pX, a):
    return _Jt(a, pR)*(_f_X(a) - pX) - (mu_X - mu_ns)*pX


def dAdt(pR, pX, a, c, pR_max=None):
    if pR_max is None:
        pR_max = globals()['pR_max']
    return _kn(c, a)*(pR_max - pR) - _kt(a)*(pR - pR_min) + mu_ns
    # return _kn(c, a) * (pR_max + beta - pR-pX) - _kt(a) * (pR - pR_min) + mu_ns


def dXdt(a, pR, X, V):
    return _f_X(a)*(_kappa(a, pR) + mu_ns)*V - mu_X*X


def dVdt(a, pR, V):
    return _kappa(a, pR)*V


def c_t(t: float) -> bool:
    return 0 <= t <= 4


def steady_state_func(x, nutrition: bool):
    """
    nutrition: False (low) / True (High)
    x[0]=a, x[1]=pR
    function for calculating a,pR values at steady state.
    returns the difference between R production and pR
    """
    a, pR = x[0], x[1]
    return [_f_R(a) - pR, dAdt(pR, 0, a, nutrition)]  # calculate steady state at low nutrition


def get_initial_values(nutrition: bool = False):
    """
    calculate steady_state initial values for a,pR.
    nutrition: False (low) / True (High)
    returns: a,pR
    """
    root = optimize.fsolve(steady_state_func, x0=[1e-5, 0.3], args=(nutrition,))  # initial guess
    return [root[0], root[1]]


def simulate(init_state):
    t = np.linspace(-2, 6, 80000)
    dt = t[1] - t[0]
    a0, pR0, X0, V0 = init_state  # todo unnecessary initial value
    a0, pR0 = get_initial_values()

    a = np.zeros_like(t)
    pR = np.zeros_like(t)
    pX = np.zeros_like(t)
    fR = np.zeros_like(t)
    fX = np.zeros_like(t)
    X = np.zeros_like(t)
    V = np.zeros_like(t)
    kappa = np.zeros_like(t)
    a[0] = a0
    pR[0] = pR0
    pX[0] = 0.3
    fR[0] = _f_R(a0)
    fX[0] = _f_X(a0)
    X[0] = X0
    V[0] = V0
    kappa[0] = _kappa(a0, pR0)

    for i in range(1, len(t)):
        a[i] = a[i - 1] + dt*dAdt(pR[i - 1], pX[i - 1], a[i - 1], c_t(t[i - 1]))
        pR[i] = pR[i - 1] + dt*dpR_dt(pR[i - 1], a[i - 1])
        pX[i] = pX[i - 1] + dt*dpX_dt(pR[i - 1], pX[i - 1], a[i - 1])
        fR[i] = _f_R(a[i])
        fX[i] = _f_X(a[i])
        X[i] = X[i - 1] + dt*dXdt(a[i - 1], pR[i - 1], X[i - 1], V[i - 1])
        V[i] = V[i - 1] + dt*dVdt(a[i - 1], pR[i - 1], V[i - 1])
        kappa[i] = _kappa(a[i], pR[i])

    # plt.plot(t, fR)
    # plt.plot(t, pR)
    # ax0 = plt.subplot()
    # ax0.plot(t, a, color='blue')
    # ax0.set_ylabel('A', color='blue')
    # ax0.set_xlabel('t')
    # #
    # ax1 = ax0.twinx()
    # ax1.plot(t, fR, color='red')
    # ax1.set_ylabel('$\kappa$', color='red')
    # plt.show()

    return pd.DataFrame({"a": a, "pR": pR, "pX": pX, "fR": fR, "fX": fX, "X": X, "V": V, "Kappa": kappa})


def simulate_with_noise(init_state, nutrition_func=c_t):
    t = np.linspace(-2, 0, 1000)
    dt = t[1] - t[0]
    a0, pR0, X0, V0 = init_state  # todo unnecessary initial value
    a0, pR0 = get_initial_values(nutrition=nutrition_func(t[0]))

    a = np.zeros_like(t)
    pR = np.zeros_like(t)
    pX = np.zeros_like(t)
    fR = np.zeros_like(t)
    fX = np.zeros_like(t)
    X = np.zeros_like(t)
    V = np.zeros_like(t)
    kappa = np.zeros_like(t)
    a[0] = a0
    pR[0] = pR0
    pX[0] = 0.3
    fR[0] = _f_R(a0)
    fX[0] = _f_X(a0)
    X[0] = X0
    V[0] = V0
    kappa[0] = _kappa(a0, pR0)

    for i in range(1, len(t)):
        # Here the noise comes into the picture
        pR_eff = pR[i - 1] - np.random.normal(0, 0.15)
        a[i] = a[i - 1] + dt*dAdt(pR[i - 1], pX[i - 1], a[i - 1], nutrition_func(t[i - 1]))
        pR[i] = pR[i - 1] + dt*dpR_dt(pR_eff, a[i - 1])
        pX[i] = pX[i - 1] + dt*dpX_dt(pR_eff, pX[i - 1], a[i - 1])
        fR[i] = _f_R(a[i])
        fX[i] = _f_X(a[i])
        X[i] = X[i - 1] + dt*dXdt(a[i - 1], pR_eff, X[i - 1], V[i - 1])
        V[i] = V[i - 1] + dt*dVdt(a[i - 1], pR_eff, V[i - 1])
        kappa[i] = _kappa(a[i], pR[i])

    # plt.plot(t, fR)
    # plt.plot(t, pR)
    # ax0 = plt.subplot()
    # ax0.plot(t, a, color='blue')
    # ax0.set_ylabel('A', color='blue')
    # ax0.set_xlabel('t')
    # #
    # ax1 = ax0.twinx()
    # ax1.plot(t, fR, color='red')
    # ax1.set_ylabel('$\kappa$', color='red')
    # plt.show()

    return pd.DataFrame({"a": a, "pR": pR, "pX": pX, "fR": fR, "fX": fX, "X": X, "V": V, "Kappa": kappa})


def simulate_and_plot_simpsons_paradox():
    """Recreate the colorful graph from the elife review"""
    global pR_max

    fUs = [0.005, 0.01, 0.037, 0.073, 0.108, 0.144]
    colours = ["blue", "green", "cyan", "orange", "red", "purple"]
    ks = np.zeros_like(fUs)
    AUs = np.zeros_like(fUs)
    pR_max0 = pR_max
    for i, fU in enumerate(fUs):
        pR_max = pR_max0 - fU
        a, pR = get_initial_values()
        k = _kappa(a, pR)
        ks[i] = k
        AUs[i] = ks[i]*fU

        # plot variance inside strain:
        k_var = np.linspace(0.7, 1.3, 7)*k
        AU_var = fU*k_var
        plt.plot(AU_var, k_var, marker='o', linestyle="-", markersize=5, color=colours[i])

    # plt.plot(fUs, ks)
    # plt.title("k vs. fU")
    # plt.show()

    plt.plot(AUs, ks, marker='o', linestyle="-", markersize=10, color="black")
    plt.title("k vs. AU")
    plt.ylabel("growth rate $\kappa$")
    plt.xlabel("Gene activity $A_U$")

    labels = [f"$f_U$={x}" for x in fUs] + ["Population line"]
    plt.legend(labels)
    out_path = OUT_ROOT / "Simpsons paradox dynamic fU" / "static_fU"
    plt.savefig(out_path)
    plt.show()


def main():
    simulate_and_plot_simpsons_paradox()

    df_low = simulate_with_noise([0, 0, 0, 0], nutrition_func=lambda t: False)
    df_high = simulate_with_noise([0, 0, 0, 0], nutrition_func=lambda t: True)
    pR_low, kappa_low = df_low["pR"], df_low["Kappa"]
    pR_high, kappa_high = df_high["pR"], df_high["Kappa"]

    plt.plot(kappa_low, pR_low, '.', color="blue")
    plt.plot(kappa_high, pR_high, '.', color="red")
    plt.show()

    # a_low, pR_low = get_initial_values(False)
    # a_high, pR_high = get_initial_values(True)
    #
    # k_low = _kappa(a=a_low, pR=pR_low)
    # k_high = _kappa(a=a_high, pR=pR_high)
    #
    # plt.plot([pR_low, pR_high], [k_low, k_high], marker='o', linestyle="-", markersize=5, color="black")
    # plt.show()


if __name__ == "__main__":
    main()
