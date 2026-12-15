import numpy as np
import matplotlib.pyplot as plt

# Degradation rate, in units of 1/hr
mu1 = 0.3
mu2 = 0.3
mu_ns = 0.3
D1, D2 = 0.09, 46

##### 2class #########
# mu1 = 0.3
# mu2 = 0.3
# mu_ns = 0.3
# D1, D2 = 0.09, 46


def f2(p1):
    a = 25
    # a = 1.5
    b = 12
    return D1 + (D2 - D1)*p1**b/(a**b + p1**b)


def dp1_dt(k, p1, mu1, fu):
    return (k + mu_ns)*fu - (k + mu1)*p1


def dp2_dt(k, p1, p2):
    # return (k + mu_ns)*f2(p1)
    # return (f2(p1) - p2)
    return (k + mu_ns)*f2(p1) - (k + mu2)*p2


def simulate(stop_time, dt, fU):
    delta1 = 0.1    # 2class
    # delta1 = 0.17
    delta2 = 0.001

    t = np.linspace(0, stop_time, int(stop_time/dt) + 1)
    # signals
    c1 = np.zeros_like(t)
    c2 = np.zeros_like(t)
    dc2dt = np.zeros_like(t)
    k = np.ones_like(t)*0.7 # 2class
    # noise
    np.random.seed(42)  #2class
    n1 = np.random.randn(len(t))
    n2 = np.random.randn(len(t))

    c1[0] = fU
    # c1[0] = k[0]*fU/(k[0] + mu1)
    c2[0] = f2(c1[0])

    for i in range(len(t) - 1):
        c1[i + 1] = c1[i] + dt*(dp1_dt(k[i], c1[i], mu1, fU)+delta1*c1[i]) + np.sqrt(2*delta1*dt)*n1[i]*c1[i]
        # c1[i + 1] = c1[i] + dt*dp1_dt(k[i], c1[i], mu1, fU)
        #   c1_ito[i + 1] = c1_ito[i] + dt*(-(c1_ito[i] - mu)) + np.sqrt(2*delta1*dt)*c1_ito[i]*n1[i]
        dc2dt[i] = dp2_dt(k[i], c1[i], c2[i])
        c2[i + 1] = c2[i] + dc2dt[i]*dt+ np.sqrt(2*delta2*dt)*n2[i]*c2[i]
        # c2[i + 1] = c2[i] + dc2dt[i]*dt
    dc2dt[-1] = dp2_dt(k[-1], c1[-1], c2[-1])
    return t, c1, c2, dc2dt, k


def main():
    t, c1, c2, dc2dt, k = simulate(60, 0.004, 13.7)     # for retrieving 2class results
    plt.plot(t, c1, color='green')
    plt.plot(t, c2, color='blue',linestyle='--')
    plt.legend(["Class 1","Class 2"])
    plt.show()
    A2 = dc2dt + k*c2
    plt.plot(t, A2, color='green')
    plt.title("Class 2 Activity")
    plt.show()


if __name__ == '__main__':
    main()
