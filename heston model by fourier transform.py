import numpy as np
from scipy.integrate import quad



# Heston Characteristic Function


def heston_cf(u, S0, v0, r, kappa, theta, sigma, rho, T):

    i = 1j

    d = np.sqrt((rho * sigma * i * u - kappa)**2 +
                sigma**2 * (i * u + u**2))

    g = (kappa - rho * sigma * i * u - d) / \
        (kappa - rho * sigma * i * u + d)

    C = (r * i * u * T +
         (kappa * theta / sigma**2) *
         ((kappa - rho * sigma * i * u - d) * T
          - 2 * np.log((1 - g * np.exp(-d * T)) / (1 - g))))

    D = ((kappa - rho * sigma * i * u - d) / sigma**2) * \
        ((1 - np.exp(-d * T)) /
         (1 - g * np.exp(-d * T)))

    return np.exp(C + D * v0 + i * u * np.log(S0))



# Probability P1


def P1(S0, K, v0, r, kappa, theta, sigma, rho, T):

    phi_minus_i = heston_cf(
        -1j, S0, v0, r, kappa, theta, sigma, rho, T
    )

    def integrand(u):

        i = 1j

        numerator = np.exp(-i * u * np.log(K)) * \
                    heston_cf(u - i,
                              S0, v0, r,
                              kappa, theta,
                              sigma, rho, T)

        denominator = i * u * phi_minus_i

        return np.real(numerator / denominator)

    integral, _ = quad(integrand, 0, 100)

    return 0.5 + integral / np.pi



# Probability P2

def P2(S0, K, v0, r, kappa, theta, sigma, rho, T):

    def integrand(u):

        i = 1j

        numerator = np.exp(-i * u * np.log(K)) * \
                    heston_cf(u,
                              S0, v0, r,
                              kappa, theta,
                              sigma, rho, T)

        denominator = i * u

        return np.real(numerator / denominator)

    integral, _ = quad(integrand, 0, 100)

    return 0.5 + integral / np.pi



# Heston European Call Price


def heston_call_price(S0, K, v0,
                      r,
                      kappa,
                      theta,
                      sigma,
                      rho,
                      T):

    p1 = P1(S0, K, v0,
            r, kappa, theta,
            sigma, rho, T)

    p2 = P2(S0, K, v0,
            r, kappa, theta,
            sigma, rho, T)

    return S0 * p1 - K * np.exp(-r * T) * p2



# Example


S0 = 100
K = 100
T = 1.0

r = 0.05

v0 = 0.04
kappa = 2.0
theta = 0.04
sigma = 0.30
rho = -0.70

price = heston_call_price(
    S0, K, v0,
    r,
    kappa,
    theta,
    sigma,
    rho,
    T
)

print("Heston Fourier Price =", price)
