import numpy as np


def heston_mc_call(
    S0,
    K,
    T,
    r,
    kappa,
    theta,
    sigma,
    rho,
    v0,
    n_steps=252,
    n_paths=100000
):
    """
    Monte Carlo pricing of a European call option
    under the Heston stochastic volatility model.
    """

    dt = T / n_steps

    
    S = np.full(n_paths, S0, dtype=float)
    v = np.full(n_paths, v0, dtype=float)

    for _ in range(n_steps):

        
        Z1 = np.random.normal(size=n_paths)
        Z = np.random.normal(size=n_paths)

        
        Z2 = rho * Z1 + np.sqrt(1 - rho**2) * Z

        
        v_pos = np.maximum(v, 0)

        v = (
            v
            + kappa * (theta - v_pos) * dt
            + sigma * np.sqrt(v_pos) * np.sqrt(dt) * Z1
        )

        
        S = S * np.exp(
            (r - 0.5 * v_pos) * dt
            + np.sqrt(v_pos) * np.sqrt(dt) * Z2
        )

    
    payoff = np.maximum(S - K, 0)

   
    price = np.exp(-r * T) * np.mean(payoff)

    
    stderr = (
        np.exp(-r * T)
        * np.std(payoff, ddof=1)
        / np.sqrt(n_paths)
    )

    return price, stderr



price, se = heston_mc_call(
    S0=100,
    K=100,
    T=1.0,
    r=0.05,
    kappa=2.0,
    theta=0.04,
    sigma=0.3,
    rho=-0.7,
    v0=0.04,
    n_steps=252,
    n_paths=100000
)

print("European Call Price =", price)
print("Standard Error      =", se)
