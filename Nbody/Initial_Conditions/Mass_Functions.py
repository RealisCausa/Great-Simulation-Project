import numpy as np

def powerlaw_sample(N, m_min, m_max, alpha, seed=None):

    if not 0 < m_min < m_max:
        raise ValueError("Invalid mass limits")

    rng =np.random.default_rng(seed)

    u = rng.random(N)

    if np.isclose(alpha, 1):
        return m_min * (m_max / m_min)**u
    
    q = 1 - alpha

    return (m_min**q + u * (m_max**q - m_min**q)**(1/q))

def powerlaw_integral(m_min, m_max, alpha):

    if np.isclose(alpha, 1):
        return np.log(m_max / m_min)
    
    q = 1 - alpha

    return (m_max**q - m_min**q) / q

def kroupa_imf(N, m_min=0.08, m_max=100, seed=None):

    if not 0.08 <= m_min < 0.5 < m_max:

        raise ValueError("Mass limits must span the 0.5 Msun break")
    
    rng =np.random.default_rng(seed)

    I1 = powerlaw_integral(m_min, 0.5, 1.3)

    I2 = 0.5 * powerlaw_integral(0.5, m_max, 2.3)

    p1 = I1 / (I1 + I2)

    low = rng.random(N) < p1

    masses = np.empty(N)

    masses[low] = powerlaw_sample(low.sum(), m_min, 0.5, 1.3, seed=rng)

    masses[~low] = powerlaw_sample((~low).sum(), 0.5, m_max, 2.3, seed=rng)

    return masses
