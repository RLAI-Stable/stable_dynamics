import numpy as np

import torch
from sympy import Dummy, lambdify, srepr, symbols
from sympy.core.function import AppliedUndef
from sympy.core.sympify import sympify
from sympy.physics import mechanics
from sympy.physics.vector import Vector
from sympy.printing.printer import Printer

try:
    import sympy2torch
except ImportError:
    from . import sympy2torch

import logging
logger = logging.getLogger(__name__)

def pendulum_energy(n=1, lengths=1, masses=1, include_gpe=True, include_ke=True):
    # Generalized coordinates and velocities
    # (in this case, angular positions & velocities of each mass) 
    q = mechanics.dynamicsymbols('q:{0}'.format(n))
    u = mechanics.dynamicsymbols('u:{0}'.format(n))

    # mass and length
    m = symbols('m:{0}'.format(n))
    l = symbols('l:{0}'.format(n))

    # gravity and time symbols
    g, t = symbols('g,t')

    #--------------------------------------------------
    # Step 2: build the model using Kane's Method

    # Create pivot point reference frame
    A = mechanics.ReferenceFrame('A')
    P = mechanics.Point('P')
    Origin = P
    P.set_vel(A, 0)

    gravity_direction = -A.x

    # lists to hold particles, forces, and kinetic ODEs
    # for each pendulum in the chain
    particles = []
    forces = []

    gpe = []
    ke = []

    cartVel = 0.0
    cartPos = 0.0

    for i in range(n):
        # Create a reference frame following the i^th mass
        Ai = A.orientnew('A' + str(i), 'Axis', [q[i], A.z])
        Ai.set_ang_vel(A, u[i] * A.z)

        # Create a point in this reference frame
        Pi = P.locatenew('P' + str(i), l[i] * Ai.x)
        Pi.v2pt_theory(P, A, Ai)

        # Create a new particle of mass m[i] at this point
        Pai = mechanics.Particle('Pa' + str(i), Pi, m[i])
        particles.append(Pai)

        # Calculate the cartesian position and velocity:
        # cartPos += l[i] * q[i]
        pos = Pi.pos_from(Origin)

        ke.append(1/n * Pai.kinetic_energy(A))
        gpe.append(m[i] * g * (Pi.pos_from(Origin) & gravity_direction))

        P = Pi


    # lengths and masses
    if lengths is None:
        lengths = np.ones(n) / n
    lengths = np.broadcast_to(lengths, n)
    masses = np.broadcast_to(masses, n)

    # Fixed parameters: gravitational constant, lengths, and masses
    parameters = [g] + list(l) + list(m)
    parameter_vals = [9.81] + list(lengths) + list(masses)

    # define symbols for unknown parameters
    unknowns = [Dummy() for i in q + u]
    unknown_dict = dict(zip(q + u, unknowns))

    # create functions for numerical calculation
    total_energy = 0
    if include_gpe:
        total_energy += (sum(gpe)).subs(zip(parameters, parameter_vals))
    if include_ke:
        total_energy += (sum( ke)).subs(zip(parameters, parameter_vals))

    total_energy_func = sympy2torch.sympy2torch(total_energy)

    minimum_energy = total_energy_func(**fixvalue(n, torch.tensor([[0.]*2*n]))).detach()
    return lambda inp: (total_energy_func(**fixvalue(n, inp)) - minimum_energy.to(inp)).unsqueeze(1)

def fixvalue(n, value):
    keys = [f"q{i}_t" for i in range(n)] + [f"u{i}_t" for i in range(n)]
    rv = {}
    for i in range(2*n):
        if isinstance(value, list):
            rv[keys[i]] = value[i]
        else:
            rv[keys[i]] = value[:,i]
    return rv

def noisy_pendulum_energy(n=1, lengths=1, masses=1, include_gpe=True, include_ke=True,
                               noise_std=4000.0, clip_min=-9999.0, clip_max=9999.0):
    # Note: despite this adding noise to the energy output, the gradient of this function
    # with respect to the input is still the gradient of the true energy function,
    # because the noise is independent of the input.
    base_energy = pendulum_energy(n, lengths, masses, include_gpe, include_ke)
    
    def noisy_energy(inp):
        base = base_energy(inp)
        noise = torch.randn_like(base) * noise_std
        if clip_min is not None or clip_max is not None:
            noise = torch.clamp(noise, clip_min, clip_max)
        return base * 0.00000000001 + noise
    
    return noisy_energy


def fully_random_energy(n=1, max_noise_std=100.0):
    """
    Creates a V function that returns pure random noise with random standard deviation.
    The STD is randomly chosen between 0 and max_noise_std on each call.
    
    Args:
        n: Number of pendulum links (not used, kept for API consistency)
        max_noise_std: Maximum standard deviation of the random noise
    
    Returns:
        Function that takes input tensor and returns random noise with random STD
    """
    def random_energy(inp):
        # Generate random STD between 0 and max_noise_std on each call
        random_std = torch.rand(1, device=inp.device, dtype=inp.dtype) * max_noise_std
        # Create random noise that inherits gradient properties from input
        noise = torch.randn(inp.shape[0], 1, device=inp.device, dtype=inp.dtype) * random_std
        # Make sure output requires grad if input does (for autograd.grad to work)
        if inp.requires_grad:
            # Create a tensor that depends on input but is essentially random
            # We multiply by a very small factor so input has minimal effect
            return noise + inp[:, :1] * 0.000001
        else:
            return noise
    
    return random_energy

if __name__ == "__main__":
    n = 1
    efunc = pendulum_energy(n)

    # Test this!
    print(efunc(torch.tensor([[0., 0., 0., 0.]])))
    print(efunc(torch.tensor([[ np.pi/2,  np.pi/2, 0., 0.]])))
    print(efunc(torch.tensor([[-np.pi/2, -np.pi/2, 0., 0.]])))
    print(efunc(torch.tensor([[ np.pi  ,  np.pi  , 0., 0.]])))

    print("Noisy")
    noisy_efunc = noisy_pendulum_energy(n=n, noise_std=50.0, clip_min=-90.0, clip_max=90.0)
    print(noisy_efunc(torch.tensor([[0., 0., 0., 0.]])))
    print(noisy_efunc(torch.tensor([[ np.pi/2,  np.pi/2, 0., 0.]])))
    print(noisy_efunc(torch.tensor([[-np.pi/2, -np.pi/2, 0., 0.]])))
    print(noisy_efunc(torch.tensor([[ np.pi  ,  np.pi  , 0., 0.]])))


    print()

    print(efunc(torch.tensor([[0., 0.,  1.,  0.]])))
    print(efunc(torch.tensor([[0., 0., -1.,  0.]])))
    print(efunc(torch.tensor([[0., 0.,  1.,  1.]])))
    print(efunc(torch.tensor([[0., 0., -1., -1.]])))

    print()

    print(efunc(torch.tensor([[ np.pi/2,       0, 0., 0.]])))
    print(efunc(torch.tensor([[ np.pi/2,       0, .1, 0.]])))
    print(efunc(torch.tensor([[       0, np.pi/2, 0., 0.]])))
    print(efunc(torch.tensor([[ np.pi/96, np.pi/2, 0., 0.]])))
    print(efunc(torch.tensor([[-np.pi/96, np.pi/2, 0., 0.]])))
