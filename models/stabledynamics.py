import logging
import math

import torch
import torch.nn.functional as F
from torch import nn
from . import pendulum_energy
from . import mountaincar_energy
logger = logging.getLogger(__file__)

#
# From StableDynamics.ipynb; Zico Kolter
#

# You can use this to compensate for numeric error:
VERIFY = False
V_SCALE = 0.01

global V_WRAP, SCALE_FX
V_WRAP = False
SCALE_FX = False

class Dynamics(nn.Module):
    def __init__(self, fhat, V, alpha=0.0, mode="standard_v"):
        super().__init__()
        self.fhat = fhat
        self.V = V
        self.alpha = alpha
        self.mode = mode
        
        # Only update V grad state if we're starting in frozen mode
        if mode == "frozen_v":
            self._freeze_v_parameters()

    def update_training_mode(self, new_mode):
        """Switch training mode and handle V parameter freezing/unfreezing when needed"""
        if new_mode == self.mode:
            return  # No change needed
            
        old_mode = self.mode
        self.mode = new_mode
        
        # Explicitly handle freezing/unfreezing
        if new_mode == "frozen_v":
            self._freeze_v_parameters()
            logger.info(f"Switched from {old_mode} to {new_mode} - V parameters are now FROZEN")
        elif new_mode == "standard_v":
            self._unfreeze_v_parameters()
            logger.info(f"Switched from {old_mode} to {new_mode} - V parameters are now UNFROZEN")
        else:
            raise ValueError(f"Unknown training mode: {new_mode}. Use 'frozen_v' or 'standard_v'")

    def _freeze_v_parameters(self):
        """Explicitly freeze all V parameters - no gradient updates will occur"""
        for param in self.V.parameters():
            param.requires_grad = False
        logger.debug("V parameters explicitly FROZEN")

    def _unfreeze_v_parameters(self):
        """Explicitly unfreeze all V parameters - gradient updates will occur"""
        for param in self.V.parameters():
            param.requires_grad = True
        logger.debug("V parameters explicitly UNFROZEN")

    def forward(self, x):
        fx = self.fhat(x)
        if SCALE_FX:
            fx = fx / fx.norm(p=2, dim=1, keepdim=True).clamp(min=1.0)

        # Frozen V mode: Return unconstrained dynamics (V is not used)
        if self.mode == "frozen_v":
            return fx

        # Standard V mode: Apply stability constraints using V
        Vx = self.V(x)
        gV = torch.autograd.grad([a for a in Vx], [x], create_graph=True, only_inputs=True)[0]
        # gV = gV + torch.randn_like(gV) * 0.5 # TODO: this should make the gradients noisy, REMOVE after the experiment
        
        temp_eps = 0.0 # TODO: this is a hack to "relax" the stability constraint, meaning that energy can increase a bit (when the value is above 0). The goal here is to avoid biasing the dynamics towards decreasing energy too much.
        numerator = (gV * fx).sum(dim=1) + self.alpha * Vx[:, 0] - temp_eps
        correction = F.relu(numerator) / (gV**2).sum(dim=1)
        rv = fx - gV * correction[:, None]
        # rv = fx - gV * (F.relu((gV*fx).sum(dim=1) + self.alpha*Vx[:,0])/(gV**2).sum(dim=1))[:,None]

        if VERIFY:
            # Verify that rv has no positive component along gV.
            # This helps us catch:
            #   (1) numeric error in the symbolic gradient calculation, and
            #   (2) Violation of the Lyapunov function when Euler integration is used.
            verify = (gV * rv).sum(dim=1)
            num_violation = len([v for v in verify if v > 0]) # (1)
            new_V = self.V(x + V_SCALE * rv)
            if (new_V > Vx).any(): # (2)
                err = sorted([v for v in (new_V - Vx).detach().cpu().numpy().ravel() if v > 0], reverse=True)
                logger.warn(f"V increased by: {err[:min(5, len(err))]} (total {len(err)}; upward grad {num_violation});")

        return rv
class ICNN(nn.Module):
    def __init__(self, layer_sizes, activation=F.relu_):
        super().__init__()
        self.W = nn.ParameterList([nn.Parameter(torch.Tensor(l, layer_sizes[0])) 
                                   for l in layer_sizes[1:]])
        self.U = nn.ParameterList([nn.Parameter(torch.Tensor(layer_sizes[i+1], layer_sizes[i]))
                                   for i in range(1,len(layer_sizes)-1)])
        self.bias = nn.ParameterList([nn.Parameter(torch.Tensor(l)) for l in layer_sizes[1:]])
        self.act = activation
        self.reset_parameters()
        logger.info(f"Initialized ICNN with {self.act} activation")

    def reset_parameters(self):
        # copying from PyTorch Linear
        for W in self.W:
            nn.init.kaiming_uniform_(W, a=5**0.5)
        for U in self.U:
            nn.init.kaiming_uniform_(U, a=5**0.5)
        for i,b in enumerate(self.bias):
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.W[i])
            bound = 1 / (fan_in**0.5)
            nn.init.uniform_(b, -bound, bound)

    def forward(self, x):
        z = F.linear(x, self.W[0], self.bias[0])
        z = self.act(z)

        for W,b,U in zip(self.W[1:-1], self.bias[1:-1], self.U[:-1]):
            z = F.linear(x, W, b) + F.linear(z, F.softplus(U)) / U.shape[0]
            z = self.act(z)

        return F.linear(x, self.W[-1], self.bias[-1]) + F.linear(z, F.softplus(self.U[-1])) / self.U[-1].shape[0]



class ReHU(nn.Module):
    """ Rectified Huber unit"""
    def __init__(self, d):
        super().__init__()
        self.a = 1/d
        self.b = -d/2

    def forward(self, x):
        return torch.max(torch.clamp(torch.sign(x)*self.a/2*x**2,min=0,max=-self.b),x+self.b)

class MakePSD(nn.Module):
    def __init__(self, f, n, eps=0.01, d=1.0):
        super().__init__()
        self.f = f
        self.zero = torch.nn.Parameter(f(torch.zeros(1,n)), requires_grad=False)
        self.eps = eps
        self.d = d
        self.rehu = ReHU(self.d)

    def forward(self, x):
        smoothed_output = self.rehu(self.f(x) - self.zero)
        quadratic_under = self.eps*(x**2).sum(1,keepdim=True)
        return smoothed_output + quadratic_under # TODO: add bias

class ConvexQuadratic(nn.Module):
    """Convex quadratic function: V(x) = x^T Q x + b^T x + c where Q is PSD"""
    def __init__(self, input_dim):
        super().__init__()
        # Cholesky factor L such that Q = L^T L (ensures positive definite)
        self.L = nn.Parameter(torch.randn(input_dim, input_dim) * 0.1)
        self.b = nn.Parameter(torch.zeros(input_dim))
        self.c = nn.Parameter(torch.zeros(1))
    
    def forward(self, x):
        # Q = L^T L
        Q = self.L.T @ self.L
        # V(x) = x^T Q x + b^T x + c
        quadratic = (x @ Q * x).sum(dim=1, keepdim=True)
        linear = (x @ self.b).unsqueeze(1)
        return quadratic + linear + self.c

class PosDefICNN(nn.Module):
    def __init__(self, layer_sizes, eps=0.1, negative_slope=0.05):
        super().__init__()
        self.W = nn.ParameterList([nn.Parameter(torch.Tensor(l, layer_sizes[0])) 
                                   for l in layer_sizes[1:]])
        self.U = nn.ParameterList([nn.Parameter(torch.Tensor(layer_sizes[i+1], layer_sizes[i]))
                                   for i in range(1,len(layer_sizes)-1)])
        self.eps = eps
        self.negative_slope = negative_slope
        self.reset_parameters()

    def reset_parameters(self):
        # copying from PyTorch Linear
        for W in self.W:
            nn.init.kaiming_uniform_(W, a=5**0.5)
        for U in self.U:
            nn.init.kaiming_uniform_(U, a=5**0.5)

    def forward(self, x):
        z = F.linear(x, self.W[0])
        F.leaky_relu_(z, negative_slope=self.negative_slope)

        for W,U in zip(self.W[1:-1], self.U[:-1]):
            z = F.linear(x, W) + F.linear(z, F.softplus(U))*self.negative_slope
            z = F.leaky_relu_(z, negative_slope=self.negative_slope)

        z = F.linear(x, self.W[-1]) + F.linear(z, F.softplus(self.U[-1]))
        return F.relu(z) + self.eps*(x**2).sum(1)[:,None]

def loss(Ypred, Yactual, X):
    # Force smoothness in V:
    # penalty for new_V being larget than old V:
    Vloss = torch.tensor(0)
    if SMOOTH_V:
        V = model.V
        # Successor to X:
        succ_X = (X + V_SCALE * Yactual).detach()
        if V_WRAP:
            while torch.any(succ_X < -math.pi):
                succ_X[succ_X < -math.pi] = succ_X[succ_X < -math.pi] + 2 * math.pi
            while torch.any(succ_X >= math.pi):
                succ_X[succ_X >= math.pi] = succ_X[succ_X >= math.pi] - 2 * math.pi
            succ_X.requires_grad_()

        Vloss = (V(succ_X) - V(X)).clamp(min=0).mean()

    l2loss = ((Ypred - Yactual)**2).mean()

    return (l2loss + SMOOTH_V * Vloss, l2loss, Vloss)

global model, SMOOTH_V
model = None
SMOOTH_V = 0

def loss_flatten(l):
    return l

def loss_labels():
    return ["loss", "l2", "V"]

def summary(*a, **kw):
    pass

def configure(props):
    logger.info(props)
    lsd = int(props["latent_space_dim"])
    logger.info(f"Set latent space dimenson to {lsd}")

    h_dim = int(props["h"]) if "h" in props else 100
    ph_dim = int(props["hp"]) if "hp" in props else 40
    logger.info(f"Set hidden layer size to {h_dim} and hidden layer in projection to {ph_dim}")

    if "scale_fx" in props and props["scale_fx"] not in ["false", "False"]:
        logger.info(f"Scaling fx to prevent errors from too-large steps in Euler integration")
        SCALE_FX = True

    # # The function to learn TODO: revert from tanh to relu or leaky relu or prelu
    # fhat = nn.Sequential(nn.Linear(lsd, h_dim), nn.Tanh(),
    #                     nn.Linear(h_dim, h_dim), nn.Tanh(),
    #                     nn.Linear(h_dim, lsd))
    

    # The function to learn
    fhat = nn.Sequential(nn.Linear(lsd, h_dim), nn.ReLU(),
                        nn.Linear(h_dim, h_dim), nn.ReLU(),
                        nn.Linear(h_dim, lsd))

    ## The convex function to project onto:
    projfn_eps = float(props["projfn_eps"]) if "projfn_eps" in props else 0.01
    pendulum_n =   int(props["pendulum_n"]) if "pendulum_n" in props else None
    if "projfn" in props:
        if props["projfn"] == "PSICNN":
            V = PosDefICNN([lsd, ph_dim, ph_dim, 1], eps=projfn_eps, negative_slope=0.3)
        elif props["projfn"] == "ICNN":
            V = ICNN([lsd, ph_dim, ph_dim, 1])
        elif props["projfn"] == "PSD":
            V = MakePSD(ICNN([lsd, ph_dim, ph_dim, 1]), lsd, eps=projfn_eps, d=1.0)
        elif props["projfn"] == "PSD-REHU":
            V = MakePSD(ICNN([lsd, ph_dim, ph_dim, 1], activation=ReHU(float(props["rehu"]) if "rehu" in props else 0.01)), lsd, eps=projfn_eps, d=1.0)
        elif props["projfn"] == "NN-REHU":
            seq = nn.Sequential(
                    nn.Linear(lsd, ph_dim,), nn.ReLU(),
                    nn.Linear(ph_dim, ph_dim), nn.ReLU(),
                    nn.Linear(ph_dim, 1), ReHU(float(props["rehu"]) if "rehu" in props else 0.01))
            V = MakePSD(seq, lsd, eps=projfn_eps, d=1.0)
        elif props["projfn"] == "EndPSICNN":
            V = nn.Sequential(nn.Linear(lsd, ph_dim, bias=False), nn.LeakyReLU(),
                nn.Linear(ph_dim, lsd, bias=False), nn.LeakyReLU(),
                PosDefICNN([lsd, ph_dim, ph_dim, 1], eps=projfn_eps, negative_slope=0.3))
        elif props["projfn"] == "NN":
            V = nn.Sequential(
                    nn.Linear(lsd, ph_dim,), nn.ReLU(),
                    nn.Linear(ph_dim, ph_dim), nn.ReLU(),
                    nn.Linear(ph_dim, 1))
        elif props["projfn"] == "ConvexQuadratic":
            V = ConvexQuadratic(lsd)
            logger.info(f"Using ConvexQuadratic with input_dim={lsd}")
        elif props["projfn"] == "ActualPendulumEnergy":
            V = pendulum_energy.pendulum_energy(n=pendulum_n)
        elif props["projfn"] == "ActualMountainCarEnergy":
            V = mountaincar_energy.mountaincar_energy()
            logger.info("Using ActualMountainCarEnergy as V function")
        elif props["projfn"] == "ActualMountainCarEnergyScaled":
            V = mountaincar_energy.mountaincar_energy_scaled_torch
            logger.info(f"Using ActualMountainCarEnergyScaled (scale={mountaincar_energy.MOUNTAINCAR_ENERGY_SCALE}) as V function")
        elif props["projfn"] == "NoisyActualPendulumEnergy":
            # Get noise parameters from props
            noise_std = float(props.get("noise_std", 5000.0))
            clip_min = float(props.get("clip_min", -99990.0))
            clip_max = float(props.get("clip_max", 99990.0))
            V = pendulum_energy.noisy_pendulum_energy(n=pendulum_n, noise_std=noise_std, 
                                  clip_min=clip_min, clip_max=clip_max)
            logger.info(f"Using NoisyActualPendulumEnergy with noise_std={noise_std}, "
                       f"clip_min={clip_min}, clip_max={clip_max}")
        elif props["projfn"] == "FullyRandomV":
            noise_std = 35.0
            V = pendulum_energy.fully_random_energy(n=pendulum_n, max_noise_std=noise_std)
            logger.info(f"Using FullyRandomV with max_noise_std={noise_std}")
        else:
            logger.error(f"Projected function {props['projfn']} does not exist")

    logger.info(f"Set Lyapunov function to {V} with param eps={projfn_eps}, n={pendulum_n}")

    alpha = float(props["a"]) if "a" in props else 0
    logger.info(f"Set alpha to {alpha}")

    global SMOOTH_V, V_WRAP
    if "wrap" in props:
        V_WRAP = True

    if "smooth_v" in props:
        SMOOTH_V = float(props["smooth_v"])
        logger.info(f"Set smooth_v loss coeff to {SMOOTH_V}")
        if V_WRAP:
            logger.warning("V_WRAP IS SET; smoothing of V will wrap from -pi to pi")

    # Two-phase training support  
    mode = props.get("mode", "standard_v")  # Default to standard_v mode
    if mode not in ["frozen_v", "standard_v"]:
        raise ValueError(f"Invalid mode: {mode}. Use 'frozen_v' or 'standard_v'")
    logger.info(f"Set initial training mode to {mode}")
    
    global model
    model = Dynamics(fhat, V, alpha=alpha, mode=mode)
