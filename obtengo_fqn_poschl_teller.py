"""
Adaptación para Potencial de Pöschl-Teller usando PINNs
Basado en obtengo_fqn_base_optimized.py

Potencial: V(x) = -sech²(x)  con V₀=1, a=1
Cambio de variable: y = tanh(x), y ∈ [-1, +1]

Ecuación transformada CON CONDICIONES DE FRONTERA INTEGRADAS:
(1-y²) d²ϕ/dy² - 2y(1-iw) dϕ/dy + [(1-2iw-2w²)/2] ϕ = 0

Multiplicada por (1-y²):
(1-y²)² d²ϕ/dy² - 2y(1-iw)(1-y²) dϕ/dy + [(1-2iw-2w²)/2](1-y²) ϕ = 0

═══════════════════════════════════════════════════════════════
CORRECCIONES RESPECTO A LA VERSIÓN ANTERIOR:

FIX 1 — Bug w_no = 0 dentro del minibatch loop
         Se inicializa FUERA del loop, en la sección de pesos.

FIX 2 — Barrera bilateral (ventana)
         Se añade L_c_lower para evitar que Im(ω) se pase de largo.
         Se estima el target usando el espaciado de modos conocidos.

FIX 3 — Scheduling de pesos gradual
         En vez de matar las barreras en epoch 15k, se reducen
         gradualmente en 3 fases. Las barreras NUNCA se apagan
         completamente para N≥2.

FIX 4 — Protección de Re(ω)
         Se añade L_re_floor que penaliza Re(ω) < floor_val,
         evitando el colapso a la rama espuria Re(ω) → 0.

FIX 5 — QNMs() usa promedio del último 10%
         En vez de argmin(loss_total), que puede apuntar a una
         época temprana con ω en un modo inferior.

FIX 6 — known_im_qnms debe incluir TODOS los modos previos
         (se documenta; el fix real está en main_poschl_teller.py)
═══════════════════════════════════════════════════════════════
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import grad
import matplotlib.pyplot as plt
import time
from tqdm import tqdm
import math
import os
from contextlib import nullcontext


def get_device():
    """Detecta el mejor dispositivo disponible."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Usando GPU: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("✓ Usando Apple Silicon GPU (MPS)")
    else:
        device = torch.device("cpu")
        print("✓ Usando CPU")
    return device

DEVICE = get_device()
dtype = torch.float32 if DEVICE.type == 'cuda' else torch.float64
torch.set_default_dtype(dtype)

if DEVICE.type == 'cuda':
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

FONT_SIZE = 15
plt.rc('font', size=FONT_SIZE)
plt.rc('axes', titlesize=FONT_SIZE)
plt.rc('axes', labelsize=FONT_SIZE)
plt.rc('legend', fontsize=FONT_SIZE)


class mySin(torch.nn.Module):
    """Activación seno optimizada."""
    def forward(self, input):
        return torch.sin(input)


class FFNN_Optimized(torch.nn.Module):
    """
    Red neuronal para Pöschl-Teller QNMs.

    Arquitectura de ω igual al código original de agujeros negros:
    ω₁ y ω₂ son los PESOS de capas lineales 1→1 sin bias,
    aplicadas a constantes (+1 y -1). Esto los optimiza a través
    del mecanismo de capas en lugar de como parámetros libres.

    Entrada: y ∈ [-1, +1]
    Salida: [ψ_real, ψ_imag]
    """
    def __init__(self, D_hid):
        super().__init__()
        self.actF = mySin()

        # ω como pesos de capas lineales (sin bias) — igual al original
        self.omega1in = nn.Linear(1, 1, bias=False)
        self.omega2in = nn.Linear(1, 1, bias=False)

        # Capas de la red — entrada: [y, ω₁, ω₂]
        self.Lin_1 = nn.Linear(3, D_hid)
        self.Lin_2 = nn.Linear(D_hid, D_hid)
        self.Lin_3 = nn.Linear(D_hid, D_hid)
        self.Lin_4 = nn.Linear(D_hid, D_hid)
        self.out   = nn.Linear(D_hid, 2)

        self._init_weights()

    def _init_weights(self):
        """Inicialización Xavier para las capas ocultas."""
        for m in [self.Lin_1, self.Lin_2, self.Lin_3, self.Lin_4, self.out]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, y):
        """
        Args:
            y: coordenada y ∈ [-1, +1], shape (batch_size, 1)
        Returns:
            out   : [ψ_real, ψ_imag], shape (batch_size, 2)
            omega1: escalar — Re(ω)
            omega2: escalar — Im(ω)
        """
        # Evaluar ω en constantes (+1 y -1) para extraer sus valores
        ones = torch.ones_like(y)
        omega1_expanded = self.omega1in(ones)          # shape (batch, 1)
        omega2_expanded = self.omega2in(-ones)         # shape (batch, 1)

        # Concatenar entrada: [y, ω₁, ω₂]
        x = torch.cat([y, omega1_expanded, omega2_expanded], dim=1)

        # Capas ocultas
        x = self.actF(self.Lin_1(x))
        x = self.actF(self.Lin_2(x))
        x = self.actF(self.Lin_3(x))
        x = self.actF(self.Lin_4(x))
        out = self.out(x)

        # Devolver ω como escalares (igual que antes, compatible con el resto)
        return out, omega1_expanded[0], omega2_expanded[0]


def Perturbation_Equation_PoschlTeller(y, psi1, psi2, omega1, omega2):
    """
    Ecuación (2.27) multiplicada por (1-y²):
    (1-y²) ϕ'' - 2y(1-iω) ϕ' - [(1-2iω-2ω²)/2] ϕ = 0
    """
    psi_complex = torch.complex(psi1, psi2)

    grad_outputs = torch.ones_like(psi1)
    psi1_dy = grad([psi1], [y], grad_outputs=grad_outputs,
                   create_graph=True, retain_graph=True)[0]
    psi2_dy = grad([psi2], [y], grad_outputs=grad_outputs,
                   create_graph=True, retain_graph=True)[0]

    psi1_ddy = grad([psi1_dy], [y], grad_outputs=grad_outputs,
                    create_graph=True, retain_graph=True)[0]
    psi2_ddy = grad([psi2_dy], [y], grad_outputs=grad_outputs,
                    create_graph=True)[0]

    psi_dy  = torch.complex(psi1_dy,  psi2_dy)
    psi_ddy = torch.complex(psi1_ddy, psi2_ddy)

    omega = torch.complex(omega1, omega2)

    y_c      = torch.complex(y,          torch.zeros_like(y))
    factor_y2_c = torch.complex(1 - y**2, torch.zeros_like(y))

    # Término 1: (1-y²) ϕ''
    term1 = factor_y2_c * psi_ddy

    # Término 2: -2y(1-iω) ϕ'
    term2 = -2 * y_c * (1 - 1j * omega) * psi_dy

    # Término 3: -[(1-2iω-2ω²)/2] ϕ
    term3 = -((1 - 2j * omega - 2 * omega**2) / 2) * psi_complex

    residual = term1 + term2 + term3

    Loss_PDE = (residual.abs().pow(2)).mean()

    return Loss_PDE


def L_nontrivial(psi1, psi2, eps=1e-6):
    """
    Pérdida no-trivial para evitar solución ψ ≡ 0.
    Penaliza cuando |ψ|² es muy pequeño.
    """
    psi_mag_sq = psi1**2 + psi2**2
    psi_mean_sq = psi_mag_sq.mean()
    Loss_nontriv = 1.0 / (psi_mean_sq + eps)
    return Loss_nontriv


def Training_Points_Optimized(grid, y0, yf, sig=0.5, clamp_eps=1e-6, device=None):
    """Generación de puntos de entrenamiento optimizada para GPU."""
    if device is None:
        device = grid.device
    
    delta_y = (grid[1] - grid[0]).abs()
    noise = delta_y * torch.randn_like(grid) * sig
    y = (grid + noise).clone()
    
    lo = y0 + clamp_eps
    hi = yf - clamp_eps
    y = torch.clamp(y, min=lo, max=hi)
    
    y[0] = lo
    y[-1] = hi
    
    return y

def L_excite(psi1, psi2, y):
    """
    Penaliza soluciones poco oscilantes.
    Sin target inventado — simplemente maximiza |dψ/dy|².
    """
    grad_outputs = torch.ones_like(psi1)
    psi1_dy = grad([psi1], [y], grad_outputs=grad_outputs,
                   create_graph=True, retain_graph=True)[0]
    psi2_dy = grad([psi2], [y], grad_outputs=grad_outputs,
                   create_graph=True, retain_graph=True)[0]
    
    dy_mean = psi1_dy.pow(2).mean() + psi2_dy.pow(2).mean()
    
    return 1.0 / (dy_mean + 1e-6)


def L_c(omega2, c2, a=20.0):
    """
    Barrera sigmoide SUPERIOR: fuerza Im(w) < c₂
    (penaliza si omega2 > c2, es decir, si no ha bajado lo suficiente)

    w₂ >> c₂  →  L_c ≈ 1   (penalización alta)
    w₂ << c₂  →  L_c ≈ 0   (sin penalización)
    """
    return -torch.sigmoid(a * (c2 - omega2)) + 1


# ═══════════════════════════════════════════════════════════════
# FIX 2 — NUEVAS FUNCIONES DE PÉRDIDA
# ═══════════════════════════════════════════════════════════════

def L_c_lower(omega2, lower_bound, a=20.0):
    """
    Barrera sigmoide INFERIOR: fuerza Im(w) > lower_bound
    (penaliza si omega2 se pasa demasiado hacia abajo)

    Comportamiento:
        w₂ >> lower_bound  →  L ≈ 0   (sin penalización, está arriba)
        w₂ << lower_bound  →  L ≈ 1   (penalización alta, se pasó)
        w₂ == lower_bound  →  L = 0.5 (zona de transición)
    """
    return torch.sigmoid(a * (lower_bound - omega2))


def L_re_floor(omega1, floor_val=0.15, a=30.0):
    """
    FIX 4 — Protección de Re(ω): penaliza si Re(ω) < floor_val.

    Evita el colapso a la rama espuria donde Re(ω) → 0.
    Para Pöschl-Teller con V₀=1, Re(ω) = 0.5 para todos los modos,
    así que floor_val = 0.15 es conservador.

    Comportamiento:
        Re(ω) >> floor_val  →  L ≈ 0   (OK)
        Re(ω) << floor_val  →  L ≈ 1   (penalización)
    """
    return torch.sigmoid(a * (floor_val - omega1))


def L_nodes(psi1, psi2, y, target_nodes, a=10.0):
    """
    Pérdida diferenciable de conteo de nodos.

    Aproxima el número de cambios de signo en Re(ψ) e Im(ψ)
    usando productos de tanh en puntos consecutivos (ordenados por y):
        signo estable (+1) → sin nodo
        cambio de signo (−1) → nodo

    Penaliza cuando el conteo estimado difiere de target_nodes.

    Args:
        psi1, psi2   : Re(ψ), Im(ψ)  shape (batch, 1)
        y            : coordenadas,   shape (batch, 1)
        target_nodes : número de nodos esperado (= target_mode para Pöschl-Teller)
        a            : sharpness del tanh (mayor → más preciso, gradientes menores cerca de 0)
    """
    sort_idx = torch.argsort(y.squeeze())
    p1 = psi1.squeeze()[sort_idx]
    p2 = psi2.squeeze()[sort_idx]

    # Producto de tanh consecutivos: ≈ -1 en cambio de signo, ≈ +1 sin cambio
    signs1 = torch.tanh(a * p1[:-1]) * torch.tanh(a * p1[1:])
    nodes1 = (0.5 * (1.0 - signs1)).sum()

    signs2 = torch.tanh(a * p2[:-1]) * torch.tanh(a * p2[1:])
    nodes2 = (0.5 * (1.0 - signs2)).sum()

    node_est = (nodes1 + nodes2) / 2.0
    return (node_est - target_nodes) ** 2


def estimate_target_im(known_im_qnms):
    """
    Estima Im(ω) del próximo modo usando el espaciado de los modos conocidos.

    Si hay ≥2 modos: usa el espaciado promedio.
    Si hay 1 modo: asume espaciado = -1.0 (conservador para Pöschl-Teller).

    Returns:
        estimated_target : float, valor estimado de Im(ω) del próximo modo
        lower_bound      : float, cota inferior (target - margen)
    """
    if known_im_qnms is None or len(known_im_qnms) == 0:
        return None, None

    sorted_modes = sorted(known_im_qnms, reverse=True)  # de menos negativo a más

    if len(sorted_modes) >= 2:
        # Espaciado promedio entre modos consecutivos
        spacings = [sorted_modes[i] - sorted_modes[i+1]
                    for i in range(len(sorted_modes) - 1)]
        avg_spacing = np.mean(spacings)
        estimated_target = sorted_modes[-1] - avg_spacing
    else:
        # Solo un modo conocido: asumir espaciado = 1.0
        avg_spacing = 1.0
        estimated_target = sorted_modes[-1] - avg_spacing

    # Margen: 0.7 por debajo del target estimado
    lower_bound = estimated_target - 0.7

    return estimated_target, lower_bound


# ═══════════════════════════════════════════════════════════════


def run_Scan_Poschl_Teller(y0, yf, neurons, epochs, n_train, lr, minibatch_number,
                            use_amp=True, compile_model=False, log_interval=None,
                            target_mode=0, known_im_qnms=None):
    """
    Entrenamiento para encontrar QNMs del potencial de Pöschl-Teller.

    Args:
        target_mode  : modo a buscar (0=fundamental, 1=primer excitado, 2=segundo, ...)
        known_im_qnms: lista de Im(ω) de TODOS los modos ya encontrados,
                       e.g. [-0.5, -1.5] para buscar N=2.
                       Si es None o vacía, busca el modo fundamental.

    Pérdidas para N≥1:
        Loss_PDE     : Ecuación diferencial
        L_excite     : Maximiza oscilaciones (Rayleigh inverso)
        L_c          : Barrera superior por cada modo conocido
        L_c_lower    : Barrera inferior (evita overshoot de Im(ω))     [FIX 2]
        L_re_floor   : Piso para Re(ω) (evita colapso a rama espuria) [FIX 4]
        L_nontrivial : Evita ψ ≡ 0 (se activa en fases 2-3)          [FIX 1]
    """
    print(f"\n{'='*60}")
    print(f"Entrenamiento PÖSCHL-TELLER QNMs")
    print(f"Dispositivo: {DEVICE}")
    print(f"{'='*60}")
    
    use_amp = use_amp and (DEVICE.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    amp_context = torch.amp.autocast('cuda', dtype=torch.float16) if use_amp else nullcontext()
    
    fc0 = FFNN_Optimized(D_hid=neurons).to(DEVICE)

    if compile_model and hasattr(torch, 'compile'):
        print("Compilando modelo con torch.compile()...")
        fc0 = torch.compile(fc0, mode='reduce-overhead')

    grid = torch.linspace(y0, yf, n_train, device=DEVICE, dtype=dtype).reshape(-1, 1)

    # Adam con betas conservadores igual que el código original
    optimizer = optim.Adam(fc0.parameters(), lr=lr, betas=(0.999, 0.9999), eps=1e-8)

    Loss_history = []
    Loss_PDE_history = []
    Loss_nontriv_history = []
    Loss_excite_history = []
    Loss_Lc_history = []
    Loss_nodes_history = []
    omega1_history = []
    omega2_history = []

    if log_interval is None:
        log_interval = max(epochs // 10, 1)

    # ══════════════════════════════════════════════════════════════
    # CONFIGURACIÓN DE PESOS — FIX 1: w_no inicializado AQUÍ
    # ══════════════════════════════════════════════════════════════
    w_pde      = 1.0
    w_nontriv  = 1.0 if target_mode == 0 else 0.0   # se activa en fase 2 para N≥1
    w_excite   = 0.0 if target_mode == 0 else 0.8
    w_Lc       = 0.0 if target_mode == 0 else 2.0
    w_Lc_low   = 0.0   # FIX 2: peso de barrera inferior (se configura abajo)
    w_re_floor = 0.0   # FIX 4: peso de protección Re(ω) (se configura abajo)
    w_no       = 0.0   # FIX 1: AQUÍ, no dentro del minibatch loop
    w_nodes    = 0.0 if target_mode == 0 else 1.0   # pérdida de nodos

    # ── Barreras superiores L_c: una por cada modo ya conocido ──
    barriers_upper = []
    if known_im_qnms and target_mode >= 1:
        for im_known in known_im_qnms:
            # Margen ε para que la barrera actúe un poco antes del modo conocido
            barriers_upper.append(
                torch.tensor(im_known, dtype=dtype, device=DEVICE)
            )

    # ── FIX 2: Barrera inferior (evita overshoot) ──────────────
    lower_bound_tensor = None
    estimated_target = None
    if known_im_qnms and target_mode >= 1:
        estimated_target, lower_bound_val = estimate_target_im(known_im_qnms)
        if lower_bound_val is not None:
            lower_bound_tensor = torch.tensor(lower_bound_val, dtype=dtype, device=DEVICE)
            w_Lc_low = 1.0   # peso activo para barrera inferior
            print(f"\n  📐 Target estimado Im(ω) : {estimated_target:.4f}")
            print(f"  📐 Barrera inferior       : {lower_bound_val:.4f}")

    # ── FIX 4: Protección Re(ω) para N≥1 ──────────────────────
    if target_mode >= 1:
        w_re_floor = 0.3

    # Tamaño de minibatch
    batch_size = max(1, n_train // minibatch_number)

    # ══════════════════════════════════════════════════════════════
    # FIX 3v2: Scheduling CONTINUO (sin saltos discretos)
    #
    # Idea: en vez de fases con cambios abruptos, usar funciones
    # suaves que decaen/crecen a lo largo de todo el entrenamiento.
    #
    # - excite:   decae exponencialmente a partir de 40% del training
    # - Lc/Lc_low: decaen suavemente pero NUNCA llegan a 0
    # - nontriv:  crece MUY lentamente desde 0, tope en 0.5
    # - re_floor: decae suavemente a partir de 60%
    #
    # Guardamos los valores iniciales para calcular el decay.
    # ══════════════════════════════════════════════════════════════
    w_excite_0   = w_excite
    w_Lc_0       = w_Lc
    w_Lc_low_0   = w_Lc_low
    w_re_floor_0 = w_re_floor
    w_nodes_0    = w_nodes

    # Parámetros del scheduling continuo — TUNED C + PDE-only
    decay_start    = 0.40    # fracción de epochs donde empieza el decay
    decay_rate     = 6.0     # velocidad del decay exponencial
    Lc_floor       = 0.03    # peso mínimo de barreras
    nontriv_max    = 0.10    # peso máximo de nontriv
    nontriv_start  = 0.35    # fracción donde nontriv empieza a crecer
    nontriv_ramp   = 3.0     # velocidad de crecimiento (sigmoide)
    pde_only_start = 0.70    # fracción donde se mata TODO y queda PDE pura

    print(f"\n  Modo objetivo : N={target_mode}")
    print(f"  Modos conocidos Im(ω): {known_im_qnms}")
    print(f"  Barreras superiores  : {[b.item() for b in barriers_upper]}")
    print(f"  Barrera inferior     : {lower_bound_tensor.item() if lower_bound_tensor is not None else 'N/A'}")
    print(f"  Pesos iniciales — PDE:{w_pde}  nontriv:{w_nontriv}  excite:{w_excite}  "
          f"Lc:{w_Lc}  Lc_low:{w_Lc_low}  re_floor:{w_re_floor}  nontriv_late:{w_no}")
    print(f"  Scheduling — continuo, decay_start:{decay_start}  nontriv_max:{nontriv_max}")

    t0 = time.time()

    print(f"\nParámetros:")
    print(f"  Dominio: y ∈ [{y0}, {yf}]")
    print(f"  Neuronas: {neurons}")
    print(f"  Epochs: {epochs}")
    print(f"  Puntos entrenamiento: {n_train}  |  Minibatches: {minibatch_number}  |  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}  |  betas: (0.999, 0.9999)")
    print(f"  Scheduler: ninguno")
    print(f"  AMP: {'Sí' if use_amp else 'No'}\n")

    for tt in tqdm(range(epochs), desc="Entrenando", mininterval=0.5):

        # Regenerar y permutar puntos cada 100 epochs
        if tt % 100 == 0:
            y_full = Training_Points_Optimized(grid, y0, yf, sig=0.5, device=DEVICE)

        idx = torch.randperm(n_train, device=DEVICE)
        y_shuffled = y_full[idx]

        epoch_Loss         = 0.0
        epoch_Loss_PDE     = 0.0
        epoch_Loss_nontriv = 0.0
        epoch_Loss_excite  = 0.0
        epoch_Loss_Lc      = 0.0
        epoch_Loss_nodes   = 0.0
        omega1_last = omega2_last = None

        for nb in range(minibatch_number):
            y_mb = y_shuffled[nb * batch_size : (nb + 1) * batch_size].clone()
            y_mb.requires_grad_(True)

            optimizer.zero_grad(set_to_none=True)

            with amp_context:
                out, omega1_param, omega2_param = fc0(y_mb)
                psi1_hat = out[:, 0:1]
                psi2_hat = out[:, 1:2]

                # Ansatz multiplicativo para modos excitados:
                # ψ(y) = sin(Nπy) · N_θ(y)
                # El seno da N nodos, la red aprende la envolvente.
                # Autograd aplica product rule automáticamente.
                if target_mode >= 1:
                    
                    psi1_hat = psi1_hat 
                    psi2_hat = psi2_hat 

                omega1 = omega1_param[0]
                omega2 = omega2_param[0]

                Loss_PDE = Perturbation_Equation_PoschlTeller(y_mb, psi1_hat, psi2_hat, omega1, omega2)

                if target_mode == 0:
                    # ── Modo fundamental: solo PDE + nontriv ──
                    Loss_nontriv = L_nontrivial(psi1_hat, psi2_hat, eps=1e-6)
                    Loss_excite  = torch.tensor(0.0, dtype=dtype, device=DEVICE)
                    Loss_Lc      = torch.tensor(0.0, dtype=dtype, device=DEVICE)
                    Loss_nontriv_1 = torch.tensor(0.0, dtype=dtype, device=DEVICE)
                    Loss_nodes_t = torch.tensor(0.0, dtype=dtype, device=DEVICE)

                    Loss = (w_pde     * Loss_PDE
                          + w_nontriv * Loss_nontriv)

                else:
                    # ── Modo excitado N≥1 ──────────────────────
                    # nontriv principal (off al inicio, se activa en fase 2)
                    Loss_nontriv = torch.tensor(0.0, dtype=dtype, device=DEVICE)

                    # L_excite: maximizar oscilaciones
                    Loss_excite = L_excite(psi1_hat, psi2_hat, y_mb)

                    # L_nodes: forzar exactamente target_mode nodos
                    Loss_nodes_t = L_nodes(psi1_hat, psi2_hat, y_mb, target_mode)

                    # Barreras superiores: una por cada modo conocido
                    Loss_Lc_upper = sum(
                        L_c(omega2, c2, 20.0)
                        for c2 in barriers_upper
                    ) if barriers_upper else torch.tensor(0.0, dtype=dtype, device=DEVICE)

                    # FIX 2: Barrera inferior
                    Loss_Lc_low = (
                        L_c_lower(omega2, lower_bound_tensor, 20.0)
                        if lower_bound_tensor is not None
                        else torch.tensor(0.0, dtype=dtype, device=DEVICE)
                    )

                    # Combinar barreras para el historial
                    Loss_Lc = Loss_Lc_upper + Loss_Lc_low

                    # FIX 4: Protección Re(ω)
                    Loss_re = L_re_floor(omega1, floor_val=0.15, a=30.0)

                    # FIX 1: L_nontrivial tardía (w_no se modifica en el
                    #         scheduling de fases, NO aquí dentro)
                    Loss_nontriv_1 = L_nontrivial(psi1_hat, psi2_hat, eps=1e-6)

                    Loss = (w_pde      * Loss_PDE
                          + w_excite   * Loss_excite
                          + w_nodes    * Loss_nodes_t
                          + w_Lc       * Loss_Lc_upper
                          + w_Lc_low   * Loss_Lc_low
                          + w_no       * Loss_nontriv_1
                          + w_re_floor * Loss_re)

            if use_amp and scaler is not None:
                scaler.scale(Loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                Loss.backward()
                optimizer.step()

            epoch_Loss         += Loss.detach().item()
            epoch_Loss_PDE     += Loss_PDE.detach().item()
            epoch_Loss_nontriv += Loss_nontriv.detach().item()
            epoch_Loss_excite  += Loss_excite.detach().item()
            epoch_Loss_Lc      += Loss_Lc.detach().item() if torch.is_tensor(Loss_Lc) else Loss_Lc
            epoch_Loss_nodes   += Loss_nodes_t.detach().item()
            omega1_last = omega1.detach().item()
            omega2_last = omega2.detach().item()

        # Promediar pérdidas sobre minibatches
        epoch_Loss         /= minibatch_number
        epoch_Loss_PDE     /= minibatch_number
        epoch_Loss_nontriv /= minibatch_number
        epoch_Loss_excite  /= minibatch_number
        epoch_Loss_Lc      /= minibatch_number
        epoch_Loss_nodes   /= minibatch_number

        if tt % 10 == 0 or tt == epochs - 1:
            Loss_history.append(epoch_Loss)
            Loss_PDE_history.append(epoch_Loss_PDE)
            Loss_nontriv_history.append(epoch_Loss_nontriv)
            Loss_excite_history.append(epoch_Loss_excite)
            Loss_Lc_history.append(epoch_Loss_Lc)
            Loss_nodes_history.append(epoch_Loss_nodes)
            omega1_history.append(omega1_last)
            omega2_history.append(omega2_last)

        # ══════════════════════════════════════════════════════════
        # FIX 3v3: Scheduling CONTINUO + PDE-only refinement
        # ══════════════════════════════════════════════════════════
        if target_mode >= 1:
            frac = tt / epochs  # progreso 0→1

            if frac >= pde_only_start:
                # ── PDE PURA: matar todo lo demás ──────────────
                w_excite   = 0.0
                w_Lc       = 0.0
                w_Lc_low   = 0.0
                w_no       = 0.0
                w_re_floor = 0.0
                w_nodes    = 0.0
            else:
                # ── Fase de guía: scheduling continuo ──────────
                if frac > decay_start:
                    progress = (frac - decay_start) / (1.0 - decay_start)
                    w_excite = w_excite_0 * math.exp(-decay_rate * progress)
                    w_nodes  = w_nodes_0  * math.exp(-decay_rate * progress)
                    decay_factor = math.exp(-decay_rate * 0.5 * progress)
                    w_Lc     = max(Lc_floor * w_Lc_0,     w_Lc_0     * decay_factor)
                    w_Lc_low = max(Lc_floor * w_Lc_low_0, w_Lc_low_0 * decay_factor)

                if frac > nontriv_start:
                    progress = (frac - nontriv_start) / (1.0 - nontriv_start)
                    w_no = nontriv_max / (1.0 + math.exp(-nontriv_ramp * (progress - 0.5)))

                if frac > 0.6:
                    progress = (frac - 0.6) / 0.4
                    w_re_floor = w_re_floor_0 * max(0.1, 1.0 - 0.8 * progress)

        if (tt + 1) % log_interval == 0:
            elapsed = time.time() - t0
            pct = (tt + 1) / epochs * 100
            print(f"\n{'─'*55}")
            print(f"  Epoch {tt+1:>6}/{epochs}  ({pct:.0f}%)   Elapsed: {elapsed/60:.1f} min")
            print(f"{'─'*55}")
            print(f"  {'Loss Total':<18}: {epoch_Loss:.4e}")
            print(f"  {'Loss PDE':<18}: {epoch_Loss_PDE:.4e}   (w={w_pde})")
            print(f"  {'Loss nontriv':<18}: {epoch_Loss_nontriv:.4e}   (w={w_nontriv})")
            print(f"  {'Loss excite':<18}: {epoch_Loss_excite:.4e}   (w={w_excite:.4f})")
            print(f"  {'Loss Lc':<18}: {epoch_Loss_Lc:.4e}   (w_up={w_Lc:.4f}  w_low={w_Lc_low:.4f})")
            print(f"  {'ω':<18}: {omega1_last:.6f} + {omega2_last:.6f}i")
            if target_mode >= 1:
                print(f"  {'Loss nodes':<18}: {epoch_Loss_nodes:.4e}   (w={w_nodes:.4f})")
                print(f"  {'w_no (nontriv2)':<18}: {w_no:.4f}")
                print(f"  {'w_re_floor':<18}: {w_re_floor:.4f}")
            print(f"{'─'*55}")
    
    t1 = time.time()
    runTime = t1 - t0
    
    fc0_cpu = fc0.cpu()
    model_array = [[fc0_cpu]]
    
    if len(Loss_history) < epochs:
        factor = epochs // len(Loss_history)
        Loss_history         = np.repeat(Loss_history,         factor).tolist()[:epochs]
        Loss_PDE_history     = np.repeat(Loss_PDE_history,     factor).tolist()[:epochs]
        Loss_nontriv_history = np.repeat(Loss_nontriv_history, factor).tolist()[:epochs]
        Loss_excite_history  = np.repeat(Loss_excite_history,  factor).tolist()[:epochs]
        Loss_Lc_history      = np.repeat(Loss_Lc_history,      factor).tolist()[:epochs]
        Loss_nodes_history   = np.repeat(Loss_nodes_history,   factor).tolist()[:epochs]
        omega1_history       = np.repeat(omega1_history,       factor).tolist()[:epochs]
        omega2_history       = np.repeat(omega2_history,       factor).tolist()[:epochs]

    # Índices de loss_hists:
    # [0] Loss total  [1] Loss PDE  [2] Loss nontriv
    # [3] omega1 Re   [4] omega2 Im [5] model_array
    # [6] Loss excite [7] Loss Lc   [8] Loss nodes
    loss_hists = [Loss_history, Loss_PDE_history, Loss_nontriv_history,
                  omega1_history, omega2_history, model_array,
                  Loss_excite_history, Loss_Lc_history, Loss_nodes_history]
    
    print(f"\n{'='*60}")
    print(f"Entrenamiento completado en {runTime/60:.2f} minutos")
    print(f"w final = {omega1_history[-1]:.6f} + {omega2_history[-1]:.6f}i")
    print(f"{'='*60}\n")
    
    return fc0_cpu, loss_hists, runTime


def QNMs(loss_hists, path, runTime, hyperparams=None):
    """
    Extrae y guarda las frecuencias cuasinormales óptimas.

    FIX 5: Usa el PROMEDIO del último 10% de epochs en vez de
           argmin(loss_total), que puede apuntar a épocas tempranas
           donde ω aún está en un modo inferior.
    """
    Loss_history = loss_hists[0]
    omega1_history = loss_hists[3]
    omega2_history = loss_hists[4]

    n = len(omega1_history)
    k10 = max(1, n // 10)

    # FIX 5: Promedio del último 10% (más robusto que argmin para overtones)
    omega1 = float(np.mean(omega1_history[-k10:]))
    omega2 = float(np.mean(omega2_history[-k10:]))

    # También reportar el argmin para referencia
    total_losses = [float(loss) for loss in Loss_history]
    epoch_min = int(np.argmin(total_losses))
    min_loss = total_losses[epoch_min]
    omega1_min = omega1_history[epoch_min]
    omega2_min = omega2_history[epoch_min]
    
    print(f"\n{'='*50}")
    print(f"[Promedio último 10% ({k10} pts)]")
    print(f"  ω = {omega1:.6f} + {omega2:.6f}i")
    print(f"[Época mínima loss: {epoch_min}]")
    print(f"  ω_min = {omega1_min:.6f} + {omega2_min:.6f}i   loss={min_loss:.4e}")
    print(f"Tiempo de ejecución: {runTime/60:.2f} min")
    print(f"{'='*50}\n")
    
    with open(os.path.join(path, 'QNM_Values.txt'), 'w') as f:
        f.write("=" * 50 + "\n")
        f.write("RESULTADOS QNM - PÖSCHL-TELLER\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"--- Método: Promedio último 10% ---\n")
        f.write(f"Re(w): {omega1}\n")
        f.write(f"Im(w): {omega2}\n")
        f.write(f"w complejo: {omega1} + {omega2}i\n\n")
        f.write(f"--- Referencia: Argmin loss total ---\n")
        f.write(f"Época óptima: {epoch_min}\n")
        f.write(f"w_min: {omega1_min} + {omega2_min}i\n")
        f.write(f"Pérdida mínima: {min_loss:.4e}\n\n")
        f.write(f"Tiempo: {runTime/60:.2f} min\n")
        
        if hyperparams:
            f.write("\n--- Hiperparámetros ---\n")
            for key, value in hyperparams.items():
                f.write(f"{key}: {value}\n")
    
    return omega1, omega2


def plot_wavefunction(model, loss_hists, path, n_points=500, target_mode=None):
    """
    Evalúa la red N_θ(y) en y ∈ [-1, +1] y grafica:
      - Re(ψ), Im(ψ) y |ψ| en un solo panel
      - Un panel separado de |ψ|²
    """
    model.eval()
    model_dtype  = next(model.parameters()).dtype
    model_device = next(model.parameters()).device
    y_np = np.linspace(-1.0 + 1e-4, 1.0 - 1e-4, n_points)
    y_t  = torch.tensor(y_np, dtype=model_dtype, device=model_device).reshape(-1, 1)

    with torch.no_grad():
        out, omega1_t, omega2_t = model(y_t)
        psi1 = out[:, 0].cpu().numpy()
        psi2 = out[:, 1].cpu().numpy()

    # Aplicar ansatz multiplicativo si es modo excitado
    if target_mode is not None and target_mode >= 1:
        
        psi1 = psi1 
        psi2 = psi2 

    psi_abs  = np.sqrt(psi1**2 + psi2**2)
    psi_abs2 = psi1**2 + psi2**2

    omega1_val = omega1_t.item()
    omega2_val = omega2_t.item()

    mode_str = f"N={target_mode}" if target_mode is not None else ""
    omega_str = f"ω = {omega1_val:.5f} + {omega2_val:.5f}i"

    # ── Panel principal: Re, Im, |ψ| ──────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(y_np, psi1,    color='#2196F3', lw=1.8, label=r'Re($\psi$)')
    ax.plot(y_np, psi2,    color='#E91E63', lw=1.8, label=r'Im($\psi$)')
    ax.plot(y_np, psi_abs, color='#4CAF50', lw=1.8, ls='--', label=r'$|\psi|$')
    ax.axhline(0, color='black', lw=0.7, ls=':')
    ax.set_xlabel(r'$y = \tanh(x)$')
    ax.set_ylabel(r'$N_\theta(y)$')
    ax.set_title(
        rf'Función de onda aprendida — Pöschl-Teller  {mode_str}'
        + '\n' + rf'${omega_str}$',
        fontsize=12
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(path, "wavefunction.pdf"), bbox_inches='tight')
    plt.close(fig)

    # ── Panel |ψ|² ────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(y_np, psi_abs2, color='#FF9800', lw=1.8)
    ax.fill_between(y_np, psi_abs2, alpha=0.25, color='#FF9800')
    ax.set_xlabel(r'$y = \tanh(x)$')
    ax.set_ylabel(r'$|\psi|^2$')
    ax.set_title(
        rf'Densidad de probabilidad — Pöschl-Teller  {mode_str}',
        fontsize=12
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(path, "wavefunction_density.pdf"), bbox_inches='tight')
    plt.close(fig)

    print(f"✓ Gráficas de función de onda guardadas en: {path}")
    return y_np, psi1, psi2


def plot_qnm_convergence(loss_hists, path, k_avg=500):
    """Gráficas individuales y juntas de Re(ω) e Im(ω)."""
    omega1_history = np.array(loss_hists[3])
    omega2_history = np.array(loss_hists[4])
    epochs = np.arange(len(omega1_history)) / 1000

    k = min(k_avg, len(omega1_history))
    re_conv = omega1_history[-1]
    im_avg  = np.mean(omega2_history[-k:])

    # Individual Re(ω)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, omega1_history, color='#2196F3', lw=1.5, label='Re(ω)')
    ax.axhline(re_conv, color='#F44336', ls='--', lw=1.2,
               label=f'Final = {re_conv:.6f}')
    ax.set_title('Convergencia Re(ω) — Pöschl-Teller', fontsize=13)
    ax.set_xlabel('Epochs (×1000)')
    ax.set_ylabel('Re(ω)')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(path, "conv_real.pdf"), bbox_inches='tight')
    plt.close(fig)

    # Individual Im(ω)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(epochs, omega2_history, color='#9C27B0', lw=1.5, label='Im(ω)')
    ax.axhline(im_avg, color='#F44336', ls='--', lw=1.2,
               label=f'Avg last {k} pts = {im_avg:.6f}')
    ax.set_title('Convergencia Im(ω) — Pöschl-Teller', fontsize=13)
    ax.set_xlabel('Epochs (×1000)')
    ax.set_ylabel('Im(ω)')
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(path, "conv_imag.pdf"), bbox_inches='tight')
    plt.close(fig)

    # Juntas
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.plot(epochs, omega1_history, color='#2196F3', lw=1.5, label='Re(ω)')
    ax1.axhline(re_conv, color='#F44336', ls='--', lw=1.2, label=f'Final = {re_conv:.6f}')
    ax1.set_ylabel('Re(ω)'); ax1.legend(fontsize=9); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, omega2_history, color='#9C27B0', lw=1.5, label='Im(ω)')
    ax2.axhline(im_avg, color='#F44336', ls='--', lw=1.2, label=f'Avg = {im_avg:.6f}')
    ax2.set_ylabel('Im(ω)'); ax2.set_xlabel('Epochs (×1000)')
    ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
    fig.suptitle('Convergencia de ω — Pöschl-Teller', fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(path, "conv_omega_juntas.pdf"), bbox_inches='tight')
    plt.close(fig)


def plot_loss(loss_hists, path, logscale=True):
    """Gráficas individuales y juntas de todas las pérdidas."""
    epochs_arr = np.arange(len(loss_hists[0])) / 1000

    losses = {
        'Total'  : (np.array(loss_hists[0]), '#212121'),
        'PDE'    : (np.array(loss_hists[1]), '#2196F3'),
        'Nontriv': (np.array(loss_hists[2]), '#4CAF50'),
        'Excite' : (np.array(loss_hists[6]), '#FF9800'),
        'Lc'     : (np.array(loss_hists[7]), '#E91E63'),
        'Nodes'  : (np.array(loss_hists[8]), '#9C27B0'),
    }

    # Individuales
    for name, (vals, color) in losses.items():
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs_arr, vals, color=color, lw=1.5, label=f'Loss {name}')
        if logscale:
            ax.set_yscale('log')
        ax.set_title(f'Loss {name} — Pöschl-Teller', fontsize=13)
        ax.set_xlabel('Epochs (×1000)'); ax.set_ylabel('Loss')
        ax.legend(); ax.grid(True, alpha=0.3, which='both')
        fig.tight_layout()
        fig.savefig(os.path.join(path, f"loss_{name.lower()}.pdf"), bbox_inches='tight')
        plt.close(fig)

    # Todas juntas
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, (vals, color) in losses.items():
        ax.plot(epochs_arr, vals, color=color, lw=1.5, label=f'Loss {name}')
    if logscale:
        ax.set_yscale('log')
    ax.set_title('Todas las pérdidas — Pöschl-Teller', fontsize=13)
    ax.set_xlabel('Epochs (×1000)'); ax.set_ylabel('Loss')
    ax.legend(); ax.grid(True, alpha=0.3, which='both')
    fig.tight_layout()
    fig.savefig(os.path.join(path, "loss_todas.pdf"), bbox_inches='tight')
    plt.close(fig)


def generar_diagnostico(loss_hists, path, runTime, hyperparams, target_mode, known_im_qnms):
    """
    Genera diagnostico.txt con toda la información necesaria para
    diagnosticar la corrida: convergencia, estabilidad, pérdidas y ω.

    Valores analíticos de referencia (Pöschl-Teller V₀=1, a=1):
        ω_N = 0.5 - (N + 0.5)i
        N=0 → 0.5 - 0.5i
        N=1 → 0.5 - 1.5i
        N=2 → 0.5 - 2.5i
    """
    omega1_arr = np.array(loss_hists[3])
    omega2_arr = np.array(loss_hists[4])
    loss_total = np.array(loss_hists[0])
    loss_pde   = np.array(loss_hists[1])
    loss_ntriv = np.array(loss_hists[2])
    loss_exc   = np.array(loss_hists[6])
    loss_lc    = np.array(loss_hists[7])
    loss_nodes = np.array(loss_hists[8])

    n = len(omega1_arr)
    k50  = max(1, n // 20)   # último 5%
    k10  = max(1, n // 10)   # último 10%

    # Valores al inicio, mitad y final
    re_init, im_init = omega1_arr[0],   omega2_arr[0]
    re_mid,  im_mid  = omega1_arr[n//2], omega2_arr[n//2]
    re_fin,  im_fin  = omega1_arr[-1],  omega2_arr[-1]

    # Estabilidad final (std del último 5%)
    re_std = np.std(omega1_arr[-k50:])
    im_std = np.std(omega2_arr[-k50:])

    # Promedio final de ω (último 10%)
    re_avg = np.mean(omega1_arr[-k10:])
    im_avg = np.mean(omega2_arr[-k10:])

    # Valor analítico esperado
    re_analitico = 0.5
    im_analitico = -(target_mode + 0.5)
    err_re = abs(re_avg - re_analitico)
    err_im = abs(im_avg - im_analitico)

    # Diagnóstico de cada pérdida: ¿bajó? ¿explotó?
    def resumen_loss(arr, nombre):
        if np.all(arr == 0):
            return f"  {nombre:<12}: inactiva (peso=0)"
        v0, vf = arr[0], arr[-1]
        vmax   = np.max(arr)
        ratio  = vf / (v0 + 1e-30)
        exploto = vmax > 100 * v0
        bajo    = vf < v0
        estado  = "EXPLOTÓ ⚠" if exploto else ("bajó ✓" if bajo else "no bajó ✗")
        return (f"  {nombre:<12}: inicio={v0:.3e}  final={vf:.3e}  "
                f"max={vmax:.3e}  ratio={ratio:.3f}  → {estado}")

    # Veredicto final
    convergio_re = err_re < 0.05
    convergio_im = err_im < 0.1
    if convergio_re and convergio_im:
        veredicto = "✅ CONVERGIÓ al modo correcto"
    elif convergio_im and not convergio_re:
        veredicto = "⚠️  Im(ω) correcto pero Re(ω) desviado"
    elif convergio_re and not convergio_im:
        veredicto = "⚠️  Re(ω) correcto pero Im(ω) desviado"
    else:
        veredicto = "❌ NO convergió al modo correcto"

    estable = "✅ estable" if (re_std < 0.05 and im_std < 0.05) else "⚠️  inestable al final"

    lines = []
    lines.append("=" * 60)
    lines.append(f"  DIAGNÓSTICO — Modo N={target_mode}")
    lines.append("=" * 60)

    lines.append("\n── RESULTADO FINAL ─────────────────────────────────────")
    lines.append(f"  ω encontrado  : {re_avg:.6f} + {im_avg:.6f}i  (avg último 10%)")
    lines.append(f"  ω analítico   : {re_analitico:.6f} + {im_analitico:.6f}i")
    lines.append(f"  Error Re(ω)   : {err_re:.6f}")
    lines.append(f"  Error Im(ω)   : {err_im:.6f}")
    lines.append(f"  Veredicto     : {veredicto}")

    lines.append("\n── TRAYECTORIA DE ω ─────────────────────────────────────")
    lines.append(f"  Inicio  : {re_init:.6f} + {im_init:.6f}i")
    lines.append(f"  Mitad   : {re_mid:.6f}  + {im_mid:.6f}i")
    lines.append(f"  Final   : {re_fin:.6f}  + {im_fin:.6f}i")
    lines.append(f"  Std final (último 5%):  Re={re_std:.6f}  Im={im_std:.6f}")
    lines.append(f"  Estabilidad   : {estable}")

    lines.append("\n── COMPORTAMIENTO DE PÉRDIDAS ───────────────────────────")
    lines.append(resumen_loss(loss_total, "Total"))
    lines.append(resumen_loss(loss_pde,   "PDE"))
    lines.append(resumen_loss(loss_ntriv, "Nontriv"))
    lines.append(resumen_loss(loss_exc,   "Excite"))
    lines.append(resumen_loss(loss_lc,    "Lc"))
    lines.append(resumen_loss(loss_nodes, "Nodes"))

    lines.append("\n── HIPERPARÁMETROS ──────────────────────────────────────")
    for k, v in hyperparams.items():
        lines.append(f"  {k:<20}: {v}")

    lines.append("\n── CONTEXTO ─────────────────────────────────────────────")
    lines.append(f"  Modos conocidos (barreras): {known_im_qnms}")
    lines.append(f"  Tiempo de corrida          : {runTime/60:.2f} min")
    lines.append("=" * 60)

    txt = "\n".join(lines)
    print("\n" + txt)

    with open(os.path.join(path, "diagnostico.txt"), "w", encoding="utf-8") as f:
        f.write(txt)

    return txt
