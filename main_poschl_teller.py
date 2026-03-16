"""
Main script para encontrar Frecuencias Cuasi-Normales (QNMs) 
del potencial de Pöschl-Teller usando PINNs.

Potencial: V(x) = -sech²(x)  con V₀=1, a=1
Coordenada: y = tanh(x), y ∈ [-1, +1]

Pipeline:
  Ejecuta N_RUNS corridas independientes del mismo modo.
  Al final genera resumen estadístico (media, std, min, max).
"""

import os
import pickle
from datetime import datetime
import argparse
from matplotlib import rc
import numpy as np
import torch
import matplotlib.pyplot as plt

from obtengo_fqn_poschl_teller import (
    run_Scan_Poschl_Teller,
    QNMs,
    DEVICE,
    plot_qnm_convergence,
    plot_loss,
    plot_wavefunction,
    generar_diagnostico,
)


# =============================================
# CONFIGURACIÓN
# =============================================

N_RUNS = 20   # ← Cuántas corridas independientes


# =============================================
# FUENTES
# =============================================

def setup_fonts():
    """Configura las fuentes para matplotlib."""
    try:
        rc('font', **{'family': 'serif',
                      'serif': ['Times New Roman', 'DejaVu Serif', 'Liberation Serif']})
        rc('text', usetex=False)
    except Exception as e:
        print(f"⚠ Advertencia configurando fuentes: {e}")
        rc('font', **{'family': 'serif'})

    FONT_SIZE = 12
    plt.rc('font',   size=FONT_SIZE)
    plt.rc('axes',   titlesize=FONT_SIZE)
    plt.rc('axes',   labelsize=FONT_SIZE)
    plt.rc('legend', fontsize=FONT_SIZE - 1)
    plt.rc('xtick',  labelsize=FONT_SIZE - 1)
    plt.rc('ytick',  labelsize=FONT_SIZE - 1)


# =============================================
# RESUMEN ESTADÍSTICO
# =============================================

def guardar_resumen(all_results, run_dir, N_values):
    """Genera resumen estadístico de todas las corridas."""
    analitico = {N: (0.5, -(N + 0.5)) for N in N_values}

    lines = []
    lines.append("=" * 65)
    lines.append(f"  RESUMEN — {N_RUNS} corridas")
    lines.append("=" * 65)

    for N in N_values:
        datos = [r for r in all_results if r['N'] == N]
        if not datos:
            continue

        re_arr = np.array([r['omega1'] for r in datos])
        im_arr = np.array([r['omega2'] for r in datos])
        re_an, im_an = analitico[N]

        lines.append(f"\n── Modo N={N} ────────────────────────────────────────────")
        lines.append(f"  Analítico     :  {re_an:.6f} + {im_an:.6f}i")
        lines.append(f"  Media PINN    :  {re_arr.mean():.6f} + {im_arr.mean():.6f}i")
        lines.append(f"  Std           :  {re_arr.std():.6f}   {im_arr.std():.6f}")
        lines.append(f"  Min           :  {re_arr.min():.6f}   {im_arr.min():.6f}")
        lines.append(f"  Max           :  {re_arr.max():.6f}   {im_arr.max():.6f}")
        lines.append(f"  Error medio Re:  {abs(re_arr.mean() - re_an):.6f}")
        lines.append(f"  Error medio Im:  {abs(im_arr.mean() - im_an):.6f}")
        lines.append(f"\n  Detalle por corrida:")
        for i, r in enumerate(datos):
            err_re = abs(r['omega1'] - re_an)
            err_im = abs(r['omega2'] - im_an)
            lines.append(f"    run={i+1:>2}  →  {r['omega1']:.6f} + {r['omega2']:.6f}i  "
                         f"| err_Re={err_re:.6f}  err_Im={err_im:.6f}  "
                         f"| {r['run_time']/60:.1f} min")

    lines.append("\n" + "=" * 65)
    txt = "\n".join(lines)

    print("\n" + txt)
    ruta = os.path.join(run_dir, "resumen.txt")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"\n✅ Resumen guardado en: {ruta}")


# =============================================
# MAIN
# =============================================

def main(use_amp=True):
    print("\n" + "="*70)
    print(" "*10 + "BÚSQUEDA DE MODOS CUASINORMALES")
    print(" "*15 + "POTENCIAL DE PÖSCHL-TELLER")
    print(" "*12 + f"({N_RUNS} corridas independientes)")
    print("="*70 + "\n")
    print(f"Dispositivo : {DEVICE}")
    print(f"AMP         : {'Sí' if use_amp else 'No'}")
    print(f"Corridas    : {N_RUNS}\n")

    # ── Hiperparámetros ────────────────────────────────────────────────────
    hyperparams_base = {
        'potential'    : 'Pöschl-Teller',
        'V0'           : 1.0,
        'a'            : 1.0,
        'y0'           : -1.0,
        'yf'           : +1.0,
        'n_train'      : 100,
        'neurons'      : 50,
        'epochs'       : int(30e3),
        'learning_rate': 2e-3,
        'minibatch'    : 1,
        'optimizer'    : 'Adam',
        'activation'   : 'Sin',
        'device'       : str(DEVICE),
        'amp'          : use_amp,
        'losses'       : ['PDE', 'Nontriv'],
        'equation'     : 'Con CFs integradas',
        # ── Modos a buscar ──────────────────────
        'N_values'     : [2],   # ← Modifica aquí según necesites
    }

    print("Configuración:")
    for k, v in hyperparams_base.items():
        print(f"  {k:<18}: {v}")

    # ── Directorios ───────────────────────────────────────────────────────
    base_dir      = os.path.dirname(os.path.abspath(__file__))
    historial_dir = os.path.join(base_dir, 'resultados_poschl_teller')
    os.makedirs(historial_dir, exist_ok=True)

    timestamp  = datetime.now().strftime("%d%m%y%H%M")
    N_values   = hyperparams_base['N_values']
    all_results = []
    total_time  = 0.0

    # ── Parámetros ────────────────────────────────────────────────────────
    y0        = hyperparams_base['y0']
    yf        = hyperparams_base['yf']
    neurons   = hyperparams_base['neurons']
    epochs    = hyperparams_base['epochs']
    n_train   = hyperparams_base['n_train']
    lr        = hyperparams_base['learning_rate']
    minibatch = hyperparams_base['minibatch']

    # ── Carpeta de esta sesión ────────────────────────────────────────────
    run_dir = os.path.join(historial_dir, f"multirun_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    # ── Barreras iniciales ────────────────────────────────────────────────
    known_im_qnms = [-1.5]
    print(f"\n📋 Barreras: known_im_qnms = {known_im_qnms}")

    # ── Bucle de corridas ─────────────────────────────────────────────────
    for run_i in range(N_RUNS):
        for N in N_values:
            print(f"\n{'#'*60}")
            print(f"  Corrida {run_i+1}/{N_RUNS}  |  Modo N={N}")
            print(f"{'#'*60}")

            # Carpeta individual
            path = os.path.join(run_dir, f"run_{run_i+1:02d}_N={N}")
            os.makedirs(path, exist_ok=True)

            hyperparams_run = hyperparams_base.copy()
            hyperparams_run.update({'N': N, 'run': run_i+1})
            hyperparams_run.pop('N_values', None)

            # ── Entrenar ──────────────────────────────────────
            model, loss_hists, run_time = run_Scan_Poschl_Teller(
                y0, yf, neurons, epochs, n_train, lr, minibatch,
                use_amp        = use_amp,
                compile_model  = False,
                log_interval   = None,
                target_mode    = N,
                known_im_qnms  = known_im_qnms.copy()
            )

            # ── QNMs ──────────────────────────────────────────
            omega1, omega2 = QNMs(loss_hists, path, run_time, hyperparams_run)

            # ── Diagnóstico ───────────────────────────────────
            generar_diagnostico(
                loss_hists    = loss_hists,
                path          = path,
                runTime       = run_time,
                hyperparams   = hyperparams_run,
                target_mode   = N,
                known_im_qnms = known_im_qnms.copy()
            )

            # ── Gráficas ──────────────────────────────────────
            print("\n📊 Generando gráficas...")
            plot_qnm_convergence(loss_hists, path, k_avg=500)
            plot_loss(loss_hists, path, logscale=True)
            plot_wavefunction(model, loss_hists, path, n_points=500, target_mode=N)
            print("✓ Gráficas generadas")

            # ── Pickle ────────────────────────────────────────
            pickle_path = os.path.join(path, "run_data.pkl")
            with open(pickle_path, 'wb') as f:
                pickle.dump({
                    'model'      : model,
                    'loss_hists' : loss_hists,
                    'run_time'   : run_time,
                    'omega1'     : omega1,
                    'omega2'     : omega2,
                    'hyperparams': hyperparams_run,
                    'run'        : run_i + 1,
                }, f)

            all_results.append({
                'N'       : N,
                'run'     : run_i + 1,
                'omega1'  : omega1,
                'omega2'  : omega2,
                'run_time': run_time,
            })
            total_time += run_time

    # ── Guardar todos los resultados ──────────────────────────────────────
    results_path = os.path.join(run_dir, 'all_results.pkl')
    with open(results_path, 'wb') as f:
        pickle.dump(all_results, f)

    # ── Resumen estadístico ───────────────────────────────────────────────
    guardar_resumen(all_results, run_dir, N_values)

    print(f"\n⏱️  Tiempo total : {total_time/60:.2f} minutos")
    print(f"📁 Resultados en : {run_dir}")
    print(f"{'='*60}\n")


# =============================================
# ENTRY POINT
# =============================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='QNM PINN — Pöschl-Teller [Multi-run]'
    )
    parser.add_argument(
        '--no-amp',
        action='store_true',
        help='Desactivar Automatic Mixed Precision'
    )
    parser.add_argument(
        '--runs',
        type=int,
        default=None,
        help=f'Número de corridas (default: {N_RUNS})'
    )
    args = parser.parse_args()

    if args.runs is not None:
        N_RUNS = args.runs

    setup_fonts()
    main(use_amp=not args.no_amp)
