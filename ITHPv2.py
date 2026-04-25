# ==========================================================
# Probabilistic Electro-Thermal Validation (Monte Carlo)
# IEEE Access Ready Version
# ==========================================================

import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# 1. GLOBAL CONFIGURATION (IEEE STYLE)
# ==========================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "lines.linewidth": 1.2,
})

def ieee_style(ax):
    ax.minorticks_on()
    ax.grid(True, which='major', linestyle='--', linewidth=0.5, alpha=0.7)
    ax.grid(True, which='minor', linestyle=':', linewidth=0.4, alpha=0.5)
    ax.tick_params(direction='in', which='both')
    return ax


# ==========================================================
# 2. SIMULATION FUNCTION
# ==========================================================

def run_monte_carlo(N, t, seed=2):
    np.random.seed(seed)

    # Nominal parameters
    R_th_nom = 0.08
    C_th_nom = 12000
    T_amb = 30
    T_lim = 120

    P_core = 400
    P_cu = 900

    harmonics = np.array([3, 5, 7, 9, 11])
    Ih_mean = np.array([4, 3, 2, 1.5, 1])
    sigma_factor = 0.08

    Tmax_results = []
    example_curve = None

    for k in range(N):

        R_th = np.random.normal(R_th_nom, 0.08 * R_th_nom)
        C_th = np.random.normal(C_th_nom, 0.08 * C_th_nom)

        Ih_random = np.random.normal(Ih_mean, sigma_factor * Ih_mean)

        P_harm = np.sum((harmonics**2) * (Ih_random**2)) * 0.002
        P_loss = P_core + P_cu + P_harm

        tau = R_th * C_th

        T_t = T_amb + P_loss * R_th * (1 - np.exp(-t / tau))

        Tmax_results.append(np.max(T_t))

        if k == 0:
            example_curve = T_t

    Tmax_results = np.array(Tmax_results)

    # Statistics
    mean_T = np.mean(Tmax_results)
    std_T = np.std(Tmax_results)
    risk_index = np.sum(Tmax_results > T_lim) / N

    return Tmax_results, example_curve, mean_T, std_T, risk_index, T_lim


# ==========================================================
# 3. PLOTTING FUNCTIONS
# ==========================================================

def plot_histogram(Tmax_results):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    ax.hist(Tmax_results, bins=30)
    ax.set_xlabel("Maximum Temperature (°C)")
    ax.set_ylabel("Frequency")

    ieee_style(ax)

    plt.tight_layout()
    plt.savefig("fig_histogram.png", dpi=300)
    plt.savefig("fig_histogram.pdf")
    plt.show()


def plot_cdf(Tmax_results):
    sorted_T = np.sort(Tmax_results)
    N = len(Tmax_results)
    cdf = np.arange(1, N + 1) / N

    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    ax.plot(sorted_T, cdf)
    ax.set_xlabel("Maximum Temperature (°C)")
    ax.set_ylabel("Cumulative Probability")

    ieee_style(ax)

    plt.tight_layout()
    plt.savefig("fig_cdf.png", dpi=300)
    plt.savefig("fig_cdf.pdf")
    plt.show()


def plot_thermal(t, example_curve):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    ax.plot(t, example_curve)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Temperature (°C)")

    ieee_style(ax)

    plt.tight_layout()
    plt.savefig("fig_thermal.png", dpi=300)
    plt.savefig("fig_thermal.pdf")
    plt.show()


# ==========================================================
# 4. MAIN EXECUTION
# ==========================================================

def main():

    # Simulation parameters
    N = 1000
    t = np.linspace(0, 20000, 1200)

    # Run simulation
    Tmax_results, example_curve, mean_T, std_T, risk_index, T_lim = run_monte_carlo(N, t)

    # Print results
    print("===== Statistical Results =====")
    print(f"Mean Tmax (°C): {mean_T:.2f}")
    print(f"Standard Deviation (°C): {std_T:.2f}")
    print(f"Risk Index P(T > {T_lim}°C): {risk_index:.4f}")

    # Generate plots
    plot_histogram(Tmax_results)
    plot_cdf(Tmax_results)
    plot_thermal(t, example_curve)


# ==========================================================
# 5. ENTRY POINT
# ==========================================================

if __name__ == "__main__":
    main()