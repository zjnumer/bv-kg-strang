import math
import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.integrate import solve_ivp

from common import strip, LAM, C, read, save, table, order, sci, mode, out
from plots import plots

INITIAL_DISPLACEMENT = 0.7

CUTOFFS = (16, 32, 64, 128, 256, 512)
WEAK_PARAMETERS = (1.0, 0.1, 0.01)
REFERENCE = (2.5e-14, 2e-16, 1 / 16)
CHECK = (3e-12, 3e-15, 1 / 4)


class StripGalerkin:

    def __init__(self, cutoff):
        self.modes = np.arange(-cutoff, cutoff + 1)
        self.frequencies = np.sqrt(1.0 + self.modes**2)
        self.grid_size = next_fast_len(8 * cutoff + 1)
        self.output_indices = self.modes % self.grid_size
        coefficient = strip(cutoff, self.grid_size, 1.5 * LAM)
        self.coefficient_grid = ifft(coefficient, norm="forward").real
        self.initial = np.zeros((2, self.modes.size), dtype=complex)
        self.initial[0, cutoff] = INITIAL_DISPLACEMENT
        self.high_odd_band = (np.abs(self.modes) >= cutoff / 2) & (self.modes % 2 != 0)

    def force(self, weighted_displacement):
        spectrum = np.zeros(self.grid_size, dtype=complex)
        spectrum[self.output_indices] = weighted_displacement / self.frequencies
        displacement = ifft(spectrum, norm="forward").real
        return fft(self.coefficient_grid * displacement**3, norm="forward")[
            self.output_indices
        ]

    def strang_steps(self, tau):
        angle = 0.5 * tau * self.frequencies
        cosine, sine = (np.cos(angle), np.sin(angle))
        weighted, velocity = self.initial
        half_weighted = cosine * weighted + sine * velocity
        half_velocity = -sine * weighted + cosine * velocity
        force = self.force(half_weighted)
        for rho in WEAK_PARAMETERS:
            v = half_velocity - rho * tau * force
            yield rho, np.stack(
                (cosine * half_weighted + sine * v, -sine * half_weighted + cosine * v)
            )

    def solve_reference(self, tau, rho, settings):
        relative_tolerance, absolute_tolerance, max_step = settings

        def derivative(_, state):
            weighted, velocity = state.reshape(self.initial.shape)
            return tau * np.concatenate(
                (
                    self.frequencies * velocity,
                    -self.frequencies * weighted - rho * self.force(weighted),
                )
            )

        result = solve_ivp(
            derivative,
            (0.0, 1.0),
            self.initial.ravel(),
            method="DOP853",
            rtol=relative_tolerance,
            atol=absolute_tolerance,
            max_step=max_step,
            t_eval=[1.0],
        )
        if (
            not result.success
            or result.y.shape[1] != 1
            or (not np.isfinite(result.y).all())
        ):
            raise RuntimeError(f"DOP853 reference failed: {result.message}")
        return result.y[:, 0].reshape(self.initial.shape)


def run():
    rows = []
    for cutoff in CUTOFFS:
        model = StripGalerkin(cutoff)
        tau = C / math.sqrt(1 + cutoff**2)
        for rho, step in model.strang_steps(tau):
            coarse = model.solve_reference(tau, rho, CHECK)
            reference = model.solve_reference(tau, rho, REFERENCE)
            error = step - reference
            energy_error = float(np.linalg.norm(error))
            band_error = float(np.linalg.norm(error[1, model.high_odd_band]))
            reference_gap = float(np.linalg.norm(reference - coarse))
            if not (
                0.0 < energy_error < math.inf
                and 0.0 < band_error < math.inf
                and (reference_gap <= 0.01 * min(energy_error, band_error))
            ):
                raise RuntimeError(
                    f"Invalid first-step error or reference gap at N={cutoff}, rho={rho:g}"
                )
            normalization = rho * tau**1.5
            rows.append(
                {
                    "N": cutoff,
                    "rho": rho,
                    "tau": tau,
                    "energy_error": energy_error,
                    "scaled_energy_error": energy_error / normalization,
                    "scaled_band_velocity_error": band_error / normalization,
                    "refinement_difference_energy": reference_gap,
                }
            )
    return rows


def main(option):
    if option == "--archive":
        fixed = read("fixed")
    else:
        fixed = run()
        save("fixed", fixed)
    assert len(fixed) == 18
    assert all(
        (
            x["refinement_difference_energy"]
            <= 0.01
            * min(
                x["energy_error"],
                x["scaled_band_velocity_error"] * x["rho"] * x["tau"] ** 1.5,
            )
            for x in fixed
        )
    )
    t1 = [["N", "tau_N", "E1", "p_tau_obs", "scaled_band_velocity_error"]]
    prev = None
    for x in sorted(fixed, key=lambda a: a["N"]):
        if x["rho"] == 0.01:
            t1.append(
                [
                    int(x["N"]),
                    sci(x["tau"]),
                    sci(x["energy_error"]),
                    order(prev, x, "energy_error"),
                    sci(x["scaled_band_velocity_error"]),
                ]
            )
            prev = x
    table("1", t1)
    plots(1, fixed, out)


if __name__ == "__main__":
    main(mode())
