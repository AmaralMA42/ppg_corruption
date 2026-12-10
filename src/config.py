from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class SimulationConfig:
    L: int = 200
    amostras: int = 1
    total_passos: int = 500
    percent_avg_MC: float = 0.5  # percent final a tirar media termica
    cond_ini: int = 0   #  0 rand, 1 lines, 2 pizza, 3 ????, 4 C&D
    G: int = 5
    c: float = 1.0
    k: float = 0.1
    r: float = 3.5
    sigma: float = 1.05
    alpha: float = 0.2

    r_start: float = 2.5
    r_stop: float = 3.8
    r_npoints: int = 20
    alpha_start: float = 0.0
    alpha_stop: float = 0.35
    alpha_npoints: int = 30
    sig_start: float = 0.98
    sig_stop: float = 1.1
    sig_npoints: int = 20

    phaseport: str = 'r_sigma'  # r_alpha, r_sigma, alpha_sigma, all

    framerate: int = 5
    fpsgif: int = 5
    passo_filma_inicio: int = 0
    seed: int | None = 12345
    create_snapshot: bool = True
    absorbing_window: int = 10
    make_plots: bool = True
    compute_time_analysis: bool = True
    compress_output: bool = False
    freerange: bool = True
    print_param: bool = True
    fft_max_freq: float= 0.01 # | None = None

    @property
    def total_jog(self) -> int:
        return self.L * self.L

    @property
    def passos_media(self) -> int:
        return int(self.percent_avg_MC * self.total_passos)

    @property
    def root_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent

    @property
    def data_dir(self) -> Path:
        return self.root_dir / "data"

    @property
    def figures_dir(self) -> Path:
        return self.root_dir / "figures"

    def simulation_params(self) -> np.ndarray:
        return np.array(
            [self.r, self.G, self.c, self.sigma, self.k, self.alpha, self.cond_ini],
            dtype=np.float64
        )
