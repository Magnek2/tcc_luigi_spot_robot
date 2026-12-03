"""Carregamento da cena e geração do campo de alturas."""
from .caminhos import RAIZ

import mujoco
import numpy as np


def criar_terreno(altura_maxima, rng_terreno):
    cena = RAIZ / 'modelo_spot' / 'boston_dynamics_spot' / 'scene_terreno_v5.xml'
    model = mujoco.MjModel.from_xml_path(str(cena))
    campo = model.hfield('relevo').id
    geom = model.geom('terreno').id
    nx, ny = int(model.hfield_ncol[campo]), int(model.hfield_nrow[campo])
    sx, sy = model.hfield_size[campo, :2]
    cx, cy = model.geom_pos[geom, :2]
    x, y = np.meshgrid(np.linspace(cx - sx, cx + sx, nx),
                       np.linspace(cy - sy, cy + sy, ny))
    fase = rng_terreno.uniform(0, 2 * np.pi, size=3)
    ondulacoes = (
        .50 + .24 * np.sin(8 * x + 2 * y + fase[0])
        + .17 * np.sin(5 * y - 3 * x + fase[1])
        + .09 * np.sin(16 * x + 9 * y + fase[2])
    )
    rampa = np.clip((x - .30) / .62, 0, 1)
    rampa = rampa**2 * (3 - 2 * rampa)
    relevo = rampa * ondulacoes
    relevo /= relevo.max()
    altura = altura_maxima * relevo
    endereco = int(model.hfield_adr[campo])
    model.hfield_data[endereco:endereco + nx * ny] = relevo.ravel()
    # MuJoCo exige escala vertical positiva mesmo no teste plano.
    model.hfield_size[campo, 2] = max(altura_maxima, 1e-6)
    return model, altura
