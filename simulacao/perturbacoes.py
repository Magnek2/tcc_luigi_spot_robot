"""Agenda e aplica os empurrões aleatórios do cenário."""
import numpy as np


class EmpurroesAleatorios:
    def __init__(self, args, rng):
        self.rng = rng
        self.faixa_forca = args.forca_aleatoria
        self.proximo = np.inf if args.sem_empurroes_aleatorios else self.rng.uniform(6, 9)
        self.termino = 0.0
        self.impulso = np.zeros(2)
        self.sem_forca = np.zeros(2)
        self.total = 0

    def forca(self, t, modo):
        if modo == 'EMERGENCIA':
            return self.sem_forca
        if t < self.termino:
            return self.impulso
        if t < self.proximo or modo != 'ANDAR':
            return self.sem_forca
        intensidade = self.rng.uniform(*self.faixa_forca)
        angulo = self.rng.uniform(0, 2 * np.pi)
        duracao = self.rng.uniform(.10, .18)
        self.impulso[:] = intensidade * np.array([np.cos(angulo), np.sin(angulo)])
        self.termino = t + duracao
        self.proximo = self.termino + self.rng.uniform(4, 7)
        self.total += 1
        fx, fy = self.impulso
        print(f'>>> EMPURRAO ALEATORIO {self.total}: t={t:.3f}s, '
              f'Fx={fx:.1f} N, Fy={fy:.1f} N, duracao={duracao:.3f}s')
        return self.impulso
