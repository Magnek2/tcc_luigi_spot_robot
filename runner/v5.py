"""Conecta o cenário da v5 ao loop compartilhado."""
from simulacao.executar import main as simular
from simulacao.cenario import CenarioTerreno


def main(argv=None):
    return simular(argv, cenario=CenarioTerreno())
