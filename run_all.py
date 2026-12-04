"""Orquestador parcial: P1 ejecutable; integración P2–P4 pendiente."""
import argparse
from ecolavado.data import ROOT, export_p1, load_inputs
from ecolavado.p1_outputs import generate_figures


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--p1-only',action='store_true',help='Ejecutar solamente la etapa disponible P1')
    args=parser.parse_args()
    export_p1(ROOT/'data')
    p1,directions=load_inputs(ROOT/'data')
    generate_figures(ROOT)
    print(p1.to_string()); print('\nDirecciones:',directions.to_dict())
    print('P1: datos y figuras generados correctamente.')
    if not args.p1_only:
        print('Integración completa pendiente: pesos/AHP (P2), compromiso (P3), sensibilidad y regresión/AHP híbrido (P4).')
        return 2
    return 0

if __name__=='__main__':
    raise SystemExit(main())
