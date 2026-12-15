"""Ejecución secuencial de los nueve laboratorios de la pregunta 1."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
STEPS = sorted((ROOT/'src').glob('[0-9][0-9]_*.py'))
assert len(STEPS) == 9
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--demo', action='store_true', help='Prueba funcional con fotos sintéticas')
parser.add_argument('--desde', type=int, default=1, choices=range(1,10), help='Reanudar desde esta etapa')
parser.add_argument('--salida',type=Path,default=ROOT/'ejecuciones')
args = parser.parse_args()
if not __debug__:
    raise RuntimeError('No desactive las comprobaciones de Python.')
dest = args.salida.resolve()/('demo' if args.demo else 'real')
work = dest/'Parcial_P1'
work.mkdir(parents=True,exist_ok=True)
env = dict(os.environ, TS207_SALIDA=str(dest),TS207_DEMO=str(int(args.demo)),MPLBACKEND='Agg',
           PYTHONHASHSEED='42',PYTHONUNBUFFERED='1')
if args.demo and args.desde == 1:
    from src.demo import crear
    crear(work, STEPS[0])
for i,script in enumerate(STEPS,1):
    if i<args.desde:
        continue
    print(f'[{i}/9] {script.stem}',flush=True)
    subprocess.run([sys.executable,str(script)],cwd=ROOT,env=env,check=True)
for nombre in ['preparacion_P1','CNN_A_resultados','ResNet18_B_resultados','Evaluacion_Dominios_resultados',
               'Ocho_Pixeles_resultados','GradCAM_resultados','ResNet18_D_resultados','FewShot_resultados',
               'Calibracion_resultados']:
    with zipfile.ZipFile(work/(nombre+'.zip')) as z:
        assert z.testzip() is None
print('Nueve paquetes comprobados en', work)
