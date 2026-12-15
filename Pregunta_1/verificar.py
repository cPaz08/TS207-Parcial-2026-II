"""Audita los resultados de Colab sin entrenar redes ni descargar datos."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, confusion_matrix
import json

R=Path(__file__).resolve().parent/'resultados'

def csv(f):
    return pd.read_csv(R/f,keep_default_na=False)

def check(a,b):
    np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-6)

df=csv('01/manifiesto.csv')
assert df.ruta.is_unique and len(df)==15462
for col in ['grupo','sha256']:
    assert df.groupby(col)[['split','dominio']].nunique().max().max()==1
test=df.query("split=='test'").set_index('ruta')
val=df.query("dominio=='PV' and split=='val'").set_index('ruta')
assert len(val)==2139 and len(test)==2249
for paso,epoca in [('02',14),('03',10),('07',5)]:
    h=csv(paso+'/historial.csv')
    assert h.loc[h.val_f1.idxmax(),'epoca']==epoca
    check(h.val_f1.max(),csv(paso+'/validacion_por_clase.csv')['f1-score'].mean())

p=csv('04/predicciones.csv')
assert len(p)==4498 and not p.duplicated(['modelo','ruta']).any()
cam=csv('06/por_imagen.csv')
union=p.merge(cam,on=['modelo','dominio','ruta'],validate='one_to_one')
assert len(union)==4498 and union.clase_predicha.eq(union.predicha).all()
ca=csv('09/metricas.csv').set_index(['modelo','dominio','etapa'])
temperaturas=csv('09/temperaturas.csv').set_index('modelo')
met=csv('04/metricas.csv').set_index(['modelo','dominio'])
v=np.load(R/'09/logits_validacion.npz',allow_pickle=False)
assert np.array_equal(v['rutas'],val.index)
def nll(Z,y,T):
    x=Z.astype(float)/T
    return np.mean(logsumexp(x,axis=1)-x[np.arange(len(y)),y])
for m in ['CNN','ResNet18']:
    opt=minimize_scalar(lambda u:nll(v[m],val.id.values,np.exp(u)),bounds=(-np.log(100),np.log(100)),
                        method='bounded',options={'xatol':1e-8})
    T=np.exp(opt.x)
    check(T,temperaturas.loc[m,'T'])
    check([nll(v[m],val.id.values,1.),opt.fun],temperaturas.loc[m,['NLL_original','NLL_ajustada']].values)
    print(m,'T',round(T,6))
    for d in ['PV','PD']:
        g=p[(p.modelo==m)&(p.dominio==d)]
        assert set(g.ruta)==set(test[test.dominio==d].index)
        y=test.loc[g.ruta].id.to_numpy()
        Z=g[[f'logit_{j}' for j in range(12)]].to_numpy()
        pred=Z.argmax(1)
        assert np.array_equal(pred,g.pred) and np.array_equal(y,g.real)
        ok=pred==y
        check([ok.mean(),f1_score(y,pred,average='macro')],met.loc[(m,d),['exactitud','f1_macro']].values)
        check(confusion_matrix(y,pred),pd.read_csv(R/f'04/{m}_{d}_conteos.csv',index_col=0).values)
        for fase,temp in [('original',1.),('calibrada',T)]:
            prob=softmax(Z/temp,axis=1)
            assert np.array_equal(prob.argmax(1),pred)
            conf=prob.max(1)
            idx=np.minimum((conf*10).astype(int),9)
            ece=100*np.abs(np.bincount(idx,weights=conf-ok)).sum()/len(y)
            fila=ca.loc[(m,d,fase)]
            check([ece,nll(Z,y,temp),100*conf.mean(),100*ok.mean()],
                  [fila.ECE_pp,fila.NLL,fila.confianza_pct,fila.exactitud_pct])
            print(d,fase,'ECE',round(ece,4),'NLL',round(fila.NLL,4))
    crit=cam.query("modelo==@m and estado=='valida'").astype({'dentro':float,'area':float})
    assert len(crit)==2143
    ficha=csv('06/resumen.csv').set_index('modelo').loc[m]
    check(100*crit[['dentro','area']].mean(),[ficha.dentro_pct,ficha.area_pct])
o=csv('05/predicciones.csv')
assert len(o)==2150 and o.clase.eq(o.prediccion).sum()==1257
check(csv('05/metricas.csv').exactitud,[1/12,319/2150,1257/2150])
d=csv('07/predicciones_D.csv')
ef=csv('07/efecto_mitigacion.csv').set_index('metrica')
for dom,g in d.groupby('dominio'):
    assert np.array_equal(test.loc[g.ruta].id,g.id)
    check([100*g.id.eq(g.pred).mean(),100*f1_score(g.id,g.pred,average='macro')],
          ef.loc[['exactitud','f1_macro'],dom+'_D_pct'])
s=csv('08/seleccion.csv')
assert s.equals(csv('01/reserva_plantdoc.csv')[s.columns]) and set(s.grupo).isdisjoint(test.grupo)
few=csv('08/metricas.csv').set_index('k')
for k,g in csv('08/predicciones.csv').groupby('k'):
    assert len(g)==99 and np.array_equal(test.loc[g.ruta].id,g.id)
    check([g.id.eq(g.pred).mean(),f1_score(g.id,g.pred,average='macro')],few.loc[k,['exactitud','f1_macro']])
    if k==0:
        assert np.array_equal(p.query("modelo=='ResNet18'").set_index('ruta').loc[g.ruta].pred,g.pred)
print('Comprobaciones de las nueve etapas superadas.')
