"""Diseño de la validación espacial sin fuga de información por cuencas anidadas.

Idea central: dos cuencas comparten área si y solo si una está aguas arriba de la
otra. Con `downstream_gauge_id` (estación inmediatamente aguas abajo) se reconstruye
el árbol completo de cada grupo anidado:
  - ancestros(g)    = estaciones aguas abajo de g (su cuenca CONTIENE a g)
  - descendientes(g) = estaciones aguas arriba de g (su cuenca está DENTRO de g)
Si g está en prueba, ningún ancestro ni descendiente puede estar en entrenamiento.
"""
import numpy as np
import pandas as pd


def construir_arbol(estaciones):
    """Devuelve dos diccionarios gauge_id -> set: ancestros y descendientes."""
    abajo = dict(zip(estaciones.gauge_id, estaciones.downstream_gauge_id))
    ancestros = {}
    for g in estaciones.gauge_id:
        cadena, actual = set(), g
        while abajo.get(actual, "NONE") not in ("NONE", None) and not pd.isna(abajo.get(actual)):
            actual = abajo[actual]
            cadena.add(actual)
        ancestros[g] = cadena
    descendientes = {g: set() for g in estaciones.gauge_id}
    for g, anc in ancestros.items():
        for a in anc:
            descendientes[a].add(g)
    return ancestros, descendientes


def solapados(g, ancestros, descendientes):
    """Cuencas que comparten área con g (aguas arriba o aguas abajo)."""
    return ancestros[g] | descendientes[g]


def unidades_independientes(estaciones, area, area_max=75_000):
    """Asigna cada estación a una 'unidad' de validación cuyas áreas no se solapan con otras.

    - Grupos anidados con todas sus cuencas <= area_max: la unidad es el grupo completo
      (nested_group_id), como en GroupKFold.
    - Estaciones con área > area_max (troncales de grandes ríos): se marcan como 'trunk'.
      Contienen a muchas subcuencas, así que no pueden ir a prueba sin vaciar el
      entrenamiento de toda la cuenca; quedan fuera de la validación espacial.
    - Por debajo de una troncal, cada subárbol cuya raíz tiene área <= area_max es una
      unidad independiente (p. ej. Urubamba en Km 105, Mantaro en Puente Breña).
    Devuelve una Serie gauge_id -> id de unidad ('trunk' para las troncales).
    """
    ancestros, _ = construir_arbol(estaciones)
    area = area.reindex(estaciones.gauge_id)
    unidad = {}
    for g in estaciones.gauge_id:
        if area[g] > area_max:
            unidad[g] = "trunk"
            continue
        # Subir por la cadena mientras el ancestro siga siendo "pequeño": la raíz de la
        # unidad es el ancestro más aguas abajo con área <= area_max.
        raiz = g
        for a in sorted(ancestros[g], key=lambda x: area[x]):
            if area[a] <= area_max:
                raiz = a
            else:
                break
        unidad[g] = raiz
    return pd.Series(unidad, name="unidad")


def asignar_folds(unidades, pesos, k=5, semilla=42):
    """Reparte unidades en k folds equilibrando el número de cuencas.

    unidades: Serie gauge_id -> unidad (sin troncales).
    pesos: DataFrame indexado por gauge_id con columnas numéricas a equilibrar
           (p. ej. entrenamiento=1, frecuencia=1/0).
    Algoritmo voraz: unidades de mayor a menor (desempate aleatorio con la semilla);
    cada una va al fold donde, tras sumarla, la carga queda más pareja: se minimiza
    la suma de cuadrados de la fracción de cada columna que recibe cada fold.
    """
    rng = np.random.default_rng(semilla)
    cols = list(pesos.columns)
    tabla = pesos.join(unidades).groupby("unidad").sum()
    tabla["azar"] = rng.random(len(tabla))
    tabla = tabla.sort_values([cols[0], "azar"], ascending=[False, True])
    total = np.maximum(tabla[cols].sum().to_numpy(float), 1)
    carga = np.zeros((k, len(cols)))
    fold_unidad = {}
    for u, fila in tabla.iterrows():
        v = fila[cols].to_numpy(float)
        costo = [(((carga[f] + v) / total) ** 2).sum() - ((carga[f] / total) ** 2).sum()
                 for f in range(k)]
        f = int(np.argmin(costo))
        carga[f] += v
        fold_unidad[u] = f
    return unidades.map(fold_unidad).rename("fold")


def verificar_sin_fuga(folds, estaciones):
    """Comprueba que ninguna cuenca de prueba comparta área con una de entrenamiento.

    folds: Serie gauge_id -> fold (solo las cuencas que participan).
    Devuelve una lista de pares (prueba, entrenamiento, fold) con conflicto (vacía = OK).
    """
    ancestros, descendientes = construir_arbol(estaciones)
    conflictos = []
    for f in sorted(folds.unique()):
        prueba = set(folds.index[folds == f])
        entrena = set(folds.index[folds != f])
        for g in prueba:
            for h in solapados(g, ancestros, descendientes) & entrena:
                conflictos.append((g, h, f))
    return conflictos
