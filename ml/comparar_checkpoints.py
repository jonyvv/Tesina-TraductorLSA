# -*- coding: utf-8 -*-
"""
Compara DOS checkpoints servibles sobre la particion de prueba, de forma
emparejada.

    python ml/comparar_checkpoints.py

Por que no alcanza con restar los dos `test_accuracy`
-----------------------------------------------------
`ml/comparar_modelos.py` compara dos reportes LOSO que se corrieron sobre el
MISMO cache. Esto es el otro caso: dos modelos entrenados sobre extracciones
DISTINTAS del mismo dataset. Cada uno tiene que evaluarse con el cache de su
propia extraccion —son otra distribucion de features, alimentarlo con la
equivocada no mide nada— y eso trae dos problemas que los `.json` de cada
modelo no resuelven:

1. La extraccion nueva recupera secuencias que la vieja descartaba, asi que los
   dos conjuntos de prueba no tienen el mismo tamanio (592 contra 626). Restar
   las medias compara poblaciones distintas.
2. Con una sola particion y dos sujetos de prueba, una diferencia de pocos
   puntos puede ser ruido. Hace falta la prueba pareada, no la resta.

Lo que hace: empareja los videos por nombre de archivo, informa la exactitud
restringida a los que estan en los dos caches, y corre McNemar exacto sobre
esas secuencias comunes. Informa tambien las recuperadas y las perdidas.

Validacion de que la medicion es correcta: las medias globales que imprime
coinciden digito a digito con el `test_accuracy` del `.json` de cada modelo.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from lsa64.cache import load_cache  # noqa: E402
from lsa64.config import MODELS_DIR, REPORTS_DIR  # noqa: E402
from lsa64.training import _apply_frame_filter, _apply_min_seq_len  # noqa: E402

CACHE_DIR = Path.cwd() / ".lsa64_cache"
MAPA_LABELS = Path(__file__).resolve().parent / "lsa64_labels.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Comparacion emparejada de dos checkpoints")
    p.add_argument("--nuevo", type=str, default=str(MODELS_DIR / "modelo_lsa64_lstm.pt"))
    p.add_argument("--cache-nuevo", type=str, default=str(CACHE_DIR / "features_video_conf04.npz"))
    p.add_argument("--viejo", type=str, default=str(MODELS_DIR / "modelo_lsa64_lstm.imagen06.pt"))
    p.add_argument("--cache-viejo", type=str, default=str(CACHE_DIR / "features_lsa64.npz"))
    p.add_argument("--min-seq-len", type=int, default=8)
    p.add_argument(
        "--keep-empty-frames",
        action="store_true",
        help="no descartar los cuadros sin mano (tiene que coincidir con el entrenamiento)",
    )
    p.add_argument("--output", type=str, default=str(REPORTS_DIR / "comparacion_checkpoints.json"))
    return p.parse_args()


def numero_de_clase(etiqueta: str, mapa_nombres: dict[str, int]) -> int:
    """1..64 a partir de la etiqueta, venga como id canonico o como nombre.

    Los dos caches no etiquetan igual: el viejo guarda `clase_NN` y el nuevo
    guarda el nombre de la sena (se extrajo con --labels-map). Comparar por
    etiqueta daria diferencias falsas, asi que todo se lleva al numero.
    """
    match = re.fullmatch(r"clase_(\d+)", etiqueta)
    if match:
        return int(match.group(1))
    if etiqueta not in mapa_nombres:
        raise KeyError(f"La etiqueta {etiqueta!r} no esta en {MAPA_LABELS.name}")
    return mapa_nombres[etiqueta]


def numero_del_archivo(nombre: str) -> int:
    """LSA64 nombra los videos NNN_SSS_RRR.mp4, con NNN el numero de sena."""
    return int(nombre.split("_")[0])


def cargar_checkpoint(ruta: Path):
    import torch

    from common.models.lsa64 import BiLSTMClassifier

    ck = torch.load(ruta, map_location="cpu", weights_only=False)
    clases = [str(c) for c in ck["label_classes"]]
    modelo = BiLSTMClassifier(
        input_size=int(ck["feature_vector_length"]),
        hidden_size=int(ck["hidden_size"]),
        num_classes=len(clases),
    )
    modelo.load_state_dict(ck["model_state_dict"])
    modelo.eval()
    return modelo, clases


def sujetos_de_prueba(ruta_modelo: Path) -> list[str]:
    """Salen del `.json` que acompania al checkpoint: son los que ese modelo
    nunca vio. Sin eso la comparacion incluiria sujetos de entrenamiento."""
    meta = ruta_modelo.with_suffix(".json")
    if not meta.exists():
        raise SystemExit(f"Falta {meta.name}: sin el no se sabe que sujetos son de prueba.")
    return list(json.loads(meta.read_text(encoding="utf-8"))["split"]["test_subjects"])


def secuencias_de_prueba(cache_path: Path, sujetos: list[str], args) -> dict:
    cache = load_cache(cache_path)
    cache = _apply_min_seq_len(_apply_frame_filter(cache, args.keep_empty_frames), args.min_seq_len)
    porvideo = {}
    for seq, subj, ruta in zip(cache.sequences, cache.subjects, cache.paths):
        if subj in sujetos:
            porvideo[os.path.basename(str(ruta).replace(chr(92), "/"))] = (seq, subj)
    return porvideo


def evaluar(modelo, clases, datos: dict, mapa_nombres: dict[str, int]) -> dict:
    import torch

    aciertos = {}
    for video, (seq, subj) in datos.items():
        tensor = torch.tensor(np.asarray(seq, dtype=np.float32)).unsqueeze(0)
        largos = torch.tensor([tensor.shape[1]], dtype=torch.long)
        with torch.no_grad():
            indice = int(torch.argmax(modelo(tensor, largos), dim=1)[0])
        predicho = numero_de_clase(clases[indice], mapa_nombres)
        aciertos[video] = {
            "ok": predicho == numero_del_archivo(video),
            "predicho": predicho,
            "real": numero_del_archivo(video),
            "sujeto": subj,
        }
    return aciertos


def mcnemar_exacto(solo_nuevo: int, solo_viejo: int) -> float | None:
    try:
        from scipy.stats import binomtest
    except ModuleNotFoundError:
        return None
    if solo_nuevo + solo_viejo == 0:
        return 1.0
    return float(binomtest(solo_nuevo, solo_nuevo + solo_viejo, 0.5).pvalue)


def main() -> None:
    args = parse_args()
    mapa_nombres = {
        nombre: int(numero)
        for numero, nombre in json.loads(MAPA_LABELS.read_text(encoding="utf-8")).items()
    }

    reporte = {"min_seq_len": args.min_seq_len, "keep_empty_frames": args.keep_empty_frames}
    lados = {}
    for lado, ruta_modelo, ruta_cache in [
        ("viejo", Path(args.viejo), Path(args.cache_viejo)),
        ("nuevo", Path(args.nuevo), Path(args.cache_nuevo)),
    ]:
        for ruta in (ruta_modelo, ruta_cache):
            if not ruta.exists():
                raise SystemExit(f"No existe {ruta}")
        sujetos = sujetos_de_prueba(ruta_modelo)
        datos = secuencias_de_prueba(ruta_cache, sujetos, args)
        modelo, clases = cargar_checkpoint(ruta_modelo)
        lados[lado] = evaluar(modelo, clases, datos, mapa_nombres)
        media = float(np.mean([r["ok"] for r in lados[lado].values()]))
        reporte[lado] = {
            "modelo": str(ruta_modelo),
            "cache": str(ruta_cache),
            "sujetos_prueba": sujetos,
            "n_secuencias": len(datos),
            "accuracy": media,
        }
        print(f"{lado:>5}: {ruta_modelo.name:<32} {media * 100:5.2f}% sobre {len(datos)} secuencias")

    viejo, nuevo = lados["viejo"], lados["nuevo"]
    comunes = sorted(set(viejo) & set(nuevo))
    ok_v = np.array([viejo[k]["ok"] for k in comunes])
    ok_n = np.array([nuevo[k]["ok"] for k in comunes])
    solo_nuevo = int(((~ok_v) & ok_n).sum())
    solo_viejo = int((ok_v & (~ok_n)).sum())
    p_valor = mcnemar_exacto(solo_nuevo, solo_viejo)

    recuperadas = sorted(set(nuevo) - set(viejo))
    perdidas = sorted(set(viejo) - set(nuevo))
    reporte["restringido"] = {
        "n_comunes": len(comunes),
        "accuracy_viejo": float(ok_v.mean()),
        "accuracy_nuevo": float(ok_n.mean()),
        "discordantes": solo_nuevo + solo_viejo,
        "solo_acierta_nuevo": solo_nuevo,
        "solo_acierta_viejo": solo_viejo,
        "mcnemar_exacto_p": p_valor,
    }
    reporte["recuperadas"] = {
        "n": len(recuperadas),
        "accuracy": float(np.mean([nuevo[k]["ok"] for k in recuperadas])) if recuperadas else None,
    }
    reporte["perdidas"] = {"n": len(perdidas), "videos": perdidas}
    reporte["por_sujeto"] = {
        subj: {
            "n": sum(1 for k in comunes if viejo[k]["sujeto"] == subj),
            "accuracy_viejo": float(np.mean([viejo[k]["ok"] for k in comunes
                                             if viejo[k]["sujeto"] == subj])),
            "accuracy_nuevo": float(np.mean([nuevo[k]["ok"] for k in comunes
                                             if viejo[k]["sujeto"] == subj])),
        }
        for subj in sorted({r["sujeto"] for r in viejo.values()})
    }

    print()
    print(f"Restringido a los {len(comunes)} videos comunes:")
    print(f"  viejo {ok_v.mean() * 100:.2f}%  ->  nuevo {ok_n.mean() * 100:.2f}%  "
          f"({(ok_n.mean() - ok_v.mean()) * 100:+.2f} puntos)")
    print(f"  discordantes {solo_nuevo + solo_viejo} "
          f"(solo nuevo {solo_nuevo}, solo viejo {solo_viejo})")
    print(f"  McNemar exacto: p = {p_valor:.3g}" if p_valor is not None
          else "  McNemar: falta scipy")
    if recuperadas:
        print(f"  recuperadas: {len(recuperadas)} al "
              f"{reporte['recuperadas']['accuracy'] * 100:.1f}%")
    print(f"  perdidas: {len(perdidas)}")
    print()
    for subj, r in reporte["por_sujeto"].items():
        print(f"  {subj}: {r['accuracy_viejo'] * 100:5.1f}% -> {r['accuracy_nuevo'] * 100:5.1f}% "
              f"(n={r['n']})")

    salida = Path(args.output)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(json.dumps(reporte, ensure_ascii=False, indent=2), encoding="utf-8")
    print()
    print(f"[OK] Reporte guardado en: {salida}")


if __name__ == "__main__":
    main()
