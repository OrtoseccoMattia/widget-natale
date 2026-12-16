# widget-natale

Sfondi per 4 widget della Home di iPhone (tema "Spider-man a tema natalizio"), ognuno in 3 formati:
small 486×486 · medium 1026×486 · large 1026×1074.

| Widget | small | medium | large |
|---|---|---|---|
| Orologio | `orologio-small.png` | `orologio-medium.png` | `orologio-large.png` |
| Conto alla rovescia | `countdown-small.png` | `countdown-medium.png` | `countdown-large.png` |
| Siti + GitHub | `dev-small.png` | `dev-medium.png` | `dev-large.png` |
| Musica Last.fm | `musica-small.png` | `musica-medium.png` | `musica-large.png` |

Le immagini sono generate in modo procedurale con Python (Pillow + numpy + scipy): `src/`.
Le zone testo di ogni formato sono lasciate scure e uniformi; `python src/check.py <cartella>` crea le anteprime di controllo.

```
pip install pillow numpy scipy
cd src && python orologio.py && python countdown.py && python dev.py && python musica.py
```
