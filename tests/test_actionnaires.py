import numpy as np
import pandas as pd

from ig.donnees import treize_f


def test_fcap_et_filtres():
    # 3 entreprises (cap 100, 100, 200, cours 1) ; gérant 1 = actif, gérant 2 = indiciel
    pos = pd.DataFrame({"gerant": [1, 1, 2, 2, 2], "i": [0, 1, 0, 1, 2], "actions": [10, 20, 5, 5, 10.0]})
    pr = treize_f.fcap_trimestre(pos, None, np.ones(3), np.array([100, 100, 200.0]), {2})
    d = {(i, j): (t, ind, n) for i, j, t, ind, n in pr[["i", "j", "fcap_tous", "fcap_indiciels", "n_communs"]].values}
    # paire (0,1) : (10+20 + 5+5) / 200 ; part indicielle (5+5)/200 ; 2 gérants communs
    assert np.allclose(d[(0, 1)][:2], [40 / 200, 10 / 200]) and d[(0, 1)][2] == 2
    # paire (0,2) : seul l'indiciel est commun : (5+10)/300
    assert np.allclose(d[(0, 2)][:2], [15 / 300, 15 / 300])
    dispo = np.ones(3, bool)
    v, w = treize_f.voisins(pr, dispo, 3, 2, avec_indiciels=True)
    assert v[0, 0] == 1 and v[0, 1] == 2
    v, w = treize_f.voisins(pr, dispo, 3, 2, avec_indiciels=False)
    assert v[0, 0] == 1 and v[0, 1] == -1          # sans indiciels, 0 et 2 ne sont plus reliés
    assert np.isclose(w[0, 0], 30 / 200)
