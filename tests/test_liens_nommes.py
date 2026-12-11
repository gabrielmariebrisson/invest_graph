"""Audit v4 N5 : un nom plus long ne désigne pas la société dont il commence par le nom (embouteilleurs ≠ Coca-Cola)."""
from ig.donnees import liens_nommes as ln


def _dico():
    d = {ln.cle("The Coca-Cola Company"): 21344, ln.cle("Walmart Inc."): 104169}
    return d, {k.replace(" ", ""): v for k, v in d.items()}


def test_embouteilleurs_non_rattaches_a_coca_cola():
    d, se = _dico()
    assert ln.rapprocher("CocaColaConsolidatedMember", d, se) is None
    assert ln.rapprocher("CocaColaEuropeanPartnersMember", d, se) is None
    assert ln.rapprocher("CocaColaCompanyMember", d, se) == 21344


def test_mots_neutres_acceptes():
    d, se = _dico()
    assert ln.rapprocher("WalmartIncAndSubsidiariesMember", d, se) == 104169
    assert ln.rapprocher("WalmartStoresMember", d, se) == 104169
