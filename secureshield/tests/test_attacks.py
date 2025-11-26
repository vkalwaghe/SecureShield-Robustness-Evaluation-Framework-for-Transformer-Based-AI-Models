import importlib


def test_attacks_module_importable():
    m = importlib.import_module('secureshield.attacks')
    assert hasattr(m, 'fgsm_embedding_attack')
    assert hasattr(m, 'pgd_embedding_attack')
    assert hasattr(m, 'textfooler_attack')

