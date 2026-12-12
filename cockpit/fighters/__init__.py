from .. import HOUSE


def load_fighter(spec, seed=None):
    """'standing' | 'random' | '<hf repo or local folder>[@revision]' -> a fighter."""
    if spec in HOUSE:
        from .scripted import house
        return house(spec, seed)
    from .hf_text import HFTextFighter
    repo, _, revision = spec.partition("@")
    return HFTextFighter(repo, revision or None)
