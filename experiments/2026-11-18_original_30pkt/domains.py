"""Use the named split shipped with 30pktTCNET. Record approximated wildcard mappings."""
import re
from functools import lru_cache

from cesnet_models.models import Model_30pktTCNET_256_Weights as Weights

sets = Weights.DEFAULT.value.meta["domains"]
domains = sum((sets[s] for s in ("train_domains","validation_domains","test_domains")), [])
assert len(set(domains)) == len(domains) == 2000
index = {name:i for i,name in enumerate(domains)}
patterns = []
for name, i in index.items():
    if "$" in name:
        # The released labels expose template strings, but not their original source regexes.
        # Match a single DNS label fragment, never a dot or an empty label.
        pattern = re.escape(name).replace(r"\$LOC", "[a-z0-9-]+").replace(r"\$X", "[a-z0-9-]+")
        patterns.append((re.compile(pattern),i))

@lru_cache(maxsize=250000)
def map_sni(raw):
    name = ".".join(raw.decode("ascii","ignore").lower().rstrip(".").split(".")[-4:])
    if name in index:
        return index[name]
    hits = [i for pat,i in patterns if pat.fullmatch(name)]
    return hits[0] if len(hits)==1 else -1
