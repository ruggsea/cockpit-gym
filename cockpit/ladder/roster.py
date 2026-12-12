"""The roster: one YAML file per entered fighter under fighters/."""
import glob
import os
import re

import yaml

from .. import HOUSE, WEIGHT_CLASSES

REQUIRED = ("name", "owner", "class", "hf_repo", "revision", "base")
OPTIONAL = ("notes",)
SLUG = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
SHA = re.compile(r"^[0-9a-f]{40}$")


class RosterError(ValueError):
    pass


def load_entry(path, allow_local=False):
    """Read and validate one fighter file. `allow_local` accepts `revision: local` with a folder as hf_repo
    (a fighter on this machine, for trying the weigh-in; never on the ladder)."""
    slug = os.path.splitext(os.path.basename(path))[0]
    if not path.endswith(".yaml"):
        raise RosterError("%s: fighter files end in .yaml" % path)
    if not SLUG.match(slug) or slug in HOUSE:
        raise RosterError("%s: the file name must be a slug of lower-case letters, digits and dashes, and not a "
                          "house fighter's name" % path)
    try:
        with open(path) as f:
            d = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise RosterError("%s: not valid YAML: %s" % (path, e)) from e
    if not isinstance(d, dict):
        raise RosterError("%s: expected a mapping of fields" % path)
    missing = [k for k in REQUIRED if not d.get(k)]
    unknown = [k for k in d if k not in REQUIRED + OPTIONAL]
    if missing or unknown:
        raise RosterError("%s: missing fields %s, unknown fields %s" % (path, missing, unknown))
    if d["class"] not in WEIGHT_CLASSES:
        raise RosterError("%s: unknown class %r, expected one of %s" % (path, d["class"], sorted(WEIGHT_CLASSES)))
    rev = str(d["revision"])
    if not (SHA.match(rev) or (allow_local and rev == "local")):
        raise RosterError("%s: revision must be a full 40-character commit sha, got %r" % (path, rev))
    return {**{k: str(d[k]) for k in REQUIRED}, "notes": str(d.get("notes") or ""), "slug": slug}


def person(entry):
    """Who a fighter belongs to: the Hugging Face user or organisation in `hf_repo`. A local folder
    (`revision: local`) has none, so its `owner` field stands in."""
    repo = entry["hf_repo"]
    if entry["revision"] == "local" or repo.startswith(("/", ".")) or repo.count("/") != 1:
        return "owner:" + entry["owner"].lower()
    return repo.split("/")[0].lower()


def load_roster(directory="fighters", allow_local=False):
    """slug -> entry for every fighters/*.yaml. Raises on the first invalid file, duplicate name, or second
    fighter of one person. One fighter per Hugging Face user: a new fighter replaces that person's file."""
    roster, names, people = {}, {}, {}
    for path in sorted(glob.glob(os.path.join(directory, "*.yaml"))):
        e = load_entry(path, allow_local)
        who = person(e)
        if who in people:
            raise RosterError("%s: %s already has a fighter on the roster (%s). One fighter per Hugging Face user: "
                              "to enter a new one, replace that file"
                              % (path, who.replace("owner:", ""), people[who]))
        people[who] = e["slug"]
        if e["name"].lower() in names:
            raise RosterError("%s: the name %r is already used by %s" % (path, e["name"], names[e["name"].lower()]))
        names[e["name"].lower()] = e["slug"]
        roster[e["slug"]] = e
    return roster
