"""The characters that would hide or reshape a text shown to a person."""

#: The Unicode categories of controls, invisible formatting such as a direction override, lone surrogates and the two
#: line separators. A shown value with one could read as another value, or break the line it is on.
UNSHOWN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
