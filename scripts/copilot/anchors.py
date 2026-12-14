"""Recover physical character positions for the existing NFKC/space-normalized references."""
import re
import unicodedata


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def anchor(text, quote):
    offset = text.find(quote)
    if offset >= 0:
        return offset, offset + len(quote), 'verbatim'
    normalized, positions = [], []
    # The legacy reference contract permits whitespace and compatibility glyph
    # changes. Track every original codepoint and verify the inverse mapping.
    for m in re.finditer(r'\s+|\S[\u0300-\u036f]*', text):
        value = ' ' if m.group().isspace() else unicodedata.normalize('NFKC', m.group())
        normalized.extend(value)
        positions.extend([m.span()] * len(value))
    target = normalize(quote)
    i = ''.join(normalized).find(target)
    if i < 0 or not target:
        raise ValueError('Reference not present')
    a, b = positions[i][0], positions[i+len(target)-1][1]
    if normalize(text[a:b]) != target:
        raise ValueError('Irreversible normalized match')
    return a, b, 'normalized'
