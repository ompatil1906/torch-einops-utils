from __future__ import annotations

import inspect
import re
import sys
from collections import namedtuple
from functools import wraps
from math import prod

import torch
from torch import is_tensor

# constants

ANONYMOUS_AXES = ('1', '_')
DELIMITERS = '()[]'
NAME_RE = re.compile(r'[\w\-]+')

SYM_INT = getattr(torch, 'SymInt', int)
_ASSERT_TYPES = (int, SYM_INT, tuple, list) if SYM_INT is not int else (int, tuple, list)
_INT_TYPES = (int, SYM_INT) if SYM_INT is not int else int

_is_compiling = getattr(getattr(torch, 'compiler', None), 'is_compiling', lambda: False)

_MISSING = object()
_FAILED = object()
_END_ZERO_SLICE = slice(sys.maxsize, sys.maxsize)

_PATTERN_CACHE = {}
_MAX_CACHE_SIZE = 512

# exceptions

class ShapeError(AssertionError):
    pass

# helpers

def exists(val):
    return val is not None

def default(val, d):
    return val if exists(val) else d() if callable(d) else d

def divisible_by(num, den):
    return (num % den) == 0 if den != 0 else num == 0

def is_anonymous_or_num(name):
    return name in ANONYMOUS_AXES or name.isdigit()

def _pos(loc, ndim):
    return loc if loc >= 0 else ndim + loc

# compiled pattern
# a pattern has at most one variable-length ellipsis, so every factor sits at a static coordinate:
#   int >= 0 -> offset from the left
#   int < 0  -> offset from the right (after a variable-length ellipsis)
#   slice    -> fixed- or variable-length ellipsis span
#   None     -> axis inside a product group, solved at match time

Group = namedtuple('Group', ('loc', 'names', 'lit_prod', 'has_wildcard', 'repr'))

class Pattern:
    __slots__ = (
        'axes', 'ellipsis_slice', 'fixed_ndim', 'group_pos', 'groups',
        'has_arrow', 'has_var', 'is_simple', 'literals', 'out_axes',
        'pattern', 'selection', 'size_index',
    )

    def __init__(self, **fields):
        for k, v in fields.items():
            setattr(self, k, v)

# parsing and compilation

def _validate_name(name, pattern):
    if not is_anonymous_or_num(name):
        assert NAME_RE.fullmatch(name), f'pattern "{pattern}" has invalid axis name "{name}"'

def _parse_ellipsis(tok, pattern):
    assert tok.count('...') == 1, f'pattern "{pattern}" has invalid ellipsis "{tok}"'
    prefix, suffix = tok.split('...')

    if suffix.isdigit():
        name, length = prefix or None, int(suffix)
    elif suffix:
        assert not prefix, f'pattern "{pattern}" has invalid ellipsis "{tok}"'
        name, length = suffix, None
    else:
        name, length = prefix or None, None

    if exists(name):
        assert not is_anonymous_or_num(name), f'pattern "{pattern}" has invalid ellipsis name "{name}"'
        _validate_name(name, pattern)

    return name, length

def _tokenize(src, pattern):
    # each factor is ('axis', name, selected), ('group', items, False), or ('ellipsis', name, length, selected)

    factors = []
    i, n = 0, len(src)

    while i < n:
        ch = src[i]

        if ch.isspace():
            i += 1
            continue

        if ch == '(':
            j = src.find(')', i)
            assert j != -1, f'pattern "{pattern}" has an unclosed parenthesis'

            inner = src[i + 1:j]
            assert '(' not in inner, f'pattern "{pattern}" has nested parentheses, which are not supported'
            assert '[' not in inner and ']' not in inner, f'pattern "{pattern}" cannot select axes inside a group'

            items = inner.split()
            assert items, f'pattern "{pattern}" has an empty group'

            if len(items) == 1 and '...' in items[0]:
                factors.append(('ellipsis', *_parse_ellipsis(items[0], pattern), False))
            else:
                for item in items:
                    _validate_name(item, pattern)
                factors.append(('group', tuple(items), False))

            i = j + 1
            continue

        if ch == '[':
            j = src.find(']', i)
            assert j != -1, f'pattern "{pattern}" has an unclosed bracket'

            inner = src[i + 1:j]
            assert not any(c in inner for c in DELIMITERS), f'pattern "{pattern}" has invalid nested syntax inside brackets'

            items = inner.split()
            assert items, f'pattern "{pattern}" has an empty bracket'

            for item in items:
                if '...' in item:
                    factors.append(('ellipsis', *_parse_ellipsis(item, pattern), True))
                else:
                    _validate_name(item, pattern)
                    assert not is_anonymous_or_num(item), f'pattern "{pattern}" can only select named axes, but got "{item}"'
                    factors.append(('axis', item, True))

            i = j + 1
            continue

        if ch in ')]':
            closing = 'bracket' if ch == ']' else 'parenthesis'
            raise AssertionError(f'pattern "{pattern}" has an unmatched closing {closing}')

        j = i
        while j < n and not src[j].isspace() and src[j] not in DELIMITERS:
            j += 1

        tok = src[i:j]
        i = j

        if '...' in tok:
            factors.append(('ellipsis', *_parse_ellipsis(tok, pattern), False))
        else:
            _validate_name(tok, pattern)
            factors.append(('axis', tok, False))

    assert factors, f'pattern "{pattern}" is empty'
    return factors

def _compile_arrow(right, pattern, axes, has_ellipsis, fallback):
    assert right.strip(), f'pattern "{pattern}" has nothing after the arrow "->"'

    sel, seen = [], set()

    for fac in _tokenize(right, pattern):
        kind = fac[0]
        if kind == 'group' or fac[-1]:
            raise AssertionError(f'pattern "{pattern}" cannot use groups or brackets after the arrow "->"')

        if kind == 'ellipsis':
            assert not exists(fac[1]) and not exists(fac[2]), f'pattern "{pattern}" only supports bare "..." after the arrow "->"'
            assert has_ellipsis, f'pattern "{pattern}" uses "..." after the arrow "->" but the left side has no ellipsis'
            assert '...' not in seen, f'pattern "{pattern}" repeats axis "..." after the arrow "->"'
            seen.add('...')
            sel.append((None, fallback))
            continue

        name = fac[1]
        assert not is_anonymous_or_num(name), f'pattern "{pattern}" can only select named axes after the arrow "->", but got "{name}"'
        assert name in axes, f'pattern "{pattern}" selects axis "{name}" that is not on the left side of "->"'
        assert name not in seen, f'pattern "{pattern}" repeats axis "{name}" after the arrow "->"'
        seen.add(name)
        sel.append((name, axes[name]))

    return tuple(sel)

def _compile_pattern(pattern):
    assert isinstance(pattern, str), f'pattern must be a string, got {type(pattern).__name__}'

    left, *rest = pattern.split('->')
    assert len(rest) <= 1, f'pattern "{pattern}" has more than one arrow "->"'

    factors = _tokenize(left, pattern)

    # pass 1: locate optional variable-length ellipsis and fixed widths

    var_idx, var_left, var_right = None, 0, 0

    for idx, fac in enumerate(factors):
        if fac[0] == 'ellipsis' and not exists(fac[2]):
            assert not exists(var_idx), f'pattern "{pattern}" has more than one variable-length ellipsis'
            var_idx = idx
            continue

        width = fac[2] if fac[0] == 'ellipsis' else 1
        if not exists(var_idx):
            var_left += width
        else:
            var_right += width

    has_var = exists(var_idx)
    fixed_ndim = var_left + var_right

    # pass 2: assign static coordinates to every factor

    axes, group_pos = {}, {}
    literals, groups, bracket_sel = [], [], []
    ellipsis_slice = first_named_ellipsis = None
    has_ellipsis = False

    pos, rem = 0, var_right

    for idx, fac in enumerate(factors):
        kind = fac[0]
        before_var = not has_var or idx < var_idx

        if kind != 'ellipsis':
            if before_var:
                loc, pos = pos, pos + 1
            else:
                loc, rem = -rem, rem - 1

            if kind == 'axis':
                name, selected = fac[1], fac[2]
                if is_anonymous_or_num(name):
                    if name.isdigit():
                        literals.append((loc, int(name)))
                else:
                    assert name not in axes, f'pattern "{pattern}" repeats axis "{name}"'
                    axes[name] = loc
                    if selected:
                        bracket_sel.append((name, loc))
                continue

            items = fac[1]
            group_names, lit_prod, has_wildcard = [], 1, False

            for item in items:
                if item == '_':
                    has_wildcard = True
                elif item.isdigit():
                    lit_prod *= int(item)
                else:
                    assert item not in axes, f'pattern "{pattern}" repeats axis "{item}"'
                    axes[item] = None
                    group_pos[item] = loc
                    group_names.append(item)

            groups.append(Group(loc, tuple(group_names), lit_prod, has_wildcard, f'({" ".join(items)})'))
            continue

        name, length, selected = fac[1], fac[2], fac[3]
        has_ellipsis = True

        if not exists(length):
            loc = slice(var_left, -var_right if var_right else None)
        elif before_var:
            loc, pos = slice(pos, pos + length), pos + length
        else:
            if length == 0:
                loc = slice(-rem, -rem) if rem > 0 else _END_ZERO_SLICE
            else:
                loc = slice(-rem, -rem + length if rem > length else None)
            rem -= length

        if not exists(name):
            ellipsis_slice = loc
            if selected:
                bracket_sel.append((None, loc))
        else:
            assert name not in axes, f'pattern "{pattern}" repeats axis "{name}"'
            axes[name] = loc
            first_named_ellipsis = default(first_named_ellipsis, loc)
            if selected:
                bracket_sel.append((name, loc))

    # selection (arrow or brackets)

    has_arrow = len(rest) == 1

    if has_arrow:
        assert not bracket_sel, f'pattern "{pattern}" cannot combine brackets with "->"'
        selection = _compile_arrow(rest[0], pattern, axes, has_ellipsis, default(ellipsis_slice, first_named_ellipsis))
    else:
        selection = tuple(bracket_sel)

    out_axes = {name: loc for name, loc in selection if exists(name)} if selection else axes

    if selection:
        size_index = selection[0][1] if len(selection) == 1 and isinstance(selection[0][1], int) else None
    else:
        size_index = 0 if (not has_var and fixed_ndim == 1) else None

    return Pattern(
        pattern = pattern,
        fixed_ndim = fixed_ndim,
        has_var = has_var,
        literals = tuple(literals),
        groups = tuple(groups),
        axes = axes,
        group_pos = group_pos,
        ellipsis_slice = ellipsis_slice,
        has_arrow = has_arrow,
        selection = selection,
        out_axes = out_axes,
        size_index = size_index,
        is_simple = not literals and not groups,
    )

def parse_pattern(pattern):
    if type(pattern) is not str:
        assert isinstance(pattern, str), f'pattern must be a string, got {type(pattern).__name__}'

    if _is_compiling():
        return _compile_pattern(pattern)

    cached = _PATTERN_CACHE.get(pattern)
    if exists(cached):
        return cached

    pat = _compile_pattern(pattern)

    if len(_PATTERN_CACHE) >= _MAX_CACHE_SIZE:
        oldest = next(iter(_PATTERN_CACHE), None)
        if exists(oldest):
            _PATTERN_CACHE.pop(oldest, None)

    _PATTERN_CACHE[pattern] = pat
    return pat

parse_pattern.cache_clear = _PATTERN_CACHE.clear

# validation and extraction

def _check_assertions(pat, assertions):
    for name, value in assertions.items():
        assert isinstance(value, _ASSERT_TYPES), f'assertion for axis "{name}" must be an int, tuple, or list, got {type(value).__name__}'
        assert name in pat.axes, f'asserted axis "{name}" is not in pattern "{pat.pattern}"'

def _err(raw, pat, reason):
    return ShapeError(f'tensor of shape {tuple(raw)} does not match pattern "{pat.pattern}": {reason}')

def _rank_error(raw, pat):
    qual = 'at least ' if pat.has_var else ''
    return _err(raw, pat, f'expected {qual}{pat.fixed_ndim} dims, got {len(raw)}')

def _solve_groups(pat, raw, assertions, ndim, raise_err):
    solved = {}

    for g in pat.groups:
        dim_val = raw[g.loc]
        known_prod = g.lit_prod
        unknown, num_unknown = None, 0

        for name in g.names:
            val = assertions.get(name)
            if exists(val):
                if not isinstance(val, _INT_TYPES):
                    if not raise_err:
                        return _FAILED
                    raise _err(raw, pat, f'group "{g.repr}" at position {_pos(g.loc, ndim)} expects int for axis "{name}", got {val}')
                known_prod *= val
                solved[name] = val
            else:
                unknown = name
                num_unknown += 1

        if num_unknown == 0 and not g.has_wildcard:
            if known_prod != dim_val:
                if not raise_err:
                    return _FAILED
                raise _err(raw, pat, f'group "{g.repr}" at position {_pos(g.loc, ndim)} should have product {known_prod}, got {dim_val}')
            continue

        if not divisible_by(dim_val, known_prod):
            if not raise_err:
                return _FAILED
            raise _err(raw, pat, f'group "{g.repr}" at position {_pos(g.loc, ndim)} should have product divisible by {known_prod}, got {dim_val}')

        if num_unknown == 1 and not g.has_wildcard:
            solved[unknown] = dim_val // known_prod if known_prod != 0 else 0

    return solved

def _validate(pat, raw, assertions, raise_err, check_keys = True):
    ndim = len(raw)

    if (ndim < pat.fixed_ndim) if pat.has_var else (ndim != pat.fixed_ndim):
        if check_keys and assertions:
            _check_assertions(pat, assertions)
        if raise_err:
            raise _rank_error(raw, pat)
        return _FAILED

    if pat.literals:
        for loc, expected in pat.literals:
            if raw[loc] != expected:
                if check_keys and assertions:
                    _check_assertions(pat, assertions)
                if not raise_err:
                    return _FAILED
                raise _err(raw, pat, f'axis at position {_pos(loc, ndim)} should be of size {expected}, got {raw[loc]}')

    if assertions:
        axes = pat.axes
        for name, expected in assertions.items():
            if check_keys:
                assert isinstance(expected, _ASSERT_TYPES), f'assertion for axis "{name}" must be an int, tuple, or list, got {type(expected).__name__}'

            loc = axes.get(name, _MISSING)
            if loc is _MISSING:
                assert not check_keys, f'asserted axis "{name}" is not in pattern "{pat.pattern}"'
                continue

            if not exists(loc):
                continue

            if isinstance(loc, slice):
                actual = raw[loc]
                if actual == (tuple(expected) if isinstance(expected, list) else expected):
                    continue
                if check_keys and len(assertions) > 1:
                    _check_assertions(pat, assertions)
                if not raise_err:
                    return _FAILED
                start, stop, _ = loc.indices(ndim)
                raise _err(raw, pat, f'axis "{name}" at position {start}:{stop} should be {expected}, got {list(actual)}')

            if raw[loc] != expected:
                if check_keys and len(assertions) > 1:
                    _check_assertions(pat, assertions)
                if not raise_err:
                    return _FAILED
                raise _err(raw, pat, f'axis "{name}" at position {_pos(loc, ndim)} should be {expected}, got {raw[loc]}')

    return _solve_groups(pat, raw, assertions, ndim, raise_err) if pat.groups else None

def _select_shape(pat, raw, solved, raise_err):
    sel = pat.selection
    if not sel:
        return tuple(raw)

    out = []
    for name, loc in sel:
        if not exists(loc):
            if not exists(solved) or name not in solved:
                if not raise_err:
                    return _FAILED
                raise _err(raw, pat, f'cannot resolve axis "{name}"')
            out.append(solved[name])
        elif isinstance(loc, slice):
            out.extend(raw[loc])
        else:
            out.append(raw[loc])

    return tuple(out)

# main api

def shape(t, pattern, *, throw_error = True, **assertions):
    assert is_tensor(t), f'shape() expects a tensor, got {type(t).__name__}'

    pat = parse_pattern(pattern)
    raw = t.shape

    if not assertions and pat.is_simple:
        ndim = len(raw)
        if (ndim < pat.fixed_ndim) if pat.has_var else (ndim != pat.fixed_ndim):
            if throw_error:
                raise _rank_error(raw, pat)
            return None

        return ParsedShape(pat, raw, _select_shape(pat, raw, None, throw_error))

    solved = _validate(pat, raw, assertions, throw_error)
    if solved is _FAILED:
        return None

    out = _select_shape(pat, raw, solved, throw_error)
    if out is _FAILED:
        return None

    return ParsedShape(pat, raw, out, solved)

def is_shape(t, pattern, **assertions) -> bool:
    pat = parse_pattern(pattern)
    assert not pat.has_arrow, f'is_shape() does not support arrow patterns, given "{pattern}"'

    if not is_tensor(t):
        return False

    if not assertions and pat.is_simple:
        ndim = t.ndim
        return (ndim >= pat.fixed_ndim) if pat.has_var else (ndim == pat.fixed_ndim)

    return _validate(pat, t.shape, assertions, False) is not _FAILED

def size(t, pattern, **assertions) -> int:
    assert is_tensor(t), f'shape() expects a tensor, got {type(t).__name__}'

    pat = parse_pattern(pattern)
    raw = t.shape

    if not assertions and pat.is_simple and exists(pat.size_index):
        ndim = len(raw)
        if (ndim >= pat.fixed_ndim) if pat.has_var else (ndim == pat.fixed_ndim):
            return raw[pat.size_index]
        raise _rank_error(raw, pat)

    solved = _validate(pat, raw, assertions, True)

    if exists(pat.size_index):
        return raw[pat.size_index]

    out = _select_shape(pat, raw, solved, True)
    if len(out) != 1:
        raise TypeError(f'cannot interpret shape {out} as an int - expected exactly one dim, got {len(out)}')

    return out[0]

# parsed shape

class ParsedShape:
    _dims = None
    _indices = None
    _ellipsis = None

    def __init__(self, pat, raw, out_shape, solved = None):
        self._pat = pat
        self._raw = raw
        self._shape = out_shape
        self._solved = solved

    def _resolve(self, name):
        loc = self._pat.out_axes.get(name, _MISSING)
        if loc is _MISSING:
            return _MISSING
        if not exists(loc):
            return self._solved.get(name, _MISSING) if exists(self._solved) else _MISSING
        return list(self._raw[loc]) if isinstance(loc, slice) else self._raw[loc]

    def _get_dims(self):
        if exists(self._dims):
            return self._dims

        raw, solved = self._raw, self._solved
        dims = {}

        for name, loc in self._pat.out_axes.items():
            if not exists(loc):
                if exists(solved) and name in solved:
                    dims[name] = solved[name]
            else:
                dims[name] = list(raw[loc]) if isinstance(loc, slice) else raw[loc]

        self._dims = dims
        return dims

    def _get_indices(self):
        if exists(self._indices):
            return self._indices

        pat, ndim = self._pat, len(self._raw)
        indices = {}

        if pat.selection:
            pos = 0
            for name, loc in pat.selection:
                if isinstance(loc, slice):
                    start, stop, _ = loc.indices(ndim)
                    length = stop - start
                    indices[default(name, '...')] = slice(pos, pos + length)
                    pos += length
                else:
                    indices[name] = pos
                    pos += 1
        else:
            solved = self._solved
            for name, loc in pat.axes.items():
                if not exists(loc):
                    if exists(solved) and name in solved:
                        indices[name] = _pos(pat.group_pos[name], ndim)
                elif isinstance(loc, slice):
                    start, stop, _ = loc.indices(ndim)
                    indices[name] = slice(start, stop)
                else:
                    indices[name] = _pos(loc, ndim)

            if exists(pat.ellipsis_slice):
                start, stop, _ = pat.ellipsis_slice.indices(ndim)
                indices['...'] = slice(start, stop)

        self._indices = indices
        return indices

    @property
    def pattern(self): return self._pat.pattern
    @property
    def shape(self): return self._shape
    @property
    def ndim(self): return len(self._shape)
    @property
    def dims(self): return dict(self._get_dims())
    @property
    def names(self): return tuple(self._get_dims()) if self._pat.groups else tuple(self._pat.out_axes)
    @property
    def total(self): return prod(self._shape)

    @property
    def ellipsis(self):
        if not exists(self._pat.ellipsis_slice):
            return None
        if not exists(self._ellipsis):
            self._ellipsis = list(self._raw[self._pat.ellipsis_slice])
        return self._ellipsis

    def axis(self, name): return self._get_indices().get(name)
    def keys(self): return self._get_dims().keys()
    def values(self): return self._get_dims().values()
    def items(self): return self._get_dims().items()

    def get(self, name, default = None):
        if name == '...':
            return self.ellipsis if exists(self.ellipsis) else default
        val = self._resolve(name)
        return default if val is _MISSING else val

    def replace(self, **sizes):
        indices = self._get_indices()
        out = list(self._shape)
        resolved = []
        has_slice = False

        for name, val in sizes.items():
            idx = indices.get(name)
            if not exists(idx):
                raise KeyError(f'axis "{name}" is not in pattern "{self._pat.pattern}"')
            has_slice |= isinstance(idx, slice)
            resolved.append((idx, val))

        if has_slice and len(resolved) > 1:
            resolved.sort(key = lambda item: item[0].start if isinstance(item[0], slice) else item[0], reverse = True)

        for idx, val in resolved:
            out[idx] = list(val) if isinstance(val, (tuple, list)) else ([val] if isinstance(idx, slice) else val)

        return tuple(out)

    def matches(self, other):
        if isinstance(other, ParsedShape):
            other = other._get_dims()
        elif not isinstance(other, dict):
            raise TypeError(f'matches() expects a ParsedShape or dict, got {type(other).__name__}')

        dims = self._get_dims()
        return all(dims[name] == val for name, val in other.items() if name in dims)

    def __getattr__(self, name):
        if '_pat' in self.__dict__:
            val = self._resolve(name)
            if val is not _MISSING:
                return val
        raise AttributeError(f'ParsedShape has no axis named "{name}"')

    def __getitem__(self, name):
        if name == '...':
            if not exists(self.ellipsis):
                raise KeyError(f'pattern "{self._pat.pattern}" has no ellipsis')
            return self.ellipsis
        val = self._resolve(name)
        if val is not _MISSING:
            return val
        raise KeyError(f'axis "{name}" is not in pattern "{self._pat.pattern}"')

    def __contains__(self, name):
        if name == '...':
            return exists(self._pat.ellipsis_slice)
        loc = self._pat.out_axes.get(name, _MISSING)
        if loc is _MISSING:
            return False
        return True if exists(loc) else (exists(self._solved) and name in self._solved)

    # unpacking - iteration yields the flat parsed shape by default
    # `unpack` is the single override point, backing both `iter` and `len`

    def unpack(self):
        return iter(self._shape)

    def __iter__(self):
        if 'unpack' not in self.__dict__ and type(self).unpack is ParsedShape.unpack:
            return iter(self._shape)
        return iter(self.unpack())

    def __len__(self):
        if 'unpack' not in self.__dict__ and type(self).unpack is ParsedShape.unpack:
            return len(self._shape)
        return sum(1 for _ in self)

    # int protocol - a parsed shape unpacking to a single dim can be used directly

    def __index__(self):
        if len(self._shape) != 1:
            raise TypeError(f'cannot interpret shape {self._shape} as an int - expected exactly one dim, got {len(self._shape)}')
        return self._shape[0]

    __int__ = __index__

    def __eq__(self, other):
        if isinstance(other, ParsedShape):
            return self._shape == other._shape and self.names == other.names
        if is_tensor(other):
            return self._shape == other.shape
        if isinstance(other, tuple):
            return self._shape == other
        if isinstance(other, list):
            return self._shape == tuple(other)
        return NotImplemented

    def __repr__(self):
        return f'ParsedShape(pattern = {self._pat.pattern!r}, shape = {self._shape!r}, dims = {self._get_dims()!r})'

# assert_shape

def _is_pair(spec):
    return (
        isinstance(spec, (tuple, list))
        and len(spec) == 2
        and is_tensor(spec[0])
        and isinstance(spec[1], str)
    )

def _assert_one(t, pat, assertions, label = None, check_keys = True):
    if not assertions and pat.is_simple:
        ndim = t.ndim
        if (ndim >= pat.fixed_ndim) if pat.has_var else (ndim == pat.fixed_ndim):
            return
        err = _rank_error(t.shape, pat)
        raise ShapeError(f'argument "{label}": {err}') if exists(label) else err

    try:
        _validate(pat, t.shape, assertions, True, check_keys = check_keys)
    except ShapeError as err:
        if exists(label):
            raise ShapeError(f'argument "{label}": {err}') from None
        raise

def _validate_multi(pairs, assertions, shared_axes = None):
    known = dict(assertions) if assertions else {}
    last = len(pairs) - 1

    for i, (label, t, pat) in enumerate(pairs):
        raw = t.shape

        try:
            solved = _validate(pat, raw, known, True, check_keys = False)
        except ShapeError as err:
            if exists(label):
                raise ShapeError(f'argument "{label}": {err}') from None
            raise

        if i == last:
            continue

        for axis, loc in pat.axes.items():
            if axis in known or (exists(shared_axes) and axis not in shared_axes):
                continue
            if not exists(loc):
                if exists(solved) and axis in solved:
                    known[axis] = solved[axis]
            elif isinstance(loc, slice):
                known[axis] = tuple(raw[loc])
            else:
                known[axis] = raw[loc]

def _check_multi_assertions(pats, assertions, context):
    for axis, value in assertions.items():
        assert isinstance(value, _ASSERT_TYPES), f'assertion for axis "{axis}" must be an int, tuple, or list, got {type(value).__name__}'
        assert any(axis in pat.axes for pat in pats), f'asserted axis "{axis}" is not in any pattern{context}'

def _signature_slots(fn):
    params = inspect.signature(fn).parameters
    slots, has_kwargs = {}, False
    pos_cursor, first_arg, vararg_pos = 0, None, 0

    for p in params.values():
        kind = p.kind
        if kind == inspect.Parameter.VAR_KEYWORD:
            has_kwargs = True
            continue
        if kind == inspect.Parameter.VAR_POSITIONAL:
            vararg_pos, pos_cursor = pos_cursor, None
            continue

        default_val = _MISSING if p.default is inspect.Parameter.empty else p.default
        is_pos = kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        slot = (pos_cursor if is_pos else None, kind != inspect.Parameter.POSITIONAL_ONLY, default_val)
        if is_pos:
            pos_cursor += 1

        slots[p.name] = slot
        if not exists(first_arg) and p.name not in ('self', 'cls'):
            first_arg = (p.name, slot)

    return params, slots, has_kwargs, first_arg, vararg_pos

def _extract_arg(args, kwargs, name, pos_idx, allow_kw, default_val):
    if exists(pos_idx) and pos_idx < len(args):
        return args[pos_idx]
    return kwargs.get(name, default_val) if allow_kw else default_val

def assert_shape(spec, *patterns, **assertions):
    # direct: assert_shape(t, 'b s d')

    if is_tensor(spec):
        assert len(patterns) == 1 and isinstance(patterns[0], str), 'assert_shape(tensor, pattern) expects a single pattern string'
        _assert_one(spec, parse_pattern(patterns[0]), assertions)
        return

    # direct: assert_shape((t, 'b s d')) or assert_shape([(t1, 'b s d'), (t2, 'b s')])

    if isinstance(spec, (tuple, list)):
        assert len(patterns) == 0, 'assert_shape() called directly expects a single (tensor, pattern) or list of pairs, got extra positional arguments'

        raw_pairs = (spec,) if _is_pair(spec) else spec
        assert len(raw_pairs) > 0, f'assert_shape() called directly expects a (tensor, pattern) pair or list of pairs, got {type(spec).__name__}'

        if len(raw_pairs) == 1:
            p = raw_pairs[0]
            assert _is_pair(p), f'assert_shape() called directly expects a (tensor, pattern) pair or list of pairs, got {type(spec).__name__}'
            _assert_one(p[0], parse_pattern(p[1]), assertions)
            return

        pairs = []
        for p in raw_pairs:
            assert _is_pair(p), f'assert_shape() called directly expects a (tensor, pattern) pair or list of pairs, got {type(spec).__name__}'
            pairs.append((None, p[0], parse_pattern(p[1])))

        if assertions:
            _check_multi_assertions([p[2] for p in pairs], assertions, '')

        _validate_multi(pairs, assertions)
        return

    # decorator: @assert_shape('b s d') or @assert_shape({'x': 'b s d'})

    is_dict = isinstance(spec, dict)
    assert is_dict or isinstance(spec, str), f'assert_shape() expects a tensor, (tensor, pattern) pair, list of pairs, pattern string, or dict, got {type(spec).__name__}'
    assert len(patterns) == 0, 'assert_shape() decorator does not accept extra positional arguments'

    def decorator(fn):
        params, slots, has_kwargs, first_arg, vararg_pos = _signature_slots(fn)

        if is_dict:
            if not has_kwargs:
                for arg_name in spec:
                    assert arg_name in params, f'argument "{arg_name}" not found in function signature'

            entries = tuple(
                (arg_name, arg_name, *slots.get(arg_name, (None, True, _MISSING)), parse_pattern(pattern))
                for arg_name, pattern in spec.items()
            )
            pats = tuple(e[5] for e in entries)
        else:
            pat = parse_pattern(spec)
            pats = (pat,)
            arg_name, slot = first_arg if exists(first_arg) else (None, (vararg_pos, False, _MISSING))
            entries = ((None, arg_name, *slot, pat),)

        if assertions:
            _check_multi_assertions(pats, assertions, f' of {spec}')

        # precomputed slot extraction avoids inspect.Signature.bind on every call

        if len(entries) == 1:
            label, name, pos_idx, allow_kw, default_val, pat = entries[0]

            @wraps(fn)
            def inner(*args, **kwargs):
                val = _extract_arg(args, kwargs, name, pos_idx, allow_kw, default_val)
                if is_tensor(val):
                    _assert_one(val, pat, assertions, label, check_keys = False)
                return fn(*args, **kwargs)

            return inner

        seen, shared = set(), set()
        for pat in pats:
            for axis in pat.axes:
                (shared if axis in seen else seen).add(axis)
        shared_axes = frozenset(shared)

        @wraps(fn)
        def inner(*args, **kwargs):
            active = []
            for label, name, pos_idx, allow_kw, default_val, pat in entries:
                val = _extract_arg(args, kwargs, name, pos_idx, allow_kw, default_val)
                if is_tensor(val):
                    active.append((label, val, pat))

            if len(active) == 1:
                label, val, pat = active[0]
                _assert_one(val, pat, assertions, label, check_keys = False)
            elif active:
                _validate_multi(active, assertions, shared_axes)

            return fn(*args, **kwargs)

        return inner

    return decorator
