from typing import Any, Callable
from dataclasses import dataclass
import itertools, inspect, functools, types
from tinygrad.helpers import dedup
from tinygrad.uop.ops import UPat, deconstruct_function

class UPatCompileError(Exception): pass

# **** UPat compiled ****
# A rule compiles to a Python function. (UPat(Ops.ADD, src=[UPat.var("x"), UPat.const(0)]), lambda x: x) becomes
#   def compiled_match(uop, ctx):
#     if uop.op is a0 and len(uop.src) == 2 and (
#       uop.src[1].op is a1 and uop.src[1].arg == 0 and (_ret:=_fxn(x=uop.src[0])) is not None or
#       uop.src[0].op is a1 and uop.src[0].arg == 0 and (_ret:=_fxn(x=uop.src[1])) is not None): return _ret
#     return None
# a0, a1 are the literals Ops.ADD, Ops.CONST and _fxn is the callback: both are globals of the function.

@dataclass(frozen=True)
class Clause:
  predicates: list[str]          # all of these hold
  binds: dict[str, str]          # name -> path: the callback gets the UOp at this path under this name
  alternatives: list["Clause"]   # if any, one of these holds too, tried in order. a clause with alternatives binds only in them

def all_of(predicates:list[str]) -> str: return " and ".join(predicates) or "True"

def conjunction(clauses:list[Clause]) -> Clause:
  # every clause holds
  predicates = dedup([p for c in clauses for p in c.predicates])
  # the first occurrence of a name binds, every later one must be the identical UOp
  binds:dict[str, str] = {}
  for name,path in [b for c in clauses for b in c.binds.items()]:
    if binds.setdefault(name, path) != path: predicates.append(f"{binds[name]} is {path}")
  if not (alternatives:=[c.alternatives for c in clauses if c.alternatives]): return Clause(predicates, binds, [])
  # alternatives multiply: choosing one from each clause is one alternative of the result, and it takes the binds made here
  # the product grows fast: 4 or more clauses with alternatives is too big to compile
  if len(alternatives) >= 4: raise UPatCompileError("too big to compile")
  return Clause(predicates, {}, [conjunction([*choice, Clause([], binds, [])]) for choice in itertools.product(*alternatives)])

def one_of(clauses:list[Clause]) -> Clause:
  # one of the clauses holds. if none binds a name they are one predicate, tested in place: the callback cannot tell them apart
  if any(c.binds or c.alternatives for c in clauses): return Clause([], {}, clauses)
  return Clause(["("+" or ".join(all_of(c.predicates) for c in clauses)+")"], {}, [])

def _get_clause(self:UPat, base:str, literals:dict[tuple[type, Any], str], depth=0) -> Clause:
  # the clause for this UPat matching the UOp at path `base`
  # an any with no alternatives never matches, and binds nothing
  if self.is_any and not self.src[0]: return Clause(["False"], {}, [])
  # a predicate refers to a Python object through a global name, equal objects share one
  def literal(x) -> str: return literals.setdefault((type(x), x), f"a{len(literals)}")
  # `is` for one value, `in` for several
  def among(attr:str, values:tuple) -> str:
    return f"{base}.{attr} is {literal(values[0])}" if len(values) == 1 else f"{base}.{attr} in {literal(frozenset(values))}"
  predicates:list[str] = []
  if self.op is not None: predicates.append(among("op", self.op))
  if self.arg is not None: predicates.append(f"{base}.arg == {int(self.arg) if isinstance(self.arg, int) else literal(self.arg)}")
  if self.strict_length or self.required_len > 0: predicates.append(f"len({base}.src) {'==' if self.strict_length else '>='} {self.required_len}")
  if self.match_dtype is not None: predicates.append(among("dtype", self.match_dtype))
  own = Clause(predicates, {self.name: base} if self.name is not None else {}, [])
  # one of the patterns matches this UOp
  if self.is_any: return conjunction([own, one_of([_get_clause(s, base, literals, depth) for s in self.src[0]])])
  if self.src is None: return own
  # a tuple: the srcs match in order
  if len(self.src) == 1 and isinstance(self.src[0], tuple):
    return conjunction([own] + [_get_clause(s, f"{base}.src[{i}]", literals, depth) for i,s in enumerate(self.src[0])])
  # one repeated pattern: every src matches it
  if len(self.src) == 1 and isinstance(self.src[0], itertools.repeat):
    each = _get_clause(next(self.src[0]), it:=f"ituop{depth}", literals, depth+1)
    if each.alternatives: raise UPatCompileError("alternative bindings in repeat")
    # a name in the repeated pattern binds in the first src, and every src must hold the identical UOp there
    binds = {name: f"{base}.src[0]"+path.removeprefix(it) for name,path in each.binds.items()}
    identical = [f"{each.binds[name]} is {first}" for name,first in binds.items()]
    # all() stops at the first src that fails, before a later src can be compared against a bind from a mismatched first src
    every = f"all({all_of(each.predicates + identical)} for {it} in {base}.src)"
    return conjunction([own, Clause(([f"len({base}.src) != 0"] if binds else []) + [every], binds, [])])
  # a list: the srcs match in some order
  assert len(self.src) > 1 and all(isinstance(x, tuple) for x in self.src), "broken"
  orders = [conjunction([_get_clause(s, f"{base}.src[{i}]", literals, depth) for i,s in enumerate(order)]) for order in self.src]
  return conjunction([own, one_of(orders)])

def render(c:Clause, has_ctx:bool) -> str:
  # the clause as one boolean expression that ends in the callback
  # each alternative calls the callback with its own binds: when the callback declines (returns None), the next alternative is tried
  if c.alternatives: return " and ".join(c.predicates + ["(\n    "+" or\n    ".join(render(a, has_ctx) for a in c.alternatives)+")"])
  args = (["ctx=ctx"] if has_ctx else []) + [f"{name}={path}" for name,path in c.binds.items()]
  return " and ".join(c.predicates + [f"(_ret:=_fxn({', '.join(args)})) is not None"])

def _get_code(self:UPat, has_ctx:bool) -> tuple[str, dict[str, Any]]:
  literals:dict[tuple[type, Any], str] = {}
  expr = render(_get_clause(self, "uop", literals), has_ctx)
  code = f"# match for {self.location}\ndef compiled_match(uop, ctx):\n  if {expr}: return _ret\n  return None"
  return code, {name:value for (_,value),name in literals.items()}

@functools.cache
def upat_compile(self:UPat, fxn) -> Callable:
  real_fxn = types.FunctionType(*deconstruct_function(fxn))
  try: code, globs = _get_code(self, 'ctx' in inspect.signature(real_fxn).parameters)
  except UPatCompileError as e: raise UPatCompileError(f"can't compile pattern defined at {self.location[0]}:{self.location[1]}: {e}") from e
  globs["_fxn"] = real_fxn
  exec(code, globs)  # pylint: disable=W0122
  return globs["compiled_match"]
