"""Generate the glibc-2.42 binary64 slice: sin, cos (branred reduction) and
atan2 (IBM Accurate Mathematical Library; LGPL text stays in the build output).

The vendor files, including their copyright notices, are the source of truth.
Clang's typed C AST identifies floating point contractions; no decimal constants
are parsed or reprinted by Python.  Generation needs clang and a C preprocessor.
The NaN paths that the host's compiled arithmetic fixes are pinned explicitly
(is_quiet_nan/is_nan1d in isaac_libm.h), as are the IBM tables' int bit patterns,
which C++ rejects in a braced initializer.
"""
import json
import os
import pathlib
import re
import subprocess


SOURCES = (
    ("branred", ("branred.c",), False),
    ("sin", ("sincostab.c", "s_sin.c"), True),
    ("atan2", ("e_atan2.c",), True),
)
PUBLIC = {
    "__sin": "is_ff_sin", "__cos": "is_ff_cos",
    "__ieee754_atan2": "is_ff_atan2", "__branred": "is_ff_branred",
}
HELPERS = {
    name: "is_" + name for name in (
        "fabs", "copysign", "sqrt", "floor", "ceil", "trunc", "rint",
        "scalbn", "ldexp", "frexp", "asuint64", "asdouble",
    )
}
HELPERS.update({"__builtin_fma": "is_fma", "__sqrt": "is_sqrt",
                "__ieee754_sqrt": "is_sqrt", "__floor": "is_floor",
                "__scalbn": "is_scalbn", "__copysign": "is_copysign",
                "__builtin_clzl": "is_clz64", "__builtin_clzll": "is_clz64",
                "__builtin_ctzl": "is_ctz64", "__builtin_ctzll": "is_ctz64"})

# Only used while parsing; the parent supplies these definitions to generated C.
PARSE = r"""
typedef unsigned long uint64_t;
typedef long int64_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef double double_t;
typedef _Bool bool;
double is_fma(double,double,double);
double is_fabs(double); double is_copysign(double,double);
double is_sqrt(double); double is_floor(double); double is_ceil(double);
double is_trunc(double); double is_rint(double); double is_scalbn(double,int);
double is_ldexp(double,int); double is_frexp(double,int*);
uint64_t is_asuint64(double); double is_asdouble(uint64_t);
int is_clz64(uint64_t); int is_ctz64(uint64_t);
double is_log(double);
double is_math_oflow(uint32_t); double is_math_uflow(uint32_t);
double is_math_may_uflow(uint32_t); double is_math_divzero(uint32_t);
double is_math_invalid(double); double is_math_edom(double);
double is_math_check_oflow(double); double is_math_check_uflow(double);
"""
CPP = r"""
#define LITTLE_ENDI 1
#define LOW_HALF 0
#define HIGH_HALF 1
#define __FP_FAST_FMA 1
#define SECTION
#define attribute_hidden
#define __always_inline inline
#define UINT64_C(x) x##ULL
#define INT64_C(x) x##LL
#define UINT32_C(x) x##U
#define DBL_MIN 0x1p-1022
#define DBL_MAX 0x1.fffffffffffffp1023
#define DBL_EPSILON 0x1p-52
#define INFINITY (__builtin_inf())
#define NAN (__builtin_nan(""))
#define HIGH_ORDER_BIT_IS_SET_FOR_SNAN 0
#define WANT_ERRNO 0
#define WANT_ERRNO_UFLOW 0
#define WANT_ROUNDING 1
#define TOINT_INTRINSICS 0
#define LIBM_SVID_COMPAT 0
#define FIX_INT_FP_CONVERT_ZERO 0
#define __glibc_likely(x) (x)
#define __glibc_unlikely(x) (x)
#define isinf(x) ((is_asuint64(x) & 0x7fffffffffffffffULL) == 0x7ff0000000000000ULL)
#define SET_RESTORE_ROUND(x)
#define SET_RESTORE_ROUND_53BIT(x)
#define math_force_eval(x) ((void)0)
#define math_check_force_underflow(x) ((void)0)
#define math_check_force_underflow_nonneg(x) ((void)0)
#define math_opt_barrier(x) (x)
#define math_narrow_eval(x) (x)
#define math_narrow_eval_unsafe(x) (x)
#define __set_errno(x) ((void)0)
#define EXTRACT_WORDS(hi,lo,x) do { uint64_t is_bits=is_asuint64(x); hi=(int32_t)(is_bits>>32); lo=(uint32_t)is_bits; } while(0)
#define GET_HIGH_WORD(hi,x) do { hi=(int32_t)(is_asuint64(x)>>32); } while(0)
#define GET_LOW_WORD(lo,x) do { lo=(uint32_t)is_asuint64(x); } while(0)
#define INSERT_WORDS(x,hi,lo) do { x=is_asdouble(((uint64_t)(uint32_t)(hi)<<32)|(uint32_t)(lo)); } while(0)
#define SET_HIGH_WORD(x,hi) do { x=is_asdouble(((uint64_t)(uint32_t)(hi)<<32)|(uint32_t)is_asuint64(x)); } while(0)
#define SET_LOW_WORD(x,lo) do { x=is_asdouble((is_asuint64(x)&0xffffffff00000000ULL)|(uint32_t)(lo)); } while(0)
#define EXTRACT_WORDS64(hi,x) do { hi=is_asuint64(x); } while(0)
#define INSERT_WORDS64(x,hi) do { x=is_asdouble(hi); } while(0)
#define libm_alias_double(...)
#define libm_alias_double_other(...)
#define libm_alias_finite(...)
#define hidden_def(...)
#define strong_alias(...)
#define weak_alias(...)
#define versioned_symbol(...)
#define libc_hidden_def(...)
#define libm_hidden_def(...)
"""


def _inline(directory, filename, seen):
    if filename in seen:
        return ""
    seen.add(filename)
    text = (directory / filename).read_text()
    # Local numerical headers are inlined. Platform, ABI and errno headers are
    # replaced by the small compatibility preamble, never by the build host.
    def include(match):
        name = match[1] or match[2]
        if name in {"s_sin.c", "utan.h", "utan.tbl"}:
            return ""
        if name in {"endian.h", "math_config.h"}:
            return ""
        path = directory / name
        return _inline(directory, name, seen) if path.is_file() else ""
    text = re.sub(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>).*$',
                  include, text, flags=re.M)
    if filename == "s_sincos.c":
        text = re.sub(r'^\s*#\s*define IN_SINCOS.*$', '', text, flags=re.M)
    if filename == "e_atan2.c":
        # CUDA device functions cannot hold function-local statics.
        text = text.replace("  static const int ep = 59768832,",
                            "  const int ep = 59768832,")
        # Only NaNs reach these; the host's compiled x + y keeps the first operand
        # and y + y the second (is_quiet_nan), which arithmetic does not guarantee.
        text = text.replace("return x + y;", "return is_quiet_nan (x);")
        text = text.replace("return y + y;", "return is_quiet_nan (y);")
    if filename == "s_sin.c":
        # x / x is the host's NaN for an infinity (is_nan1d) or the NaN itself.
        text = text.replace("retval = x / x;", "retval = is_nan1d (x);")
    if filename == "s_sin.c":
        text = re.sub(r'extern const union\s*\{.*?\}\s*__sincostab attribute_hidden;',
                      '', text, flags=re.S)
    if filename == "math_config.h":
        # IEEE conversions are shared with the parent's compatibility layer.
        text = re.sub(r'static inline (?:uint64_t|double)\s+'
                      r'(?:asuint64|asdouble)\s*\([^)]*\)\s*\{.*?^\}',
                      '', text, flags=re.S | re.M)
        # Data files define these objects; retain only the record types here.
        text = re.sub(r'extern const struct (\w+)\s*(\{.*?\})\s*__\w+ attribute_hidden;',
                      r'struct \1 \2;', text, flags=re.S)
        text = re.sub(r'^attribute_hidden .*?;\s*$', '', text, flags=re.M)
    return text


def _span(node):
    bounds = node.get("range", {})
    a, b = bounds.get("begin", {}), bounds.get("end", {})
    if "offset" not in a or "offset" not in b:
        return None
    return a["offset"], b["offset"] + b.get("tokLen", 1)


def _walk(node):
    yield node
    for child in node.get("inner", []):
        yield from _walk(child)


def _unit(directory, label, files, fused):
    seen = set()
    text = CPP + "\n" + "\n".join(_inline(directory, f, seen) for f in files)
    # Each unit has its own preprocessor namespace, including the short table
    # macros A/B/T/N and the IBM constant names.
    text = subprocess.run([os.environ.get("CC", "cc"), "-E", "-P", "-CC",
                           "-nostdinc", "-undef", "-x", "c", "-"],
                          input=text, text=True, capture_output=True, check=True).stdout
    names = dict(HELPERS, **PUBLIC)
    for name in re.findall(r'\b__math_\w+\b', text):
        names[name] = "is_" + name.lstrip("_")
    text = re.sub(r'\b[A-Za-z_]\w*\b', lambda m: names.get(m[0], m[0]), text)
    source = PARSE + "\n" + text
    result = subprocess.run([os.environ.get("CLANG", "clang"), "-x", "c",
                             "-std=gnu99", "-fsyntax-only", "-Wno-everything",
                             "-Xclang", "-ast-dump=json", "-"],
                            input=source, text=True, capture_output=True)
    if result.returncode:
        raise RuntimeError(f"glibc double {label}: {result.stderr}")
    tree = json.loads(result.stdout)
    start = len(PARSE) + 1
    edits = []
    rename = {}
    functions = []
    for node in tree.get("inner", []):
        span = _span(node)
        if not span or span[0] < start:
            continue
        name = node.get("name")
        kind = node.get("kind")
        if name and kind in {"FunctionDecl", "VarDecl", "TypedefDecl", "RecordDecl"}:
            if name not in names.values():
                rename[name] = "is_dd_" + label + "_" + name.lstrip("_")
        if kind == "FunctionDecl":
            if any(n.get("kind") == "CompoundStmt" for n in node.get("inner", [])):
                functions.append(node)
            # Prototypes and definitions both get internal linkage and CUDA ABI.
            edits.append((span[0], span[0], "static IS_FN "))
        elif kind == "VarDecl":
            # A declaration list can have several VarDecl nodes with one start.
            if not any(a == span[0] for a, b, s in edits):
                edits.append((span[0], span[0], "static IS_DATA "))

    def strip(node):
        while node.get("kind") in {"ParenExpr", "ImplicitCastExpr"} and node.get("inner"):
            node = node["inner"][0]
        return node

    def render(node):
        span = _span(node)
        if not span:
            return ""
        children = [c for c in node.get("inner", []) if _span(c)]
        if fused and node.get("kind") == "BinaryOperator" and node.get("opcode") in {"+", "-"} and node.get("type", {}).get("qualType") in {"double", "double_t"}:
            left, right = children
            lm, rm = strip(left), strip(right)
            op = node["opcode"]
            if lm.get("kind") == "BinaryOperator" and lm.get("opcode") == "*":
                a, b = lm["inner"]
                c = render(right)
                return f"is_fma({render(a)}, {render(b)}, {'-' if op == '-' else ''}({c}))"
            if rm.get("kind") == "BinaryOperator" and rm.get("opcode") == "*":
                a, b = rm["inner"]
                return f"is_fma({'-' if op == '-' else ''}({render(a)}), {render(b)}, {render(left)})"
        out = source[span[0]:span[1]]
        # Several VarDecl nodes in a declaration list share a source prefix.
        # Descend into expression nodes instead of re-rendering those prefixes.
        replacements = []
        def expressions(parent):
            for child in parent.get("inner", []):
                bounds = _span(child)
                if not bounds:
                    continue
                if child.get("kind") == "BinaryOperator":
                    replacements.append((bounds[0], bounds[1], render(child)))
                else:
                    expressions(child)
        expressions(node)
        # An initializer can also be visited via a duplicated AST declaration.
        selected = []
        for a, b, value in sorted(set(replacements), key=lambda x: (x[0], -x[1])):
            if not selected or a >= selected[-1][1]:
                selected.append((a, b, value))
        for a, b, value in reversed(selected):
            out = out[:a-span[0]] + value + out[b-span[0]:]
        return out

    for function in functions:
        body = next(n for n in function["inner"] if n.get("kind") == "CompoundStmt")
        a, b = _span(body)
        edits.append((a, b, render(body)))
    for a, b, replacement in sorted(set(edits), reverse=True):
        source = source[:a] + replacement + source[b:]
    text = source[start:]
    text = re.sub(r'\b[A-Za-z_]\w*\b', lambda m: rename.get(m[0], m[0]), text)
    # The IBM tables are int bit patterns that do not fit in int; C++ (CUDA)
    # rejects the implicit conversion in a braced initializer.
    text = re.sub(r'(?m)^.*/\*\*/.*$', lambda m: re.sub(
        r'\b(0[xX][0-9a-fA-F]{1,8})\b', r'(int)\1', m[0]), text)
    text = re.sub(r'static IS_FN\s+static\s+(?:inline\s+)?', 'static IS_FN ', text)
    text = re.sub(r'static IS_DATA\s+(?:static\s+)?const\b', 'static IS_DATA const', text)
    # CUDA disallows static device variables inside a host/device function.
    # The tan headers are already hoisted above; other upstream tables are global.
    return f"\n/* glibc dbl-64: {', '.join(files)}; {'FMA' if fused else 'uncontracted'}. */\n" + text


def generate(root: pathlib.Path) -> str:
    directory = root / "sysdeps/ieee754/dbl-64"
    text = "\n".join(_unit(directory, *unit) for unit in SOURCES)
    assert all(re.search(r'\b' + name + r'\s*\(', text) for name in PUBLIC.values())
    assert not re.search(r'^\s*#\s*(include|define)\b', text, re.M)
    return text
