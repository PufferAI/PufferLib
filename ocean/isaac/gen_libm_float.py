"""Translate glibc-2.42 scalar binary32 libm into the generated LGPL header.

The FMA multiarch wrappers select the ordinary flt-32 sources with contraction
on; those contractions are made explicit here, so the consuming CPU/CUDA
translation units must disable implicit contraction. acosf/atan2f/fmodf
(CORE-MATH) have no scalar FMA dispatch and only see the edits that pin the NaN
payload the host's compiled arithmetic produces (see is_op_nanf in isaac_libm.h).
No upstream implementation or coefficient table is stored in this module.
"""

import os
import pathlib
import re
import subprocess


_FUNCTION = re.compile(
    r"(?m)^[ \t]*(?:(?:static|inline|NOINLINE|attribute_hidden)[ \t]+)*"
    r"(float|double|double_t|uint32_t|int|void)\s+"
    r"([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{")


def _closing(text, start):
    depth = 0
    for match in re.finditer(r'/\*.*?\*/|//[^\n]*|"(?:\\.|[^"\\])*"|[{}]',
                             text[start:], re.S):
        token = match.group()
        if token == "{":
            depth += 1
        elif token == "}":
            depth -= 1
            if not depth:
                return start + match.end()
    raise ValueError("Unclosed upstream C block")


def _replace(text, substitutions):
    for old, new in substitutions.items():
        if old not in text:
            raise ValueError(f"glibc-2.42 source changed: missing {old!r}")
        text = text.replace(old, new)
    return text


def _functions(text, names):
    result = []
    for match in _FUNCTION.finditer(text):
        if match[2] in names:
            result.append(text[match.start():_closing(text, match.end() - 1)])
    if len(result) != len(names):
        raise ValueError(f"Missing upstream functions: {names}")
    return "\n\n".join(result)


def _portable(text):
    """Namespace symbols and move function-static tables to device storage."""
    tables = []
    functions = list(_FUNCTION.finditer(text))
    for match in reversed(functions):
        end = _closing(text, match.end() - 1)
        function = text[match.start():end]
        declarations = list(re.finditer(
            r"\bstatic\s+const\s+(?:double|float|uint32_t|uint64_t)\s+"
            r"([A-Za-z_]\w*)(?:\s*\[[^\]]*\])*\s*=", function))
        for decl in reversed(declarations):
            stop = function.index(";", decl.end()) + 1
            name = decl[1]
            unique = f"is_ff_{match[2]}_{name}"
            table = function[decl.start():stop]
            function = function[:decl.start()] + function[stop:]
            function = re.sub(rf"\b{re.escape(name)}\b", unique, function)
            table = re.sub(rf"\b{re.escape(name)}\b", unique, table)
            tables.append(table.replace("static const", "static IS_DATA const", 1))
        function = re.sub(r"^[ \t]*(?:static[ \t]+|inline[ \t]+)*",
                          "static IS_FN ", function)
        text = text[:match.start()] + function + text[end:]
    text = "\n".join(reversed(tables)) + "\n" + text
    names = {m[2]: "is_ff_" + m[2].lstrip("_") for m in functions}
    names.update({
        "__sinf": "is_ff_sinf", "__cosf": "is_ff_cosf",
        "__sincosf": "is_ff_sincosf", "__ieee754_atan2f": "is_ff_atan2f",
        "__fmodf": "is_ff_fmodf",
    })
    for name in ("asuint", "asfloat", "asuint64", "asdouble", "fma", "fabs",
                 "copysign", "sqrt"):
        names[name] = "is_" + name
    for name in ("__exp2f_data", "__logf_data", "__powf_log2_data",
                 "__sincosf_table", "__inv_pio4", "__asincosf_c0", "__asincosf_c1",
                 "exp2f_data", "logf_data", "powf_log2_data", "sincos_t",
                 "pi63", "pio4"):
        names[name] = "is_ff_" + name.lstrip("_")
    names.update({"double_t": "double", "float_t": "float",
                  "issignaling": "is_ff_issignaling", "isnan": "is_ff_isnan",
                  "__builtin_clz": "is_ff_clz", "__builtin_ctz": "is_ff_ctz"})
    text = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: names.get(m[0], m[0]), text)
    # File-scope definitions not already decorated (local tables were hoisted).
    text = re.sub(r"(?m)^const (struct \w+|\w+) (is_ff_\w+)",
                  r"static IS_DATA const \1 \2", text)
    text = re.sub(r"(?m)^static const (double|float) (is_ff_\w+)",
                  r"static IS_DATA const \1 \2", text)
    return text


def generate(root: pathlib.Path) -> str:
    """Return portable source; root is either the repository or glibc root."""
    root = pathlib.Path(root)
    if (root / "vendor/glibc").is_dir():
        root = root / "vendor/glibc"
    source = root / "sysdeps/ieee754/flt-32"

    def load(name):
        return (source / name).read_text()

    def preprocess(text):
        text = re.sub(r"(?m)^\s*#\s*include[^\n]*", "", text)
        # Symbol/ABI plumbing is not part of the numerical implementation.
        text = re.sub(r"(?m)^\s*(?:libm_alias_\w+|strong_alias|hidden_def|"
                      r"versioned_symbol)\s*\([^\n]*\);?", "", text)
        text = re.sub(r"\b__attribute__\s*\(\(noinline\)\)", "", text)
        text = re.sub(r"\b(?:attribute_hidden|NOINLINE)\b", "", text)
        definitions = """
#define WANT_ROUNDING 1
#define WANT_ERRNO 0
#define WANT_ERRNO_UFLOW 0
#define TOINT_INTRINSICS 0
#define EXP2F_TABLE_BITS 5
#define EXP2F_POLY_ORDER 3
#define LOGF_TABLE_BITS 4
#define LOGF_POLY_ORDER 4
#define POWF_LOG2_TABLE_BITS 4
#define POWF_LOG2_POLY_ORDER 5
#define POWF_SCALE_BITS 0
#define POWF_SCALE 1.0
#define BIT_WIDTH 32
#define MANTISSA_WIDTH 23
#define EXPONENT_WIDTH 8
#define MANTISSA_MASK 0x007fffff
#define EXPONENT_MASK 0x7f800000
#define SIGN_MASK 0x80000000
#define C0 __asincosf_c0
#define C1 __asincosf_c1
#define __glibc_likely(x) (x)
#define __glibc_unlikely(x) (x)
#define math_opt_barrier(x) (x)
#define math_narrow_eval(x) (x)
#define math_force_eval(x) ((void)(x))
#define with_errnof(x,e) (x)
#define UINT64_C(x) x##ULL
#define UINT32_MAX 0xffffffffU
#define INFINITY (is_asfloat(0x7f800000U))
#define bool int
"""
        command = [os.environ.get("CC", "cc"), "-E", "-P", "-CC", "-undef",
                   "-ffreestanding", "-nostdinc", "-x", "c", "-"]
        return subprocess.run(command, input=definitions + text, text=True,
                              capture_output=True, check=True).stdout

    config = load("math_config.h")
    declarations = []
    for name in ("exp2f_data", "logf_data", "powf_log2_data"):
        start = config.index("extern const struct " + name)
        opening = config.index("{", start)
        end = _closing(config, opening)
        declarations.append(config[start:end].replace("extern const ", "", 1) + ";")
    # Match declaration order to upstream initialization order (CUDA C++ parser).
    declarations[0] = declarations[0].replace("  double shift;\n", "")
    declarations[0] = declarations[0].replace(
        "  double invln2_scaled;", "  double shift;\n  double invln2_scaled;")

    poly = load("sincosf_poly.h")
    poly = _replace(poly, {
        "p->c3 + x2 * p->c4": "is_fma (x2, p->c4, p->c3)",
        "p->s2 + x2 * p->s3": "is_fma (x2, p->s3, p->s2)",
        "p->c0 + x2 * p->c1": "is_fma (x2, p->c1, p->c0)",
        "x + x3 * p->s1": "is_fma (x3, p->s1, x)",
        "c1 + x4 * p->c2": "is_fma (x4, p->c2, c1)",
        "s + x5 * s1": "is_fma (x5, s1, s)",
        "c + x6 * c2": "is_fma (x6, c2, c)",
        "s + x7 * s1": "is_fma (x7, s1, s)",
    })
    reduction = load("s_sincosf.h")
    reduction = re.sub(r"(?m)^extern const[^;]+;", "", reduction)
    reduction = _replace(reduction, {"x - n * p->hpi": "is_fma (-(double)n, p->hpi, x)"})
    errors = load("math_errf.c")
    error_notice = errors[:errors.index("#include")]
    errors = _functions(errors, {"__math_edomf", "xflowf", "__math_uflowf",
                                  "__math_oflowf", "__math_divzerof", "__math_invalidf"})
    helpers = _functions(config, {"get_mantissa", "make_float"})
    blocks = [preprocess("\n".join(declarations)), preprocess(poly)]
    # Tables precede reduction helpers, so no CUDA extern declarations are needed.
    for name in ("s_sincosf_data.c", "s_asincosf_data.c"):
        blocks.append(preprocess(load(name)))
    errors = _replace(errors, {
        "  float y = (x - x) / (x - x);\n"
        "  return isnan (x) ? y : with_errnof (y, EDOM);": "  return is_nan1f (x);"})
    blocks += [preprocess(reduction), preprocess(helpers), preprocess(error_notice + errors)]
    for name in ("s_sinf.c", "s_cosf.c", "s_sincosf.c", "e_atan2f.c",
                 "e_fmodf.c", "e_acosf.c"):
        text = load(name)
        # x + y / x * y only produce NaNs here; the host's compiled libm keeps
        # the first parameter, so write that out (see is_op_nanf).
        if name == "e_atan2f.c":
            text = _replace(text, {"return x + y;": "return is_op_nanf (y, x);"})
        if name == "e_acosf.c":
            text = _replace(text, {"return x + x; /* nan */": "return is_op_nanf (x, x);"})
        if name == "e_fmodf.c":
            text = _replace(text, {"return x * y;": "return is_op_nanf (x, y);"})
        if name == "e_fmodf.c":
            text = _replace(text, {"return __math_edomf ((x * y) / (x * y));":
                                   "return __math_edomf (is_indefinitef ());"})
        if name == "s_sincosf.c":
            # y - y is the host's NaN payload for a NaN and its indefinite for an
            # infinity; the device's arithmetic returns a canonical NaN instead.
            text = _replace(text, {"*sinp = *cosp = y - y;":
                                   "*sinp = *cosp = __math_invalidf (y);"})
        if name in ("e_expf.c", "e_powf.c"):
            text = _replace(text, {
                "C[0] * r + C[1]": "is_fma (C[0], r, C[1])",
                "C[2] * r + 1": "is_fma (C[2], r, 1.0)",
                "z * r2 + y": "is_fma (z, r2, y)",
            })
        if name in ("e_logf.c", "e_powf.c"):
            text = _replace(text, {"z * invc - 1": "is_fma (z, invc, -1.0)"})
        if name == "e_logf.c":
            text = _replace(text, {
                "logc + (double_t) k * Ln2": "is_fma ((double_t)k, Ln2, logc)",
                "A[1] * r + A[2]": "is_fma (A[1], r, A[2])",
                "A[0] * r2 + y": "is_fma (A[0], r2, y)",
                "y * r2 + (y0 + r)": "is_fma (y, r2, (y0 + r))",
            })
        if name == "e_powf.c":
            text = _replace(text, {
                "A[0] * r + A[1]": "is_fma (A[0], r, A[1])",
                "A[2] * r + A[3]": "is_fma (A[2], r, A[3])",
                "A[4] * r + y0": "is_fma (A[4], r, y0)",
                "p * r2 + q": "is_fma (p, r2, q)",
                "y * r4 + q": "is_fma (y, r4, q)",
            })
        blocks.append(preprocess(text))

    support = """
static IS_FN int is_ff_clz(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __clz(x);
#else
    return __builtin_clz(x);
#endif
}
static IS_FN int is_ff_ctz(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __ffs((int)x) - 1;
#else
    return __builtin_ctz(x);
#endif
}
static IS_FN int is_ff_issignaling(float x) {
    uint32_t bits = is_asuint(x) & 0x7fffffffU;
    return bits > 0x7f800000U && bits < 0x7fc00000U;
}
static IS_FN int is_ff_isnan(float x) {
    return (is_asuint(x) & 0x7fffffffU) > 0x7f800000U;
}
"""
    # Namespace the complete symbol map, including helpers called by later blocks.
    combined = "\n".join(blocks)
    return ("/* glibc-2.42 binary32: FMA dispatch, generic acosf/atan2f/fmodf. */\n"
            + support + _portable(combined))
