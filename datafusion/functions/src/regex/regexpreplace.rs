// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Regex expressions
use memchr::{memchr, memchr2, memchr3};

use arrow::array::ArrayDataBuilder;
use arrow::array::BufferBuilder;
use arrow::array::GenericStringArray;
use arrow::array::StringViewBuilder;
use arrow::array::{Array, ArrayRef, ByteView, OffsetSizeTrait, make_view};
use arrow::array::{ArrayAccessor, StringViewArray};
use arrow::array::{ArrayIter, AsArray, new_null_array};
use arrow::buffer::ScalarBuffer;
use arrow::datatypes::DataType;
use datafusion_common::ScalarValue;
use datafusion_common::cast::{
    as_large_string_array, as_string_array, as_string_view_array,
};
use datafusion_common::exec_err;
use datafusion_common::plan_err;
use datafusion_common::{
    DataFusionError, Result, cast::as_generic_string_array, internal_err,
};
use datafusion_expr::ColumnarValue;
use datafusion_expr::TypeSignature;
use datafusion_expr::function::Hint;
use datafusion_expr::{
    Documentation, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility,
};
use datafusion_macros::user_doc;
use regex::{CaptureLocations, Regex};
use regex_syntax::hir::{Class, Hir, HirKind, Look};
use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock};

#[user_doc(
    doc_section(label = "Regular Expression Functions"),
    description = "Replaces substrings in a string that match a [regular expression](https://docs.rs/regex/latest/regex/#syntax).",
    syntax_example = "regexp_replace(str, regexp, replacement[, flags])",
    sql_example = r#"```sql
> select regexp_replace('foobarbaz', 'b(..)', 'X\\1Y', 'g');
+------------------------------------------------------------------------+
| regexp_replace(Utf8("foobarbaz"),Utf8("b(..)"),Utf8("X\1Y"),Utf8("g")) |
+------------------------------------------------------------------------+
| fooXarYXazY                                                            |
+------------------------------------------------------------------------+
SELECT regexp_replace('aBc', '(b|d)', 'Ab\\1a', 'i');
+-------------------------------------------------------------------+
| regexp_replace(Utf8("aBc"),Utf8("(b|d)"),Utf8("Ab\1a"),Utf8("i")) |
+-------------------------------------------------------------------+
| aAbBac                                                            |
+-------------------------------------------------------------------+
```
Additional examples can be found [here](https://github.com/apache/datafusion/blob/main/datafusion-examples/examples/builtin_functions/regexp.rs)
"#,
    standard_argument(name = "str", prefix = "String"),
    argument(
        name = "regexp",
        description = "Regular expression to match against.
  Can be a constant, column, or function."
    ),
    argument(
        name = "replacement",
        description = "Replacement string expression to operate on. Can be a constant, column, or function, and any combination of operators."
    ),
    argument(
        name = "flags",
        description = r#"Optional regular expression flags that control the behavior of the regular expression. Refer to the flags reference above for supported flags."#
    )
)]
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplaceFunc {
    signature: Signature,
}
impl Default for RegexpReplaceFunc {
    fn default() -> Self {
        Self::new()
    }
}

impl RegexpReplaceFunc {
    pub fn new() -> Self {
        use DataType::*;
        use TypeSignature::*;
        Self {
            signature: Signature::one_of(
                vec![
                    Uniform(3, vec![Utf8View, LargeUtf8, Utf8]),
                    Uniform(4, vec![Utf8View, LargeUtf8, Utf8]),
                ],
                Volatility::Immutable,
            ),
        }
    }
}

impl ScalarUDFImpl for RegexpReplaceFunc {
    fn name(&self) -> &str {
        "regexp_replace"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        use DataType::*;
        Ok(match &arg_types[0] {
            LargeUtf8 | LargeBinary => LargeUtf8,
            Utf8 | Binary => Utf8,
            Utf8View | BinaryView => Utf8View,
            Null => Null,
            Dictionary(_, t) => match **t {
                LargeUtf8 | LargeBinary => LargeUtf8,
                Utf8 | Binary => Utf8,
                Null => Null,
                _ => {
                    return plan_err!(
                        "the regexp_replace can only accept strings but got {:?}",
                        **t
                    );
                }
            },
            other => {
                return plan_err!(
                    "The regexp_replace function can only accept strings. Got {other}"
                );
            }
        })
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let args = &args.args;

        let len = args
            .iter()
            .fold(Option::<usize>::None, |acc, arg| match arg {
                ColumnarValue::Scalar(_) => acc,
                ColumnarValue::Array(a) => Some(a.len()),
            });

        let is_scalar = len.is_none();
        let result = regexp_replace_func(args);
        if is_scalar {
            // If all inputs are scalar, keeps output as scalar
            let result = result.and_then(|arr| ScalarValue::try_from_array(&arr, 0));
            result.map(ColumnarValue::Scalar)
        } else {
            result.map(ColumnarValue::Array)
        }
    }

    fn documentation(&self) -> Option<&Documentation> {
        self.doc()
    }
}

fn regexp_replace_func(args: &[ColumnarValue]) -> Result<ArrayRef> {
    match args[0].data_type() {
        DataType::Utf8 => specialize_regexp_replace::<i32>(args),
        DataType::LargeUtf8 => specialize_regexp_replace::<i64>(args),
        DataType::Utf8View => specialize_regexp_replace::<i32>(args),
        other => {
            internal_err!("Unsupported data type {other:?} for function regexp_replace")
        }
    }
}

/// replace POSIX capture groups (like \1 or \\1) with Rust Regex group (like ${1})
/// used by regexp_replace
/// Handles both single backslash (\1) and double backslash (\\1) which can occur
/// when SQL strings with escaped backslashes are passed through
///
/// Note: \0 is converted to ${0}, which in Rust's regex replacement syntax
/// substitutes the entire match. This is consistent with POSIX behavior where
/// \0 (or &) refers to the entire matched string.
fn regex_replace_posix_groups(replacement: &str) -> String {
    static CAPTURE_GROUPS_RE_LOCK: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r"\\{1,2}(\d+)").unwrap());
    CAPTURE_GROUPS_RE_LOCK
        .replace_all(replacement, "$${$1}")
        .into_owned()
}

/// Maximum pattern length in bytes accepted by [`DirectExtractor`].
/// Ensures every accepted pattern is well within `regex::Regex`'s NFA size limit.
const MAX_PATTERN_BYTES: usize = 4096;

/// Maximum number of prefix tokens accepted by [`DirectExtractor`].
const MAX_PREFIX_TOKENS: usize = 16;

/// Maximum number of literal branches accepted for a single prefix alternation.
const MAX_ALT_BRANCHES: usize = 8;

/// Maximum product of branch counts across all prefix tokens in [`DirectExtractor`].
/// Bounds prefix backtracking to O(1) per row.
const MAX_PREFIX_COMBINATIONS: usize = 16;

/// A single compiled prefix step in [`DirectExtractor`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum PrefixToken {
    /// Exact UTF-8 byte sequence that must match.
    Literal(Box<[u8]>),
    /// Single ASCII byte matching the bitmask (`0..=127`).
    AsciiClass(u128),
    /// Greedy optional UTF-8 byte sequence (tries matching first, then skips).
    Optional(Box<[u8]>),
    /// Greedy optional single ASCII byte matching the bitmask (`0..=127`).
    OptionalAsciiClass(u128),
    /// Ordered alternation of UTF-8 byte sequences (leftmost-first semantics).
    Alternation(Vec<Box<[u8]>>),
}

/// Set of up to 3 ASCII bytes excluded by the capture group's negated class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExcludedBytes {
    /// No bytes excluded (e.g. `(?s).`).
    None,
    One(u8),
    Two(u8, u8),
    Three(u8, u8, u8),
}

impl ExcludedBytes {
    #[inline]
    fn find(&self, haystack: &[u8]) -> Option<usize> {
        match *self {
            Self::None => None,
            Self::One(b1) => memchr(b1, haystack),
            Self::Two(b1, b2) => memchr2(b1, b2, haystack),
            Self::Three(b1, b2, b3) => memchr3(b1, b2, b3, haystack),
        }
    }

    #[inline]
    fn contains(&self, b: u8) -> bool {
        match *self {
            Self::None => false,
            Self::One(b1) => b == b1,
            Self::Two(b1, b2) => b == b1 || b == b2,
            Self::Three(b1, b2, b3) => b == b1 || b == b2 || b == b3,
        }
    }

    #[inline]
    fn to_ascii_mask(self) -> u128 {
        match self {
            Self::None => 0,
            Self::One(b1) => 1u128 << b1,
            Self::Two(b1, b2) => (1u128 << b1) | (1u128 << b2),
            Self::Three(b1, b2, b3) => (1u128 << b1) | (1u128 << b2) | (1u128 << b3),
        }
    }
}

/// Newline semantics for a trailing `.*` or `.+`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DotMode {
    /// `(?s).` — matches every character including `\n` and `\r`.
    Any,
    /// Default `.` — matches every character except `\n`.
    ExceptLF,
    /// `(?R).` — matches every character except `\r` and `\n`.
    ExceptCRLF,
}

impl DotMode {
    #[inline]
    fn matches_all(&self, bytes: &[u8]) -> bool {
        match *self {
            Self::Any => true,
            Self::ExceptLF => memchr(b'\n', bytes).is_none(),
            Self::ExceptCRLF => memchr2(b'\n', b'\r', bytes).is_none(),
        }
    }
}

/// Required delimiter immediately following the capture group.
///
/// Invariant: every possible starting byte of this delimiter belongs to the
/// capture group's [`ExcludedBytes`], ensuring the capture ends deterministically
/// at the first excluded byte with zero backtracking inside the capture span.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Delimiter {
    /// Exact UTF-8 literal whose first byte is in `capture_excluded`.
    Literal(Box<[u8]>),
    /// Single ASCII byte from a set that is a subset of `capture_excluded`.
    ByteSet(u128),
}

impl Delimiter {
    #[inline]
    fn match_len(&self, bytes: &[u8]) -> Option<usize> {
        match self {
            Self::Literal(lit) => bytes.starts_with(lit).then_some(lit.len()),
            Self::ByteSet(mask) => {
                let &b = bytes.first()?;
                (b < 128 && (mask & (1u128 << b)) != 0).then_some(1)
            }
        }
    }
}

/// Suffix following the capture group up to `Look::End` (`$`).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Suffix {
    /// Directly anchored to end of text (`$`).
    End,
    /// Required delimiter directly followed by `$`.
    DelimEnd(Delimiter),
    /// Required delimiter followed by `.*$` or `.+$`.
    DelimDotEnd {
        delim: Delimiter,
        dot_mode: DotMode,
        /// `0` for `.*`, `1` for `.+`.
        dot_min: usize,
    },
    /// No delimiter, directly followed by `.*$` (`dot_min == 0`).
    DotStarEnd(DotMode),
}

/// HIR-compiled deterministic byte-slice extractor for anchored single-capture
/// extraction patterns (e.g. `^https?://(?:www\.)?([^/]+)/.*$` -> `\1`).
///
/// Executes directly on `&[u8]` using `starts_with` and SIMD `memchr`/`memchr2`/
/// `memchr3` with zero regex engine calls and zero heap allocations per row,
/// while preserving exact leftmost-greedy regex semantics.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DirectExtractor {
    prefix: Vec<PrefixToken>,
    capture_excluded: ExcludedBytes,
    /// `0` for `*`, `1` for `+`.
    capture_min_len: usize,
    suffix: Suffix,
}

impl DirectExtractor {
    /// Returns `(cap_start, cap_end)` byte offsets in `val` if the pattern matches.
    /// Both offsets are guaranteed to lie on valid UTF-8 char boundaries in `val`.
    #[inline]
    fn extract_range(&self, val: &str) -> Option<(usize, usize)> {
        self.match_prefix_from(val.as_bytes(), 0, 0)
    }

    /// Extracts capture group 1 as a zero-copy slice of `val` if the pattern matches.
    #[inline]
    fn extract<'a>(&self, val: &'a str) -> Option<&'a str> {
        let (start, end) = self.extract_range(val)?;
        Some(&val[start..end])
    }

    #[inline]
    fn match_prefix_from(
        &self,
        bytes: &[u8],
        tok_idx: usize,
        pos: usize,
    ) -> Option<(usize, usize)> {
        let mut idx = tok_idx;
        let mut p = pos;
        while idx < self.prefix.len() {
            match &self.prefix[idx] {
                PrefixToken::Literal(lit) => {
                    if !bytes[p..].starts_with(lit) {
                        return None;
                    }
                    p += lit.len();
                    idx += 1;
                }
                PrefixToken::AsciiClass(mask) => {
                    let &b = bytes.get(p)?;
                    if b >= 128 || (mask & (1u128 << b)) == 0 {
                        return None;
                    }
                    p += 1;
                    idx += 1;
                }
                PrefixToken::Optional(lit) => {
                    if bytes[p..].starts_with(lit)
                        && let Some(res) =
                            self.match_prefix_from(bytes, idx + 1, p + lit.len())
                    {
                        return Some(res);
                    }
                    // Backtrack / skip optional literal.
                    idx += 1;
                }
                PrefixToken::OptionalAsciiClass(mask) => {
                    if let Some(&b) = bytes.get(p)
                        && b < 128
                        && (mask & (1u128 << b)) != 0
                        && let Some(res) = self.match_prefix_from(bytes, idx + 1, p + 1)
                    {
                        return Some(res);
                    }
                    // Backtrack / skip optional byte.
                    idx += 1;
                }
                PrefixToken::Alternation(branches) => {
                    for branch in branches {
                        if bytes[p..].starts_with(branch)
                            && let Some(res) =
                                self.match_prefix_from(bytes, idx + 1, p + branch.len())
                        {
                            return Some(res);
                        }
                    }
                    return None;
                }
            }
        }
        self.match_capture_and_suffix(bytes, p)
    }

    #[inline]
    fn match_capture_and_suffix(
        &self,
        bytes: &[u8],
        cap_start: usize,
    ) -> Option<(usize, usize)> {
        let rem = &bytes[cap_start..];
        match &self.suffix {
            Suffix::End => {
                if self.capture_excluded.find(rem).is_some()
                    || rem.len() < self.capture_min_len
                {
                    return None;
                }
                Some((cap_start, bytes.len()))
            }
            Suffix::DelimEnd(delim) => {
                let rel_end = self.capture_excluded.find(rem)?;
                if rel_end < self.capture_min_len {
                    return None;
                }
                let cap_end = cap_start + rel_end;
                let delim_len = delim.match_len(&bytes[cap_end..])?;
                if cap_end + delim_len != bytes.len() {
                    return None;
                }
                Some((cap_start, cap_end))
            }
            Suffix::DelimDotEnd {
                delim,
                dot_mode,
                dot_min,
            } => {
                let rel_end = self.capture_excluded.find(rem)?;
                if rel_end < self.capture_min_len {
                    return None;
                }
                let cap_end = cap_start + rel_end;
                let delim_len = delim.match_len(&bytes[cap_end..])?;
                let tail = &bytes[cap_end + delim_len..];
                if tail.len() < *dot_min || !dot_mode.matches_all(tail) {
                    return None;
                }
                Some((cap_start, cap_end))
            }
            Suffix::DotStarEnd(dot_mode) => {
                let rel_end = self.capture_excluded.find(rem).unwrap_or(rem.len());
                if rel_end < self.capture_min_len {
                    return None;
                }
                let cap_end = cap_start + rel_end;
                if !dot_mode.matches_all(&bytes[cap_end..]) {
                    return None;
                }
                Some((cap_start, cap_end))
            }
        }
    }
}

fn flatten_concat<'a>(hir: &'a Hir, out: &mut Vec<&'a Hir>) {
    match hir.kind() {
        HirKind::Empty => {}
        HirKind::Concat(items) => {
            for item in items {
                flatten_concat(item, out);
            }
        }
        _ => out.push(hir),
    }
}

fn class_to_ascii_mask(class: &Class) -> Option<u128> {
    let mut mask = 0u128;
    match class {
        Class::Unicode(u) => {
            for range in u.ranges() {
                if range.end() > '\x7F' {
                    return None;
                }
                for b in (range.start() as u8)..=(range.end() as u8) {
                    mask |= 1u128 << b;
                }
            }
        }
        Class::Bytes(b) => {
            for range in b.ranges() {
                if range.end() > 0x7F {
                    return None;
                }
                for byte in range.start()..=range.end() {
                    mask |= 1u128 << byte;
                }
            }
        }
    }
    (mask != 0).then_some(mask)
}

fn class_to_excluded_bytes(class: &Class) -> Option<ExcludedBytes> {
    let mut excluded = [0u8; 3];
    let mut count = 0usize;
    match class {
        Class::Unicode(u) => {
            let mut neg = u.clone();
            neg.negate();
            for range in neg.ranges() {
                if range.end() > '\x7F' {
                    return None;
                }
                for b in (range.start() as u8)..=(range.end() as u8) {
                    if count >= 3 {
                        return None;
                    }
                    excluded[count] = b;
                    count += 1;
                }
            }
        }
        Class::Bytes(b) => {
            let mut neg = b.clone();
            neg.negate();
            for range in neg.ranges() {
                if range.end() > 0x7F {
                    return None;
                }
                for byte in range.start()..=range.end() {
                    if count >= 3 {
                        return None;
                    }
                    excluded[count] = byte;
                    count += 1;
                }
            }
        }
    }
    Some(match count {
        0 => ExcludedBytes::None,
        1 => ExcludedBytes::One(excluded[0]),
        2 => ExcludedBytes::Two(excluded[0], excluded[1]),
        3 => ExcludedBytes::Three(excluded[0], excluded[1], excluded[2]),
        _ => unreachable!(),
    })
}

fn dedup_preserving_order(items: Vec<Box<[u8]>>) -> Vec<Box<[u8]>> {
    let mut out: Vec<Box<[u8]>> = Vec::with_capacity(items.len());
    for item in items {
        if !out.contains(&item) {
            out.push(item);
        }
    }
    out
}

/// Expands a small prefix sub-HIR composed of literals, empty nodes, greedy
/// optionals, small ASCII classes, concats, and alternations into an ordered
/// list of UTF-8 literal byte slices preserving leftmost-greedy regex order.
fn expand_to_literals(hir: &Hir, max_variants: usize) -> Option<Vec<Box<[u8]>>> {
    match hir.kind() {
        HirKind::Empty => (max_variants >= 1).then(|| vec![Box::from(&b""[..])]),
        HirKind::Literal(lit) => {
            if max_variants < 1 || std::str::from_utf8(&lit.0).is_err() {
                return None;
            }
            Some(vec![lit.0.clone()])
        }
        HirKind::Class(class) => {
            let mask = class_to_ascii_mask(class)?;
            if mask.count_ones() as usize > max_variants {
                return None;
            }
            let mut out = Vec::with_capacity(mask.count_ones() as usize);
            let mut remaining = mask;
            while remaining != 0 {
                let b = remaining.trailing_zeros() as u8;
                out.push(Box::from([b]));
                remaining &= remaining - 1;
            }
            Some(out)
        }
        HirKind::Repetition(rep) => {
            if rep.min != 0 || rep.max != Some(1) || !rep.greedy || max_variants < 2 {
                return None;
            }
            let mut variants = expand_to_literals(&rep.sub, max_variants - 1)?;
            variants.push(Box::from(&b""[..]));
            Some(dedup_preserving_order(variants))
        }
        HirKind::Alternation(alts) => {
            let mut out = Vec::new();
            for alt in alts {
                let remaining = max_variants.checked_sub(out.len())?;
                if remaining == 0 {
                    return None;
                }
                let sub = expand_to_literals(alt, remaining)?;
                out.extend(sub);
                if out.len() > max_variants {
                    return None;
                }
            }
            Some(dedup_preserving_order(out))
        }
        HirKind::Concat(items) => {
            let mut acc: Vec<Vec<u8>> = vec![Vec::new()];
            for item in items {
                let sub = expand_to_literals(item, max_variants)?;
                if acc.len().checked_mul(sub.len())? > max_variants {
                    return None;
                }
                let mut next = Vec::with_capacity(acc.len() * sub.len());
                for prefix in &acc {
                    for suffix in &sub {
                        let mut combined =
                            Vec::with_capacity(prefix.len() + suffix.len());
                        combined.extend_from_slice(prefix);
                        combined.extend_from_slice(suffix);
                        next.push(combined);
                    }
                }
                acc = next;
            }
            Some(dedup_preserving_order(
                acc.into_iter().map(Vec::into_boxed_slice).collect(),
            ))
        }
        _ => None,
    }
}

fn push_prefix_literal(prefix: &mut Vec<PrefixToken>, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Some(PrefixToken::Literal(prev)) = prefix.last_mut() {
        let mut merged = Vec::with_capacity(prev.len() + bytes.len());
        merged.extend_from_slice(prev);
        merged.extend_from_slice(bytes);
        *prev = merged.into_boxed_slice();
    } else {
        prefix.push(PrefixToken::Literal(bytes.into()));
    }
}

fn parse_prefix(hirs: &[&Hir]) -> Option<Vec<PrefixToken>> {
    let mut prefix: Vec<PrefixToken> = Vec::new();
    let mut combinations: usize = 1;

    for &hir in hirs {
        match hir.kind() {
            HirKind::Empty => {}
            HirKind::Literal(lit) => {
                if std::str::from_utf8(&lit.0).is_err() {
                    return None;
                }
                push_prefix_literal(&mut prefix, &lit.0);
            }
            HirKind::Class(class) => {
                let mask = class_to_ascii_mask(class)?;
                prefix.push(PrefixToken::AsciiClass(mask));
            }
            HirKind::Repetition(rep) => {
                if rep.min != 0 || rep.max != Some(1) || !rep.greedy {
                    return None;
                }
                match rep.sub.kind() {
                    HirKind::Literal(lit) => {
                        if std::str::from_utf8(&lit.0).is_err() {
                            return None;
                        }
                        if !lit.0.is_empty() {
                            combinations = combinations.checked_mul(2)?;
                            prefix.push(PrefixToken::Optional(lit.0.clone()));
                        }
                    }
                    HirKind::Class(class) => {
                        let mask = class_to_ascii_mask(class)?;
                        combinations = combinations.checked_mul(2)?;
                        prefix.push(PrefixToken::OptionalAsciiClass(mask));
                    }
                    _ => {
                        let mut variants =
                            expand_to_literals(&rep.sub, MAX_ALT_BRANCHES - 1)?;
                        variants.push(Box::from(&b""[..]));
                        let mut variants = dedup_preserving_order(variants);
                        if variants.len() == 1 {
                            // Only empty branch.
                        } else if variants.len() == 2 && variants[1].is_empty() {
                            combinations = combinations.checked_mul(2)?;
                            prefix.push(PrefixToken::Optional(variants.swap_remove(0)));
                        } else {
                            combinations = combinations.checked_mul(variants.len())?;
                            prefix.push(PrefixToken::Alternation(variants));
                        }
                    }
                }
            }
            HirKind::Alternation(_) => {
                let mut variants = expand_to_literals(hir, MAX_ALT_BRANCHES)?;
                if variants.is_empty() {
                    return None;
                }
                if variants.len() == 1 {
                    push_prefix_literal(&mut prefix, &variants[0]);
                } else if variants.len() == 2 && variants[1].is_empty() {
                    combinations = combinations.checked_mul(2)?;
                    prefix.push(PrefixToken::Optional(variants.swap_remove(0)));
                } else {
                    combinations = combinations.checked_mul(variants.len())?;
                    prefix.push(PrefixToken::Alternation(variants));
                }
            }
            _ => return None,
        }

        if prefix.len() > MAX_PREFIX_TOKENS || combinations > MAX_PREFIX_COMBINATIONS {
            return None;
        }
    }

    Some(prefix)
}

fn parse_capture(hir: &Hir) -> Option<(ExcludedBytes, usize)> {
    let mut items = Vec::new();
    flatten_concat(hir, &mut items);
    if items.len() != 1 {
        return None;
    }
    let HirKind::Repetition(rep) = items[0].kind() else {
        return None;
    };
    if !rep.greedy || rep.max.is_some() || rep.min > 1 {
        return None;
    }
    let HirKind::Class(class) = rep.sub.kind() else {
        return None;
    };
    let excluded = class_to_excluded_bytes(class)?;
    Some((excluded, rep.min as usize))
}

fn parse_dot_repetition(hir: &Hir) -> Option<(DotMode, usize)> {
    let HirKind::Repetition(rep) = hir.kind() else {
        return None;
    };
    if !rep.greedy || rep.max.is_some() || rep.min > 1 {
        return None;
    }
    let HirKind::Class(class) = rep.sub.kind() else {
        return None;
    };
    let dot_mode = match class_to_excluded_bytes(class)? {
        ExcludedBytes::None => DotMode::Any,
        ExcludedBytes::One(b'\n') => DotMode::ExceptLF,
        ExcludedBytes::Two(b'\n', b'\r') => DotMode::ExceptCRLF,
        _ => return None,
    };
    Some((dot_mode, rep.min as usize))
}

enum SuffixPiece<'a> {
    Literal(Vec<u8>),
    Other(&'a Hir),
}

fn parse_delimiter(
    piece: &SuffixPiece<'_>,
    capture_excluded: ExcludedBytes,
) -> Option<Delimiter> {
    match piece {
        SuffixPiece::Literal(lit) => {
            let &first = lit.first()?;
            if !capture_excluded.contains(first) || std::str::from_utf8(lit).is_err() {
                return None;
            }
            Some(Delimiter::Literal(lit.clone().into_boxed_slice()))
        }
        SuffixPiece::Other(hir) => {
            let HirKind::Class(class) = hir.kind() else {
                return None;
            };
            let mask = class_to_ascii_mask(class)?;
            let excl_mask = capture_excluded.to_ascii_mask();
            if (mask & !excl_mask) != 0 {
                return None;
            }
            Some(Delimiter::ByteSet(mask))
        }
    }
}

fn parse_suffix(hirs: &[&Hir], capture_excluded: ExcludedBytes) -> Option<Suffix> {
    let mut pieces: Vec<SuffixPiece<'_>> = Vec::with_capacity(hirs.len());
    for &hir in hirs {
        match hir.kind() {
            HirKind::Empty => {}
            HirKind::Literal(lit) => {
                if std::str::from_utf8(&lit.0).is_err() {
                    return None;
                }
                if !lit.0.is_empty() {
                    if let Some(SuffixPiece::Literal(prev)) = pieces.last_mut() {
                        prev.extend_from_slice(&lit.0);
                    } else {
                        pieces.push(SuffixPiece::Literal(lit.0.to_vec()));
                    }
                }
            }
            _ => pieces.push(SuffixPiece::Other(hir)),
        }
    }

    match pieces.as_slice() {
        [] => Some(Suffix::End),
        [only] => {
            if let SuffixPiece::Other(hir) = only
                && let Some((dot_mode, 0)) = parse_dot_repetition(hir)
            {
                return Some(Suffix::DotStarEnd(dot_mode));
            }
            let delim = parse_delimiter(only, capture_excluded)?;
            Some(Suffix::DelimEnd(delim))
        }
        [first, SuffixPiece::Other(second)] => {
            let delim = parse_delimiter(first, capture_excluded)?;
            let (dot_mode, dot_min) = parse_dot_repetition(second)?;
            Some(Suffix::DelimDotEnd {
                delim,
                dot_mode,
                dot_min,
            })
        }
        _ => None,
    }
}

/// Attempts to compile `pattern` + `replacement` into a [`DirectExtractor`] by
/// inspecting its `regex_syntax::hir::Hir`.
fn try_build_direct_extractor(
    pattern: &str,
    replacement: &str,
) -> Option<DirectExtractor> {
    if (replacement != "${1}" && replacement != "$1") || pattern.len() > MAX_PATTERN_BYTES
    {
        return None;
    }

    let hir = regex_syntax::Parser::new().parse(pattern).ok()?;
    let props = hir.properties();
    if !props.is_utf8() || props.explicit_captures_len() != 1 {
        return None;
    }

    let mut items = Vec::new();
    flatten_concat(&hir, &mut items);
    if items.len() < 3 {
        return None;
    }

    if !matches!(items.first()?.kind(), HirKind::Look(Look::Start))
        || !matches!(items.last()?.kind(), HirKind::Look(Look::End))
    {
        return None;
    }

    let body = &items[1..items.len() - 1];
    let cap_pos = body
        .iter()
        .position(|h| matches!(h.kind(), HirKind::Capture(c) if c.index == 1))?;
    let HirKind::Capture(cap) = body[cap_pos].kind() else {
        unreachable!();
    };

    let prefix = parse_prefix(&body[..cap_pos])?;
    let (capture_excluded, capture_min_len) = parse_capture(&cap.sub)?;
    let suffix = parse_suffix(&body[cap_pos + 1..], capture_excluded)?;

    Some(DirectExtractor {
        prefix,
        capture_excluded,
        capture_min_len,
        suffix,
    })
}

struct ShortRegex {
    /// Shortened anchored regex used to extract capture group 1 directly.
    /// See [`try_build_short_extract_regex`] for details.
    short_re: Regex,
    /// Reusable capture locations for `short_re` to avoid per-row allocation.
    locs: CaptureLocations,
}

enum ExtractFastPath {
    /// HIR-compiled deterministic byte-slice extractor (zero regex engine calls).
    Direct(DirectExtractor),
    /// Shortened anchored regex fallback (strips trailing `.*$`).
    Short(ShortRegex),
}

/// Holds the normal compiled regex together with the optional fast path used
/// for anchored single-capture extraction patterns like
/// `regexp_replace(str, '^...(capture)...*$', '\1')`.
struct OptimizedRegex {
    /// Full regex used for the normal replacement path and as a correctness fallback.
    re: Regex,
    /// Precomputed state for the direct-extraction fast path, when applicable.
    fast_path: Option<ExtractFastPath>,
}

impl OptimizedRegex {
    /// Builds any reusable state needed by the extraction fast path.
    ///
    /// For single replacements (`limit == 1`), first attempts to compile an
    /// HIR-based [`DirectExtractor`] (zero regex engine calls), falling back to
    /// [`try_build_short_extract_regex`] and then full [`Regex::replacen`].
    fn new(re: Regex, limit: usize, pattern: &str, replacement: &str) -> Self {
        let fast_path = if limit == 1 {
            if let Some(direct) = try_build_direct_extractor(pattern, replacement) {
                Some(ExtractFastPath::Direct(direct))
            } else {
                try_build_short_extract_regex(pattern, replacement).map(|short_re| {
                    let locs = short_re.capture_locations();
                    ExtractFastPath::Short(ShortRegex { short_re, locs })
                })
            }
        } else {
            None
        };

        Self { re, fast_path }
    }

    /// Applies the direct-extraction fast path when it preserves the result of
    /// `Regex::replacen`; otherwise falls back to the full regex replacement.
    fn replacen<'a>(
        &mut self,
        val: &'a str,
        limit: usize,
        replacement: &str,
    ) -> Cow<'a, str> {
        match self.fast_path.as_mut() {
            Some(ExtractFastPath::Direct(extractor)) => {
                Cow::Borrowed(extractor.extract(val).unwrap_or(val))
            }
            Some(ExtractFastPath::Short(ShortRegex { short_re, locs })) => {
                // If the shortened regex does not match, the original anchored regex would
                // also leave the input unchanged.
                if short_re.captures_read(locs, val).is_none() {
                    return Cow::Borrowed(val);
                };

                // `captures_read` succeeded, so the overall shortened match is present.
                let match_end = locs.get(0).unwrap().1;
                if memchr(b'\n', &val.as_bytes()[match_end..]).is_some() {
                    // If there is a newline after the match, we can't use the short
                    // regex since it won't match across lines. Fall back to the full
                    // regex replacement.
                    return self.re.replacen(val, limit, replacement);
                };
                // The fast path only applies to `${1}` / `$1` replacements, so the result
                // is either capture group 1 or the empty string if that group did not match.
                if let Some((start, end)) = locs.get(1) {
                    Cow::Borrowed(&val[start..end])
                } else {
                    Cow::Borrowed("")
                }
            }
            None => self.re.replacen(val, limit, replacement),
        }
    }
}

/// For anchored patterns like `^...(capture)....*$` where the replacement
/// is `\1` or `$1`, build a shorter regex (stripping trailing `.*$`) and use
/// `captures_read` with `CaptureLocations` for direct extraction — no
/// `expand()`, no `String` allocation.
///
/// Structurally validates the pattern via HIR to ensure `^`, trailing greedy
/// `.*`, and `$` apply to the whole pattern (rejecting top-level alternations
/// such as `^(a)|b.*$`, inline multiline `(?m)`, escaped `\.*$`, ungreedy
/// `(?U)`, and CRLF `(?R)`).
fn try_build_short_extract_regex(pattern: &str, replacement: &str) -> Option<Regex> {
    if (replacement != "${1}" && replacement != "$1")
        || !pattern.starts_with('^')
        || !pattern.ends_with(".*$")
    {
        return None;
    }

    let hir = regex_syntax::Parser::new().parse(pattern).ok()?;
    if hir.properties().explicit_captures_len() != 1 {
        return None;
    }
    let mut items = Vec::new();
    flatten_concat(&hir, &mut items);
    if items.len() < 3
        || !matches!(items.first()?.kind(), HirKind::Look(Look::Start))
        || !matches!(items.last()?.kind(), HirKind::Look(Look::End))
        || !matches!(
            parse_dot_repetition(items[items.len() - 2]),
            Some((DotMode::ExceptLF | DotMode::Any, 0))
        )
    {
        return None;
    }

    let short = &pattern[..pattern.len() - 3];
    let re = Regex::new(short).ok()?;
    if re.captures_len() != 2 {
        return None;
    }
    Some(re)
}

/// Replaces substring(s) matching a PCRE-like regular expression.
///
/// The full list of supported features and syntax can be found at
/// <https://docs.rs/regex/latest/regex/#syntax>
///
/// Supported flags with the addition of 'g' can be found at
/// <https://docs.rs/regex/latest/regex/#grouping-and-flags>
///
/// # Examples
///
/// ```ignore
/// # use datafusion::prelude::*;
/// # use datafusion::error::Result;
/// # #[tokio::main]
/// # async fn main() -> Result<()> {
/// let ctx = SessionContext::new();
/// let df = ctx.read_csv("tests/data/regex.csv", CsvReadOptions::new()).await?;
///
/// // use the regexp_replace function to replace substring(s) without flags
/// let df = df.with_column(
///     "a",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement")])
/// )?;
/// // use the regexp_replace function to replace substring(s) with flags
/// let df = df.with_column(
///     "b",
///     regexp_replace(vec![col("values"), col("patterns"), col("replacement"), col("flags")]),
/// )?;
///
/// // literals can be used as well
/// let df = df.with_column(
///     "c",
///     regexp_replace(vec![lit("foobarbequebaz"), lit("(bar)(beque)"), lit(r"\2")]),
/// )?;
///
/// df.show().await?;
///
/// # Ok(())
/// # }
/// ```
pub fn regexp_replace<'a, T: OffsetSizeTrait, U>(
    string_array: U,
    pattern_array: U,
    replacement_array: U,
    flags_array: Option<U>,
) -> Result<ArrayRef>
where
    U: ArrayAccessor<Item = &'a str>,
{
    // Default implementation for regexp_replace, assumes all args are arrays
    // and args is a sequence of 3 or 4 elements.

    // creating Regex is expensive so create hashmap for memoization
    let mut patterns: HashMap<String, Regex> = HashMap::new();

    let datatype = string_array.data_type().to_owned();

    let string_array_iter = ArrayIter::new(string_array);
    let pattern_array_iter = ArrayIter::new(pattern_array);
    let replacement_array_iter = ArrayIter::new(replacement_array);

    match flags_array {
        None => {
            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .map(|((string, pattern), replacement)| {
                    match (string, pattern, replacement) {
                        (Some(string), Some(pattern), Some(replacement)) => {
                            let replacement = regex_replace_posix_groups(replacement);
                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(pattern) {
                                Some(re) => Ok(re),
                                None => match Regex::new(pattern) {
                                    Ok(re) => {
                                        patterns.insert(pattern.to_string(), re);
                                        Ok(patterns.get(pattern).unwrap())
                                    }
                                    Err(err) => {
                                        Err(DataFusionError::External(Box::new(err)))
                                    }
                                },
                            };

                            Some(re.map(|re| re.replace(string, replacement.as_str())))
                                .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
        Some(flags_array) => {
            let flags_array_iter = ArrayIter::new(flags_array);

            let result_iter = string_array_iter
                .zip(pattern_array_iter)
                .zip(replacement_array_iter)
                .zip(flags_array_iter)
                .map(|(((string, pattern), replacement), flags)| {
                    match (string, pattern, replacement, flags) {
                        (Some(string), Some(pattern), Some(replacement), Some(flags)) => {
                            let replacement = regex_replace_posix_groups(replacement);

                            // format flags into rust pattern
                            let (pattern, replace_all) = if flags == "g" {
                                (pattern.to_string(), true)
                            } else if flags.contains('g') {
                                (
                                    format!(
                                        "(?{}){}",
                                        flags.to_string().replace('g', ""),
                                        pattern
                                    ),
                                    true,
                                )
                            } else {
                                (format!("(?{flags}){pattern}"), false)
                            };

                            // if patterns hashmap already has regexp then use else create and return
                            let re = match patterns.get(&pattern) {
                                Some(re) => Ok(re),
                                None => match Regex::new(pattern.as_str()) {
                                    Ok(re) => {
                                        patterns.insert(pattern.clone(), re);
                                        Ok(patterns.get(&pattern).unwrap())
                                    }
                                    Err(err) => {
                                        Err(DataFusionError::External(Box::new(err)))
                                    }
                                },
                            };

                            Some(re.map(|re| {
                                if replace_all {
                                    re.replace_all(string, replacement.as_str())
                                } else {
                                    re.replace(string, replacement.as_str())
                                }
                            }))
                            .transpose()
                        }
                        _ => Ok(None),
                    }
                });

            match datatype {
                DataType::Utf8 | DataType::LargeUtf8 => {
                    let result =
                        result_iter.collect::<Result<GenericStringArray<T>>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                DataType::Utf8View => {
                    let result = result_iter.collect::<Result<StringViewArray>>()?;
                    Ok(Arc::new(result) as ArrayRef)
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}

/// Get the first argument from the given string array.
///
/// Note: If the array is empty or the first argument is null,
/// then aborts early.
macro_rules! fetch_string_arg {
    ($ARG:expr, $NAME:expr, $ARRAY_SIZE:expr) => {{
        let string_array_type = ($ARG).data_type();
        match string_array_type {
            dt if $ARG.len() == 0 || $ARG.is_null(0) => {
                // Mimicking the existing behavior of regexp_replace, if any of the scalar arguments
                // are actually null, then the result will be an array of the same size as the first argument with all nulls.
                //
                // Also acts like an early abort mechanism when the input array is empty.
                return Ok(new_null_array(dt, $ARRAY_SIZE));
            }
            DataType::Utf8 => {
                let array = as_string_array($ARG)?;
                array.value(0)
            }
            DataType::LargeUtf8 => {
                let array = as_large_string_array($ARG)?;
                array.value(0)
            }
            DataType::Utf8View => {
                let array = as_string_view_array($ARG)?;
                array.value(0)
            }
            _ => unreachable!(
                "Invalid data type for regexp_replace: {}",
                string_array_type
            ),
        }
    }};
}
/// Applies a [`DirectExtractor`] to a [`StringViewArray`] without copying string
/// bytes: every result is either an inline view (`len <= 12`), the original view
/// unchanged, or a zero-copy view referencing the input array's data buffers at
/// an adjusted offset.
fn apply_direct_extractor_string_view(
    string_view_array: &StringViewArray,
    extractor: &DirectExtractor,
) -> ArrayRef {
    let views = string_view_array.views();
    let nulls = string_view_array.nulls();
    let len = string_view_array.len();
    let mut has_out_of_line = false;
    let mut new_views = Vec::with_capacity(len);

    for (idx, &orig_view) in views.iter().enumerate() {
        if nulls.is_some_and(|n| n.is_null(idx)) {
            new_views.push(0);
            continue;
        }
        // SAFETY: validity was checked above and `idx < len`.
        let val = unsafe { string_view_array.value_unchecked(idx) };
        match extractor.extract_range(val) {
            Some((start, end)) => {
                let slice = &val.as_bytes()[start..end];
                if slice.len() > 12 {
                    has_out_of_line = true;
                    let byte_view = ByteView::from(orig_view);
                    new_views.push(make_view(
                        slice,
                        byte_view.buffer_index,
                        byte_view.offset + start as u32,
                    ));
                } else {
                    new_views.push(make_view(slice, 0, 0));
                }
            }
            None => {
                if val.len() > 12 {
                    has_out_of_line = true;
                }
                new_views.push(orig_view);
            }
        }
    }

    let data_buffers = if has_out_of_line {
        string_view_array.data_buffers().to_vec()
    } else {
        vec![]
    };

    // SAFETY:
    // - Null entries have view 0 and are masked by `nulls.cloned()`.
    // - Non-null non-matching entries reuse `orig_view` unchanged; if `val.len() > 12`,
    //   `has_out_of_line` is set so `data_buffers` are preserved.
    // - Non-null matching entries with `slice.len() <= 12` are inline views built by
    //   `make_view` from a valid UTF-8 subslice of `val`.
    // - Non-null matching entries with `slice.len() > 12` imply `val.len() > 12`, so
    //   `orig_view` is out-of-line in `data_buffers[byte_view.buffer_index]` at
    //   `byte_view.offset`, and `byte_view.offset + start` points to the exact valid
    //   UTF-8 subslice within that buffer.
    let result = unsafe {
        StringViewArray::new_unchecked(
            ScalarBuffer::from(new_views),
            data_buffers,
            nulls.cloned(),
        )
    };
    Arc::new(result) as ArrayRef
}

/// Applies a [`DirectExtractor`] directly to a string array (`Utf8`, `LargeUtf8`,
/// or `Utf8View`) without compiling or invoking `regex::Regex`.
fn apply_direct_extractor<T: OffsetSizeTrait>(
    array: &ArrayRef,
    extractor: &DirectExtractor,
) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let string_array = as_generic_string_array::<T>(array)?;

            let mut vals = BufferBuilder::<u8>::new({
                let offsets = string_array.value_offsets();
                (offsets[string_array.len()] - offsets[0])
                    .to_usize()
                    .unwrap()
            });
            let mut new_offsets = BufferBuilder::<T>::new(string_array.len() + 1);
            new_offsets.append(T::zero());

            string_array.iter().for_each(|val| {
                if let Some(val) = val {
                    let result = extractor.extract(val).unwrap_or(val);
                    vals.append_slice(result.as_bytes());
                }
                new_offsets.append(T::from_usize(vals.len()).unwrap());
            });

            let data = ArrayDataBuilder::new(GenericStringArray::<T>::DATA_TYPE)
                .len(string_array.len())
                .nulls(string_array.nulls().cloned())
                .buffers(vec![new_offsets.finish(), vals.finish()])
                .build()?;
            let result_array = GenericStringArray::<T>::from(data);
            Ok(Arc::new(result_array) as ArrayRef)
        }
        DataType::Utf8View => {
            let string_view_array = as_string_view_array(array)?;
            Ok(apply_direct_extractor_string_view(
                string_view_array,
                extractor,
            ))
        }
        other => unreachable!("Invalid data type for regexp_replace: {}", other),
    }
}

/// Special cased regex_replace implementation for the scenario where
/// the pattern, replacement and flags are static (arrays that are derived
/// from scalars). This means we can skip regex caching system and basically
/// hold a single Regex object for the replace operation. This also speeds
/// up the pre-processing time of the replacement string, since it only
/// needs to processed once.
fn regexp_replace_static_pattern_replace<T: OffsetSizeTrait>(
    args: &[ArrayRef],
) -> Result<ArrayRef> {
    let array_size = args[0].len();
    let pattern = fetch_string_arg!(&args[1], "pattern", array_size);
    let replacement = fetch_string_arg!(&args[2], "replacement", array_size);
    let flags = match args.len() {
        3 => None,
        4 => Some(fetch_string_arg!(&args[3], "flags", array_size)),
        other => {
            return exec_err!(
                "regexp_replace was called with {other} arguments. It requires at least 3 and at most 4."
            );
        }
    };

    // Embed the flag (if it exists) into the pattern. Limit will determine
    // whether this is a global match (as in replace all) or just a single
    // replace operation.
    let (pattern, limit) = match flags {
        Some("g") => (pattern.to_string(), 0),
        Some(flags) => (
            format!("(?{}){}", flags.to_string().replace('g', ""), pattern),
            !flags.contains('g') as usize,
        ),
        None => (pattern.to_string(), 1),
    };

    // Replaces the posix groups in the replacement string
    // with rust ones.
    let replacement = regex_replace_posix_groups(replacement);

    // Fast path: compile directly from HIR without compiling `regex::Regex` per batch.
    if limit == 1
        && let Some(extractor) = try_build_direct_extractor(&pattern, &replacement)
    {
        return apply_direct_extractor::<T>(&args[0], &extractor);
    }

    let re =
        Regex::new(&pattern).map_err(|err| DataFusionError::External(Box::new(err)))?;

    let mut opt_re = OptimizedRegex::new(re, limit, &pattern, &replacement);

    let string_array_type = args[0].data_type();
    match string_array_type {
        DataType::Utf8 | DataType::LargeUtf8 => {
            let string_array = as_generic_string_array::<T>(&args[0])?;

            // We are going to create the underlying string buffer from its parts
            // to be able to re-use the existing null buffer for sparse arrays.
            let mut vals = BufferBuilder::<u8>::new({
                let offsets = string_array.value_offsets();
                (offsets[string_array.len()] - offsets[0])
                    .to_usize()
                    .unwrap()
            });
            let mut new_offsets = BufferBuilder::<T>::new(string_array.len() + 1);
            new_offsets.append(T::zero());

            string_array.iter().for_each(|val| {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str());
                    vals.append_slice(result.as_bytes());
                }
                new_offsets.append(T::from_usize(vals.len()).unwrap());
            });

            let data = ArrayDataBuilder::new(GenericStringArray::<T>::DATA_TYPE)
                .len(string_array.len())
                .nulls(string_array.nulls().cloned())
                .buffers(vec![new_offsets.finish(), vals.finish()])
                .build()?;
            let result_array = GenericStringArray::<T>::from(data);
            Ok(Arc::new(result_array) as ArrayRef)
        }
        DataType::Utf8View => {
            let string_view_array = as_string_view_array(&args[0])?;

            let mut builder = StringViewBuilder::with_capacity(string_view_array.len());

            for val in string_view_array.iter() {
                if let Some(val) = val {
                    let result = opt_re.replacen(val, limit, replacement.as_str());
                    builder.append_value(result.as_ref());
                } else {
                    builder.append_null();
                }
            }

            let result = builder.finish();
            Ok(Arc::new(result) as ArrayRef)
        }
        _ => unreachable!(
            "Invalid data type for regexp_replace: {}",
            string_array_type
        ),
    }
}

/// Determine which implementation of the regexp_replace to use based
/// on the given set of arguments.
fn specialize_regexp_replace<T: OffsetSizeTrait>(
    args: &[ColumnarValue],
) -> Result<ArrayRef> {
    // This will serve as a dispatch table where we can
    // leverage it in order to determine whether the scalarity
    // of the given set of arguments fits a better specialized
    // function.
    let (is_source_scalar, is_pattern_scalar, is_replacement_scalar, is_flags_scalar) = (
        matches!(args[0], ColumnarValue::Scalar(_)),
        matches!(args[1], ColumnarValue::Scalar(_)),
        matches!(args[2], ColumnarValue::Scalar(_)),
        // The forth argument (flags) is optional; so in the event that
        // it is not available, we'll claim that it is scalar.
        matches!(args.get(3), Some(ColumnarValue::Scalar(_)) | None),
    );
    let len = args
        .iter()
        .fold(Option::<usize>::None, |acc, arg| match arg {
            ColumnarValue::Scalar(_) => acc,
            ColumnarValue::Array(a) => Some(a.len()),
        });
    let inferred_length = len.unwrap_or(1);
    match (
        is_source_scalar,
        is_pattern_scalar,
        is_replacement_scalar,
        is_flags_scalar,
    ) {
        // This represents a very hot path for the case where the there is
        // a single pattern that is being matched against and a single replacement.
        // This is extremely important to specialize on since it removes the overhead
        // of DF's in-house regex pattern cache (since there will be at most a single
        // pattern) and the pre-processing of the same replacement pattern at each
        // query.
        //
        // The flags needs to be a scalar as well since each pattern is actually
        // constructed with the flags embedded into the pattern itself. This means
        // even if the pattern itself is scalar, if the flags are an array then
        // we will create many regexes and it is best to use the implementation
        // that caches it. If there are no flags, we can simply ignore it here,
        // and let the specialized function handle it.
        (_, true, true, true) => {
            let hints = [
                Hint::Pad,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
                Hint::AcceptsSingular,
            ];
            let args = args
                .iter()
                .zip(hints.iter().chain(std::iter::repeat(&Hint::Pad)))
                .map(|(arg, hint)| {
                    // Decide on the length to expand this scalar to depending
                    // on the given hints.
                    let expansion_len = match hint {
                        Hint::AcceptsSingular => 1,
                        Hint::Pad => inferred_length,
                    };
                    arg.to_array(expansion_len)
                })
                .collect::<Result<Vec<_>>>()?;
            regexp_replace_static_pattern_replace::<T>(&args)
        }

        // If there are no specialized implementations, we'll fall back to the
        // generic implementation.
        (_, _, _, _) => {
            let args = args
                .iter()
                .map(|arg| arg.to_array(inferred_length))
                .collect::<Result<Vec<_>>>()?;

            match (
                args[0].data_type(),
                args[1].data_type(),
                args[2].data_type(),
                args.get(3).map(|a| a.data_type()),
            ) {
                (
                    DataType::Utf8,
                    DataType::Utf8,
                    DataType::Utf8,
                    Some(DataType::Utf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i32>();
                    let pattern_array = args[1].as_string::<i32>();
                    let replacement_array = args[2].as_string::<i32>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i32>());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::Utf8View,
                    DataType::Utf8View,
                    DataType::Utf8View,
                    Some(DataType::Utf8View) | None,
                ) => {
                    let string_array = args[0].as_string_view();
                    let pattern_array = args[1].as_string_view();
                    let replacement_array = args[2].as_string_view();
                    let flags_array = args.get(3).map(|a| a.as_string_view());
                    regexp_replace::<i32, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                (
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    DataType::LargeUtf8,
                    Some(DataType::LargeUtf8) | None,
                ) => {
                    let string_array = args[0].as_string::<i64>();
                    let pattern_array = args[1].as_string::<i64>();
                    let replacement_array = args[2].as_string::<i64>();
                    let flags_array = args.get(3).map(|a| a.as_string::<i64>());
                    regexp_replace::<i64, _>(
                        string_array,
                        pattern_array,
                        replacement_array,
                        flags_array,
                    )
                }
                other => {
                    exec_err!(
                        "Unsupported data type {other:?} for function regex_replace"
                    )
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use arrow::array::*;

    use super::*;

    #[test]
    fn test_regex_replace_posix_groups() {
        // Test that \1, \2, etc. are replaced with ${1}, ${2}, etc.
        assert_eq!(regex_replace_posix_groups(r"\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"\12"), "${12}");
        assert_eq!(regex_replace_posix_groups(r"X\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\1\2"), "${1}${2}");

        // Test double backslash (from SQL escaped strings like '\\1')
        assert_eq!(regex_replace_posix_groups(r"\\1"), "${1}");
        assert_eq!(regex_replace_posix_groups(r"X\\1Y"), "X${1}Y");
        assert_eq!(regex_replace_posix_groups(r"\\1\\2"), "${1}${2}");

        // Test 3 or 4 backslashes before digits to document expected behavior
        assert_eq!(regex_replace_posix_groups(r"\\\1"), r"\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\\1"), r"\\${1}");
        assert_eq!(regex_replace_posix_groups(r"\\\1\\\\2"), r"\${1}\\${2}");

        // Test that a lone backslash is NOT replaced (requires at least one digit)
        assert_eq!(regex_replace_posix_groups(r"\"), r"\");
        assert_eq!(regex_replace_posix_groups(r"foo\bar"), r"foo\bar");

        // Test that backslash followed by non-digit is preserved
        assert_eq!(regex_replace_posix_groups(r"\n"), r"\n");
        assert_eq!(regex_replace_posix_groups(r"\t"), r"\t");

        // Test \0 behavior: \0 is converted to ${0}, which in Rust's regex
        // replacement syntax substitutes the entire match. This is consistent
        // with POSIX behavior where \0 (or &) refers to the entire matched string.
        assert_eq!(regex_replace_posix_groups(r"\0"), "${0}");
        assert_eq!(
            regex_replace_posix_groups(r"prefix\0suffix"),
            "prefix${0}suffix"
        );
    }

    macro_rules! static_pattern_regexp_replace {
        ($name:ident, $T:ty, $O:ty) => {
            #[test]
            fn $name() {
                let values = vec!["abc", "acd", "abcd1234567890123", "123456789012abc"];
                let patterns = vec!["b"; 4];
                let replacement = vec!["foo"; 4];
                let expected =
                    vec!["afooc", "acd", "afoocd1234567890123", "123456789012afooc"];

                let values = <$T>::from(values);
                let patterns = <$T>::from(patterns);
                let replacements = <$T>::from(replacement);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace!(string_array, StringArray, i32);
    static_pattern_regexp_replace!(string_view_array, StringViewArray, i32);
    static_pattern_regexp_replace!(large_string_array, LargeStringArray, i64);

    macro_rules! static_pattern_regexp_replace_with_flags {
        ($name:ident, $T:ty, $O: ty) => {
            #[test]
            fn $name() {
                let values = vec![
                    "abc",
                    "aBc",
                    "acd",
                    "abcd1234567890123",
                    "aBcd1234567890123",
                    "123456789012abc",
                    "123456789012aBc",
                ];
                let expected = vec![
                    "afooc",
                    "afooc",
                    "acd",
                    "afoocd1234567890123",
                    "afoocd1234567890123",
                    "123456789012afooc",
                    "123456789012afooc",
                ];

                let values = <$T>::from(values);
                let patterns = StringArray::from(vec!["b"; 7]);
                let replacements = StringArray::from(vec!["foo"; 7]);
                let flags = StringArray::from(vec!["i"; 5]);
                let expected = <$T>::from(expected);

                let re = regexp_replace_static_pattern_replace::<$O>(&[
                    Arc::new(values),
                    Arc::new(patterns),
                    Arc::new(replacements),
                    Arc::new(flags),
                ])
                .unwrap();

                assert_eq!(re.as_ref(), &expected);
            }
        };
    }

    static_pattern_regexp_replace_with_flags!(string_array_with_flags, StringArray, i32);
    static_pattern_regexp_replace_with_flags!(
        string_view_array_with_flags,
        StringViewArray,
        i32
    );
    static_pattern_regexp_replace_with_flags!(
        large_string_array_with_flags,
        LargeStringArray,
        i64
    );

    #[test]
    fn test_static_pattern_regexp_replace_early_abort() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec![None::<&str>; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_when_empty() {
        let values = StringArray::from(Vec::<Option<&str>>::new());
        let patterns = StringArray::from(Vec::<Option<&str>>::new());
        let replacements = StringArray::from(Vec::<Option<&str>>::new());
        let expected = StringArray::from(Vec::<Option<&str>>::new());

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_early_abort_flags() {
        let values = StringArray::from(vec!["abc"; 5]);
        let patterns = StringArray::from(vec!["a"; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);
        let flags = StringArray::from(vec![None::<&str>; 5]);
        let expected = StringArray::from(vec![None::<&str>; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
            Arc::new(flags),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
    }

    #[test]
    fn test_static_pattern_regexp_replace_pattern_error() {
        let values = StringArray::from(vec!["abc"; 5]);
        // Deliberately using an invalid pattern to see how the single pattern
        // error is propagated on regexp_replace.
        let patterns = StringArray::from(vec!["["; 5]);
        let replacements = StringArray::from(vec!["foo"; 5]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ]);
        let pattern_err = re.expect_err("broken pattern should have failed");
        assert_eq!(
            pattern_err.strip_backtrace(),
            "External error: regex parse error:\n    [\n    ^\nerror: unclosed character class"
        );
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_null_buffers() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![
            Some("foo"),
            None,
            Some("b"),
            None,
            Some("foo"),
            None,
            None,
            Some("c"),
        ]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();

        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 4);
    }

    #[test]
    fn test_static_pattern_regexp_replace_with_sliced_null_buffer() {
        let values = StringArray::from(vec![
            Some("a"),
            None,
            Some("b"),
            None,
            Some("a"),
            None,
            None,
            Some("c"),
        ]);
        let values = values.slice(2, 5);
        let patterns = StringArray::from(vec!["a"; 1]);
        let replacements = StringArray::from(vec!["foo"; 1]);
        let expected = StringArray::from(vec![Some("b"), None, Some("foo"), None, None]);

        let re = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(values),
            Arc::new(patterns),
            Arc::new(replacements),
        ])
        .unwrap();
        assert_eq!(re.as_ref(), &expected);
        assert_eq!(re.null_count(), 3);
    }

    #[test]
    fn test_direct_extractor_compilation_eligibility() {
        let eligible_patterns = [
            // ClickBench Q29 URL extraction
            (r"^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            (r"^https?://(?:www\.)?([^/]+)/.*$", "$1"),
            // Literal alternation & multi-byte excluded class
            (r"^(?:http|https)://(?:www\.|m\.)?([^/?#]+)/.*$", "${1}"),
            (r"^(?:http|https)://(?:www\.)?([^/?#]+)[/?#].*$", "${1}"),
            // Non-URL patterns
            (r"^prefix_(?:opt_)?([^:]+):.*$", "${1}"),
            (r"^prefix_(?:opt_)?([^:]*):.*$", "${1}"),
            (r"^prefix_([^:]+):$", "${1}"),
            (r"^prefix_([^:]+):end$", "${1}"),
            (r"^prefix_([^:]+)$", "${1}"),
            (r"^prefix_([^/]+).*$", "${1}"),
            (r"^prefix_([^/]+)/.+$", "${1}"),
            // Single-char alternation lowered to Class by regex_syntax
            (r"^(?:a|b)([^/]+)/.*$", "${1}"),
            (r"^a?b?([^/]+)/.*$", "${1}"),
            // Flags compatible with direct extraction
            (r"(?s)^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            (r"(?R)^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            // Newline excluded inside capture too
            (r"^https?://(?:www\.)?([^/\n]+)/.*$", "${1}"),
            // Compound optional prefix
            (r"^(?:https?://)?(?:www\.)?([^/]+)/.*$", "${1}"),
            // No prefix at all
            (r"^([^/]+)/.*$", "${1}"),
        ];

        for (pattern, replacement) in eligible_patterns {
            let re = Regex::new(pattern).unwrap();
            let opt = OptimizedRegex::new(re, 1, pattern, replacement);
            assert!(
                matches!(opt.fast_path, Some(ExtractFastPath::Direct(_))),
                "expected DirectExtractor for pattern `{pattern}` replacement `{replacement}`"
            );
        }

        let ineligible_patterns = [
            // Not replacement \1 / $1
            (r"^https?://(?:www\.)?([^/]+)/.*$", "prefix_${1}"),
            (r"^https?://(?:www\.)?([^/]+)/.*$", "${0}"),
            (r"^https?://(?:www\.)?([^/]+)/.*$", "${2}"),
            (r"^https?://(?:www\.)?([^/]+)/.*$", "$$1"),
            // Multiline anchors (^ / $ match line boundaries)
            (r"(?m)^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            (r"^(?m)https?://([^/]+)/.*$", "${1}"),
            // Ungreedy mode
            (r"(?U)^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            (r"^https?://(?:www\.)?([^/]+?)/.*$", "${1}"),
            // Case-insensitive multi-char optional
            (r"(?i)^https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            // Multiple capture groups
            (r"^https?://((www\.)?([^/]+))/.*$", "${1}"),
            // Missing end anchor
            (r"^https?://(?:www\.)?([^/]+)/", "${1}"),
            // Missing start anchor
            (r"https?://(?:www\.)?([^/]+)/.*$", "${1}"),
            // Delimiter byte not in capture excluded set
            (r"^prefix_(.+)/.*$", "${1}"),
            (r"^prefix_([^?]+)/.*$", "${1}"),
            (r"^prefix_([^/]+)[/?].*$", "${1}"),
            // `.+` without delimiter requires capture backtracking
            (r"^prefix_([^/]+).+$", "${1}"),
            // Capture min >= 2 (char count != byte count for UTF-8)
            (r"^prefix_([^/]{2,})/.*$", "${1}"),
            // Non-ASCII excluded character
            (r"^prefix_([^é]+)/é.*$", "${1}"),
            // More than 3 excluded bytes
            (r"^prefix_([^/?#&]+)/.*$", "${1}"),
            // Excessive prefix branching (2^5 = 32 > MAX_PREFIX_COMBINATIONS)
            (r"^a?b?c?d?e?([^/]+)/.*$", "${1}"),
        ];

        for (pattern, replacement) in ineligible_patterns {
            let re = Regex::new(pattern).unwrap();
            let opt = OptimizedRegex::new(re, 1, pattern, replacement);
            assert!(
                !matches!(opt.fast_path, Some(ExtractFastPath::Direct(_))),
                "did not expect DirectExtractor for pattern `{pattern}` replacement `{replacement}`"
            );
        }

        // Global replacement (limit == 0) must not use DirectExtractor
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let opt = OptimizedRegex::new(Regex::new(pattern).unwrap(), 0, pattern, "${1}");
        assert!(opt.fast_path.is_none());
    }

    #[test]
    fn test_direct_extractor_differential_against_regex() {
        let url_inputs = [
            "",
            "not-a-url",
            "http://",
            "https://",
            "http:///",
            "http:///empty",
            "https:///empty",
            "http://www.example.com/path",
            "https://www.example.com/path/to/page?q=1#frag",
            "https://example.com/",
            "http://example.com/a",
            // Optional prefix backtracking: `www.` must be consumed by `([^/]+)`
            "http://www./path",
            "https://www./",
            "http://www./",
            "https://www./a/b",
            "http://www.www./x",
            // No trailing delimiter
            "http://www.com",
            "https://www.example.com",
            "http://www.",
            // Embedded newlines before, inside, and after match
            "\nhttp://www.example.com/path",
            "http://www.ex\nample.com/path",
            "http://www.example.com/pa\nth",
            "http://www.ex\nample.com/pa\nth",
            "http://www.\n/path",
            "http://www./\n",
            "http://www./pa\nth",
            "http://www.example.com/path\r\nmore",
            "http://www.example.com/\r",
            "http://www.example.com/\n",
            // Delimiters `?` and `#`
            "http://www.example.com?q=1/path",
            "https://m.example.com#hash",
            "http://www.example.com/path?q=1",
            "http://m./path",
            // Non-ASCII UTF-8 strings
            "https://www.例え.jp/パス",
            "https://café.com/über/straße",
            "http://www.🚀.com/path/✨",
            "https://www.αβγ.gr/δεζ",
            "http://www./🚀",
            "http://é/path",
            "http://www.é/path",
            // Case variations
            "HTTP://www.example.com/path",
            "http://WWW.example.com/path",
            "Http://Example.com/path",
        ];

        let url_patterns = [
            (r"^https?://(?:www\.)?([^/]+)/.*$", "${1}", true),
            (r"^https?://(?:www\.)?([^/]+)/.*$", "$1", true),
            (r"^https?://(?:www\.)?([^/]*)/.*$", "${1}", true),
            (
                r"^(?:http|https)://(?:www\.|m\.)?([^/?#]+)/.*$",
                "${1}",
                true,
            ),
            (
                r"^(?:http|https)://(?:www\.|m\.)?([^/?#]+)[/?#].*$",
                "${1}",
                true,
            ),
            (r"^(?:https?://)?(?:www\.)?([^/]+)/.*$", "${1}", true),
            (r"(?s)^https?://(?:www\.)?([^/]+)/.*$", "${1}", true),
            (r"(?R)^https?://(?:www\.)?([^/]+)/.*$", "${1}", true),
            (r"^https?://(?:www\.)?([^/\n]+)/.*$", "${1}", true),
            (r"^https?://(?:www\.)?([^/]+)/.+$", "${1}", true),
            (r"^https?://(?:www\.)?([^/]+)/$", "${1}", true),
            (r"^https?://(?:www\.)?([^/]+)$", "${1}", true),
            (r"^https?://(?:www\.)?([^/]+).*$", "${1}", true),
            // Fallback patterns (must also match Regex::replacen identically)
            (r"(?m)^https?://(?:www\.)?([^/]+)/.*$", "${1}", false),
            (r"^(?m)https?://([^/]+)/.*$", "${1}", false),
            (r"(?U)^https?://(?:www\.)?([^/]+)/.*$", "${1}", false),
            (r"(?i)^https?://(?:www\.)?([^/]+)/.*$", "${1}", false),
            (r"^https?://((www\.)?([^/]+))/.*$", "${1}", false),
            (r"^https?://(?:www\.)?([^/]+)/", "${1}", false),
        ];

        for (pattern, replacement, expect_direct) in url_patterns {
            let re = Regex::new(pattern).unwrap();
            let mut opt = OptimizedRegex::new(
                Regex::new(pattern).unwrap(),
                1,
                pattern,
                replacement,
            );
            assert_eq!(
                matches!(opt.fast_path, Some(ExtractFastPath::Direct(_))),
                expect_direct,
                "unexpected fast_path for pattern `{pattern}`"
            );
            for input in url_inputs {
                let expected = re.replacen(input, 1, replacement);
                let actual = opt.replacen(input, 1, replacement);
                assert_eq!(
                    actual.as_ref(),
                    expected.as_ref(),
                    "mismatch for pattern `{pattern}` on input `{input:?}`"
                );
            }
        }
    }

    #[test]
    fn test_direct_extractor_non_url_and_backtracking_differential() {
        let cases: &[(&str, &[&str])] = &[
            (
                r"^prefix_(?:opt_)?([^:]+):.*$",
                &[
                    "",
                    "prefix_opt_value:rest",
                    "prefix_value:rest",
                    "prefix_opt_:rest",
                    "prefix_:rest",
                    "prefix_opt_val:a\nb",
                    "prefix_opt_val\n2:rest",
                    "prefix_opt_日本語:残り",
                    "other_opt_value:rest",
                    "prefix_opt_value",
                ],
            ),
            (
                r"^prefix_(?:opt_)?([^:]*):.*$",
                &[
                    "prefix_opt_:rest",
                    "prefix_:rest",
                    "prefix_opt_val:rest",
                    "prefix_opt_:a\nb",
                ],
            ),
            // Leftmost-first alternation ordering: `(?:a|ab)` vs `(?:ab|a)`
            (
                r"^(?:a|ab)([^/]+)/.*$",
                &["abx/y", "ab/y", "a/y", "ax/y", "b/y", "/y", ""],
            ),
            (
                r"^(?:ab|a)([^/]+)/.*$",
                &["abx/y", "ab/y", "a/y", "ax/y", "b/y", "/y", ""],
            ),
            // Empty branch first in alternation
            (r"^(?:|a)([^/]+)/.*$", &["ab/y", "a/y", "/y", "x/y", ""]),
            // Cascading optional tokens
            (
                r"^a?b?([^/]+)/.*$",
                &["abc/x", "ab/x", "a/x", "b/x", "/x", "c/x", "ab/x\ny", ""],
            ),
            // Optional prefix containing the excluded byte
            (
                r"^(?:a/)?([^/]+)/.*$",
                &["a/b/c", "a/b\nc/d", "a/b/c\nd", "a//c", "/c", "a/"],
            ),
            (
                r"^(?:a|a/)?([^/]+)/.*$",
                &["a/b\nc/d", "a/b/c", "a//c", "ab/c", "/c"],
            ),
            // Multi-byte literal delimiter + end anchor vs `.*$`
            (
                r"^k=([^/]+)/end$",
                &[
                    "k=val/end",
                    "k=val/end2",
                    "k=val/x/end",
                    "k=/end",
                    "k=é/end",
                ],
            ),
            (
                r"^k=([^/]+)/end.*$",
                &[
                    "k=val/end",
                    "k=val/end/more",
                    "k=val/end\nmore",
                    "k=val/x/end",
                    "k=/end",
                ],
            ),
            // UTF-8 literal prefix & delimiter
            (
                r"^α(?:β)?([^:]+):.*$",
                &["αβγ:δ", "αβ:δ", "αγ:δ", "α:δ", "β:δ"],
            ),
            // Single-char alternation / ASCII class prefix
            (
                r"^(?:x|y)[0-9]?([^:]+):.*$",
                &["x1foo:bar", "x1:bar", "x:bar", "yfoo:bar", "z1foo:bar"],
            ),
        ];

        for &(pattern, inputs) in cases {
            let re = Regex::new(pattern).unwrap();
            let mut opt =
                OptimizedRegex::new(Regex::new(pattern).unwrap(), 1, pattern, "${1}");
            assert!(
                matches!(opt.fast_path, Some(ExtractFastPath::Direct(_))),
                "expected DirectExtractor for pattern `{pattern}`"
            );
            for &input in inputs {
                let expected = re.replacen(input, 1, "${1}");
                let actual = opt.replacen(input, 1, "${1}");
                assert_eq!(
                    actual.as_ref(),
                    expected.as_ref(),
                    "mismatch for pattern `{pattern}` on input `{input:?}`"
                );
            }
        }
    }

    #[test]
    fn test_direct_extractor_array_types_nulls_and_slices() {
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let replacement = r"\1";
        let values: Vec<Option<&str>> = vec![
            Some("https://www.example.com/path/to/page?q=1"),
            None,
            Some("http://www.very-long-domain-name-over-12-bytes.example.org/a/b/c"),
            Some("http://www./path"),
            Some("http://www.com"),
            Some("http:///empty"),
            Some("https://www.例え.jp/パス"),
            Some("http://a.io/x\ny"),
            Some(""),
            Some("short"),
            Some("a-non-matching-string-that-is-longer-than-twelve-bytes"),
            None,
        ];
        let expected: Vec<Option<&str>> = vec![
            Some("example.com"),
            None,
            Some("very-long-domain-name-over-12-bytes.example.org"),
            Some("www."),
            Some("http://www.com"),
            Some("http:///empty"),
            Some("例え.jp"),
            Some("http://a.io/x\ny"),
            Some(""),
            Some("short"),
            Some("a-non-matching-string-that-is-longer-than-twelve-bytes"),
            None,
        ];

        // Utf8
        let utf8_res = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(StringArray::from(values.clone())),
            Arc::new(StringArray::from(vec![pattern])),
            Arc::new(StringArray::from(vec![replacement])),
        ])
        .unwrap();
        assert_eq!(utf8_res.as_ref(), &StringArray::from(expected.clone()));

        // LargeUtf8
        let large_utf8_res = regexp_replace_static_pattern_replace::<i64>(&[
            Arc::new(LargeStringArray::from(values.clone())),
            Arc::new(LargeStringArray::from(vec![pattern])),
            Arc::new(LargeStringArray::from(vec![replacement])),
        ])
        .unwrap();
        assert_eq!(
            large_utf8_res.as_ref(),
            &LargeStringArray::from(expected.clone())
        );

        // Utf8View (full array)
        let view_input = StringViewArray::from(values.clone());
        let view_res = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(view_input.clone()),
            Arc::new(StringViewArray::from(vec![pattern])),
            Arc::new(StringViewArray::from(vec![replacement])),
        ])
        .unwrap();
        view_res.to_data().validate_full().unwrap();
        assert_eq!(view_res.as_ref(), &StringViewArray::from(expected.clone()));
        // Zero-copy check: output reuses the exact same data buffers as input.
        let view_res_arr = view_res.as_string_view();
        assert_eq!(
            view_res_arr.data_buffers().len(),
            view_input.data_buffers().len()
        );
        for (out_buf, in_buf) in view_res_arr
            .data_buffers()
            .iter()
            .zip(view_input.data_buffers().iter())
        {
            assert_eq!(out_buf.as_ptr(), in_buf.as_ptr());
        }

        // Utf8View (sliced array with nulls, short & long strings)
        let sliced_input = view_input.slice(1, 10);
        let sliced_res = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(sliced_input),
            Arc::new(StringViewArray::from(vec![pattern])),
            Arc::new(StringViewArray::from(vec![replacement])),
        ])
        .unwrap();
        sliced_res.to_data().validate_full().unwrap();
        assert_eq!(
            sliced_res.as_ref(),
            &StringViewArray::from(expected[1..11].to_vec())
        );

        // Utf8View where ALL outputs fit inline (<= 12 bytes): no data buffers retained!
        let all_short_input = StringViewArray::from(vec![
            "https://www.yandex.ru/search?text=very+long+query+string+here",
            "https://www.google.com/search?q=another+very+long+query+string",
            "http://www./long/path/that/exceeds/twelve/bytes",
        ]);
        assert!(!all_short_input.data_buffers().is_empty());
        let all_short_res = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(all_short_input),
            Arc::new(StringViewArray::from(vec![pattern])),
            Arc::new(StringViewArray::from(vec![replacement])),
        ])
        .unwrap();
        all_short_res.to_data().validate_full().unwrap();
        let all_short_arr = all_short_res.as_string_view();
        assert_eq!(
            all_short_arr,
            &StringViewArray::from(vec!["yandex.ru", "google.com", "www."])
        );
        assert!(
            all_short_arr.data_buffers().is_empty(),
            "inline-only StringViewArray output should not retain input data buffers"
        );

        // Utf8View with multiple data buffers (buffer_index > 0)
        let mut multi_buf_builder =
            StringViewBuilder::with_capacity(8).with_fixed_block_size(64);
        let multi_inputs = vec![
            Some("https://www.first-long-domain-in-buf0.example.com/path/12345"),
            None,
            Some("https://www.second-long-domain-in-buf1.example.org/path/67890"),
            Some("https://www.third-long-domain-in-buf2.example.net/path/abcde"),
            Some("http://www./short"),
            Some("non-matching-long-string-in-later-buffer-exceeding-12-bytes"),
        ];
        let multi_expected = vec![
            Some("first-long-domain-in-buf0.example.com"),
            None,
            Some("second-long-domain-in-buf1.example.org"),
            Some("third-long-domain-in-buf2.example.net"),
            Some("www."),
            Some("non-matching-long-string-in-later-buffer-exceeding-12-bytes"),
        ];
        for v in &multi_inputs {
            match v {
                Some(s) => multi_buf_builder.append_value(s),
                None => multi_buf_builder.append_null(),
            }
        }
        let multi_buf_input = multi_buf_builder.finish();
        assert!(
            multi_buf_input.data_buffers().len() > 1,
            "expected multiple data buffers, got {}",
            multi_buf_input.data_buffers().len()
        );
        let multi_res = regexp_replace_static_pattern_replace::<i32>(&[
            Arc::new(multi_buf_input.clone()),
            Arc::new(StringViewArray::from(vec![pattern])),
            Arc::new(StringViewArray::from(vec![replacement])),
        ])
        .unwrap();
        multi_res.to_data().validate_full().unwrap();
        assert_eq!(multi_res.as_ref(), &StringViewArray::from(multi_expected));
        assert_eq!(
            multi_res.as_string_view().data_buffers().len(),
            multi_buf_input.data_buffers().len()
        );
    }

    #[test]
    fn test_direct_extractor_named_capture_and_specialize_flags() {
        // Named capture group with `\1` replacement
        let named_pattern = r"^https?://(?:www\.)?(?P<host>[^/]+)/.*$";
        let re = Regex::new(named_pattern).unwrap();
        let mut opt = OptimizedRegex::new(
            Regex::new(named_pattern).unwrap(),
            1,
            named_pattern,
            "${1}",
        );
        assert!(matches!(opt.fast_path, Some(ExtractFastPath::Direct(_))));
        for input in [
            "https://www.example.com/a/b",
            "http://www./x",
            "http://example.com/a\nb",
            "not-a-url",
        ] {
            assert_eq!(
                opt.replacen(input, 1, "${1}").as_ref(),
                re.replacen(input, 1, "${1}").as_ref()
            );
        }

        // End-to-end via specialize_regexp_replace with scalar pattern/replacement/flags
        let pattern = r"^https?://(?:www\.)?([^/]+)/.*$";
        let inputs = vec![
            "https://www.example.com/a\nb",
            "http://www./path",
            "https://test.org/ok",
            "http://www.com",
        ];

        // Default (no flags): embedded `\n` in remainder fails match
        let res_default = specialize_regexp_replace::<i32>(&[
            ColumnarValue::Array(Arc::new(StringViewArray::from(inputs.clone()))),
            ColumnarValue::Scalar(ScalarValue::Utf8View(Some(pattern.to_string()))),
            ColumnarValue::Scalar(ScalarValue::Utf8View(Some(r"\1".to_string()))),
        ])
        .unwrap();
        res_default.to_data().validate_full().unwrap();
        assert_eq!(
            res_default.as_ref(),
            &StringViewArray::from(vec![
                "https://www.example.com/a\nb",
                "www.",
                "test.org",
                "http://www.com",
            ])
        );

        // With `'s'` flag (dot-matches-newline): embedded `\n` in remainder matches!
        let res_dotall = specialize_regexp_replace::<i32>(&[
            ColumnarValue::Array(Arc::new(StringViewArray::from(inputs.clone()))),
            ColumnarValue::Scalar(ScalarValue::Utf8View(Some(pattern.to_string()))),
            ColumnarValue::Scalar(ScalarValue::Utf8View(Some(r"\1".to_string()))),
            ColumnarValue::Scalar(ScalarValue::Utf8View(Some("s".to_string()))),
        ])
        .unwrap();
        res_dotall.to_data().validate_full().unwrap();
        assert_eq!(
            res_dotall.as_ref(),
            &StringViewArray::from(vec![
                "example.com",
                "www.",
                "test.org",
                "http://www.com",
            ])
        );

        // Alternation with empty branch followed by literal suffix
        let alt_pattern = r"^a(?:|b)c([^/]+)/.*$";
        let alt_re = Regex::new(alt_pattern).unwrap();
        let mut alt_opt =
            OptimizedRegex::new(Regex::new(alt_pattern).unwrap(), 1, alt_pattern, "${1}");
        assert!(matches!(
            alt_opt.fast_path,
            Some(ExtractFastPath::Direct(_))
        ));
        for input in ["acx/y", "abcx/y", "ac/y", "abc/y", "abx/y", ""] {
            assert_eq!(
                alt_opt.replacen(input, 1, "${1}").as_ref(),
                alt_re.replacen(input, 1, "${1}").as_ref()
            );
        }
    }

    #[test]
    fn test_short_extract_regex_structural_anchor_regression() {
        // Top-level alternation `^(a)|b.*$` starts with `^` and ends with `.*$`
        // syntactically, but neither anchor applies to the whole pattern.
        // Neither DirectExtractor nor ShortRegex may be enabled for it.
        let unsafe_patterns = [
            (r"^(a)|b.*$", &["ax", "zzbxx", "a", "b", "bxx", "xx"][..]),
            (r"^(a)\.*$", &["a", "a.", "a..", "a.x", "ax"][..]),
            (
                r"^(?m)https?://([^/]+)/.*$",
                &["http://x/path\nrest", "http://x/path"][..],
            ),
            (r"^(?R)(a).*$", &["a\r", "a\n", "ax"][..]),
            (r"^(?U)(a).*$", &["ax", "a\nx", "a"][..]),
        ];

        for (pattern, inputs) in unsafe_patterns {
            let re = Regex::new(pattern).unwrap();
            for replacement in ["$1", "${1}"] {
                let mut opt = OptimizedRegex::new(
                    Regex::new(pattern).unwrap(),
                    1,
                    pattern,
                    replacement,
                );
                assert!(
                    opt.fast_path.is_none(),
                    "expected no fast_path for unsafe pattern `{pattern}` with `{replacement}`"
                );
                for &input in inputs {
                    assert_eq!(
                        opt.replacen(input, 1, replacement).as_ref(),
                        re.replacen(input, 1, replacement).as_ref(),
                        "mismatch for `{pattern}` ({replacement}) on `{input:?}`"
                    );
                }
            }
        }

        // End-to-end via specialize_regexp_replace for the exact reviewer cases
        // (`$1` and `\1` replacements, Utf8 and Utf8View).
        let inputs = vec!["ax", "zzbxx", "a", "bxx"];
        let expected = vec!["ax", "zz", "a", ""];
        for replacement in ["$1", r"\1"] {
            let utf8_res = specialize_regexp_replace::<i32>(&[
                ColumnarValue::Array(Arc::new(StringArray::from(inputs.clone()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some(r"^(a)|b.*$".to_string()))),
                ColumnarValue::Scalar(ScalarValue::Utf8(Some(replacement.to_string()))),
            ])
            .unwrap();
            assert_eq!(utf8_res.as_ref(), &StringArray::from(expected.clone()));

            let view_res = specialize_regexp_replace::<i32>(&[
                ColumnarValue::Array(Arc::new(StringViewArray::from(inputs.clone()))),
                ColumnarValue::Scalar(ScalarValue::Utf8View(Some(
                    r"^(a)|b.*$".to_string(),
                ))),
                ColumnarValue::Scalar(ScalarValue::Utf8View(Some(
                    replacement.to_string(),
                ))),
            ])
            .unwrap();
            view_res.to_data().validate_full().unwrap();
            assert_eq!(view_res.as_ref(), &StringViewArray::from(expected.clone()));
        }

        // Structurally valid whole-pattern anchored regex outside DirectExtractor
        // (e.g. optional capture or positive class) still uses ShortRegex safely.
        let valid_short_patterns = [
            (r"^(a)?b.*$", &["bzzz", "abzzz", "b\nzzz", "zzz"][..]),
            (
                r"^foo([0-9]+)bar.*$",
                &["foo123barbaz", "foo123bar\nbaz", "foobar"][..],
            ),
        ];
        for (pattern, inputs) in valid_short_patterns {
            let re = Regex::new(pattern).unwrap();
            for replacement in ["$1", "${1}"] {
                let mut opt = OptimizedRegex::new(
                    Regex::new(pattern).unwrap(),
                    1,
                    pattern,
                    replacement,
                );
                assert!(
                    matches!(opt.fast_path, Some(ExtractFastPath::Short(_))),
                    "expected ShortRegex for structurally anchored `{pattern}` with `{replacement}`"
                );
                for &input in inputs {
                    assert_eq!(
                        opt.replacen(input, 1, replacement).as_ref(),
                        re.replacen(input, 1, replacement).as_ref(),
                        "mismatch for `{pattern}` ({replacement}) on `{input:?}`"
                    );
                }
            }
        }
    }
}
