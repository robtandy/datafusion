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

//! Specialized flat packed-key [`GroupValues`] for multi-column non-null
//! fixed-width integer, date, time, and timestamp group keys whose combined
//! width fits in `u64` (`<= 8` bytes) or `u128` (`9..=16` bytes).

use std::mem::size_of;
use std::sync::Arc;

use arrow::array::types::{
    Date32Type, Date64Type, Int8Type, Int16Type, Int32Type, Int64Type,
    Time32MillisecondType, Time32SecondType, Time64MicrosecondType, Time64NanosecondType,
    TimestampMicrosecondType, TimestampMillisecondType, TimestampNanosecondType,
    TimestampSecondType, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow::array::{Array, ArrayRef, AsArray, PrimitiveArray};
use arrow::datatypes::{DataType, Schema, SchemaRef, TimeUnit};
use datafusion_common::{Result, internal_err};
use datafusion_expr::EmitTo;
use hashbrown::HashTable;

use crate::aggregates::group_values::GroupValues;

/// Folded 64x64->128 multiply hash for packed `u64` keys.
#[inline(always)]
fn hash_u64(x: u64) -> u64 {
    let a = (x ^ 0x2d35_8dcc_aa6c_78a5) as u128;
    let b = (x.rotate_left(32) ^ 0x8bb8_4b93_962e_acc9) as u128;
    let p = a.wrapping_mul(b);
    let folded = (p as u64) ^ ((p >> 64) as u64) ^ x;
    let q = (folded as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15u128);
    (q as u64) ^ ((q >> 64) as u64)
}

/// Single-pass folded hash for packed `u128` keys with full avalanche across
/// both low bucket bits and top 7-bit hashbrown SIMD tag bits.
#[inline(always)]
fn hash_u128(k: u128) -> u64 {
    let lo = (k as u64) ^ 0x2d35_8dcc_aa6c_78a5;
    let hi = ((k >> 64) as u64) ^ 0x8bb8_4b93_962e_acc9;
    let p = (lo as u128).wrapping_mul(hi as u128);
    let folded = (p as u64) ^ ((p >> 64) as u64) ^ lo ^ hi;
    let q = (folded as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15u128);
    (q as u64) ^ ((q >> 64) as u64)
}

#[derive(Clone, Copy, Debug)]
enum PackedColKind {
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Date32,
    Time32Second,
    Time32Millisecond,
    Int64,
    UInt64,
    Date64,
    Time64Microsecond,
    Time64Nanosecond,
    TimestampSecond,
    TimestampMillisecond,
    TimestampMicrosecond,
    TimestampNanosecond,
}

impl PackedColKind {
    fn from_data_type(dt: &DataType) -> Option<Self> {
        Some(match dt {
            DataType::Int8 => Self::Int8,
            DataType::UInt8 => Self::UInt8,
            DataType::Int16 => Self::Int16,
            DataType::UInt16 => Self::UInt16,
            DataType::Int32 => Self::Int32,
            DataType::UInt32 => Self::UInt32,
            DataType::Date32 => Self::Date32,
            DataType::Time32(TimeUnit::Second) => Self::Time32Second,
            DataType::Time32(TimeUnit::Millisecond) => Self::Time32Millisecond,
            DataType::Int64 => Self::Int64,
            DataType::UInt64 => Self::UInt64,
            DataType::Date64 => Self::Date64,
            DataType::Time64(TimeUnit::Microsecond) => Self::Time64Microsecond,
            DataType::Time64(TimeUnit::Nanosecond) => Self::Time64Nanosecond,
            DataType::Timestamp(TimeUnit::Second, _) => Self::TimestampSecond,
            DataType::Timestamp(TimeUnit::Millisecond, _) => Self::TimestampMillisecond,
            DataType::Timestamp(TimeUnit::Microsecond, _) => Self::TimestampMicrosecond,
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Self::TimestampNanosecond,
            _ => return None,
        })
    }

    #[inline(always)]
    fn byte_width(self) -> usize {
        match self {
            Self::Int8 | Self::UInt8 => 1,
            Self::Int16 | Self::UInt16 => 2,
            Self::Int32
            | Self::UInt32
            | Self::Date32
            | Self::Time32Second
            | Self::Time32Millisecond => 4,
            Self::Int64
            | Self::UInt64
            | Self::Date64
            | Self::Time64Microsecond
            | Self::Time64Nanosecond
            | Self::TimestampSecond
            | Self::TimestampMillisecond
            | Self::TimestampMicrosecond
            | Self::TimestampNanosecond => 8,
        }
    }
}

#[derive(Clone, Debug)]
struct PackedColSpec {
    kind: PackedColKind,
    bit_shift: u32,
    data_type: DataType,
}

#[derive(Clone, Copy)]
enum RawSlice<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    U64(&'a [u64]),
}

#[inline]
fn extract_raw_slice<'a>(col: &'a ArrayRef, kind: PackedColKind) -> Result<RawSlice<'a>> {
    // SAFETY: reinterpreting `&[iN]` as `&[uN]` of identical width and alignment
    // is sound because all bit patterns are valid for `uN` and the slice
    // lifetime stays tied to `col`. Using `values()` respects Arrow slice offsets.
    macro_rules! signed_as_unsigned {
        ($arrow_ty:ty, $u_ty:ty, $variant:ident) => {{
            let arr = col.as_primitive_opt::<$arrow_ty>().ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "PackedMultiIntGroupValues: expected {:?} array, got {:?}",
                    <$arrow_ty as arrow::array::ArrowPrimitiveType>::DATA_TYPE,
                    col.data_type()
                )
            })?;
            let s = arr.values().as_ref();
            Ok(RawSlice::$variant(unsafe {
                std::slice::from_raw_parts(s.as_ptr() as *const $u_ty, s.len())
            }))
        }};
    }
    macro_rules! unsigned_slice {
        ($arrow_ty:ty, $variant:ident) => {{
            let arr = col.as_primitive_opt::<$arrow_ty>().ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "PackedMultiIntGroupValues: expected {:?} array, got {:?}",
                    <$arrow_ty as arrow::array::ArrowPrimitiveType>::DATA_TYPE,
                    col.data_type()
                )
            })?;
            Ok(RawSlice::$variant(arr.values().as_ref()))
        }};
    }
    match kind {
        PackedColKind::Int8 => signed_as_unsigned!(Int8Type, u8, U8),
        PackedColKind::UInt8 => unsigned_slice!(UInt8Type, U8),
        PackedColKind::Int16 => signed_as_unsigned!(Int16Type, u16, U16),
        PackedColKind::UInt16 => unsigned_slice!(UInt16Type, U16),
        PackedColKind::Int32 => signed_as_unsigned!(Int32Type, u32, U32),
        PackedColKind::UInt32 => unsigned_slice!(UInt32Type, U32),
        PackedColKind::Date32 => signed_as_unsigned!(Date32Type, u32, U32),
        PackedColKind::Time32Second => signed_as_unsigned!(Time32SecondType, u32, U32),
        PackedColKind::Time32Millisecond => {
            signed_as_unsigned!(Time32MillisecondType, u32, U32)
        }
        PackedColKind::Int64 => signed_as_unsigned!(Int64Type, u64, U64),
        PackedColKind::UInt64 => unsigned_slice!(UInt64Type, U64),
        PackedColKind::Date64 => signed_as_unsigned!(Date64Type, u64, U64),
        PackedColKind::Time64Microsecond => {
            signed_as_unsigned!(Time64MicrosecondType, u64, U64)
        }
        PackedColKind::Time64Nanosecond => {
            signed_as_unsigned!(Time64NanosecondType, u64, U64)
        }
        PackedColKind::TimestampSecond => {
            signed_as_unsigned!(TimestampSecondType, u64, U64)
        }
        PackedColKind::TimestampMillisecond => {
            signed_as_unsigned!(TimestampMillisecondType, u64, U64)
        }
        PackedColKind::TimestampMicrosecond => {
            signed_as_unsigned!(TimestampMicrosecondType, u64, U64)
        }
        PackedColKind::TimestampNanosecond => {
            signed_as_unsigned!(TimestampNanosecondType, u64, U64)
        }
    }
}

enum PackedStorage {
    /// Stores `(packed_key, group_id)` inline in the hash table (no indirection
    /// into `keys` during probing) and `keys` in insertion order for emit.
    U64 {
        map: HashTable<(u64, usize)>,
        keys: Vec<u64>,
        packed_buf: Vec<u64>,
    },
    /// Stores `(hash, group_id)` in a compact 16-byte hash table slot and
    /// `keys: Vec<u128>` in insertion order.
    U128 {
        map: HashTable<(u64, usize)>,
        keys: Vec<u128>,
        packed_buf: Vec<u128>,
    },
}

/// Flat packed-key [`GroupValues`] for multi-column non-null fixed-width
/// integer, date, time, and timestamp group keys (`2..=16` columns, total width
/// `<= 16` bytes).
pub struct PackedMultiIntGroupValues {
    schema: SchemaRef,
    cols: Vec<PackedColSpec>,
    storage: PackedStorage,
}

impl PackedMultiIntGroupValues {
    /// Returns `true` if `schema` has at least 2 columns, all fields are
    /// non-nullable, all column types are supported fixed-width integer/date/
    /// time/timestamp types, and their combined byte width is `<= 16`.
    pub fn supported_schema(schema: &Schema) -> bool {
        if schema.fields().len() < 2 {
            return false;
        }
        let mut total_bytes = 0usize;
        for field in schema.fields() {
            if field.is_nullable() {
                return false;
            }
            let Some(kind) = PackedColKind::from_data_type(field.data_type()) else {
                return false;
            };
            total_bytes += kind.byte_width();
            if total_bytes > 16 {
                return false;
            }
        }
        total_bytes > 0
    }

    /// Like [`Self::supported_schema`], but ignores field nullability metadata.
    ///
    /// Intended for callers that optimistically run packed interning via
    /// [`Self::try_intern_no_nulls`] and seamlessly fall back to a general
    /// [`GroupValues`] if a null value is ever encountered at runtime.
    pub fn supported_types_ignoring_nullability(schema: &Schema) -> bool {
        if schema.fields().len() < 2 {
            return false;
        }
        let mut total_bytes = 0usize;
        for field in schema.fields() {
            let Some(kind) = PackedColKind::from_data_type(field.data_type()) else {
                return false;
            };
            total_bytes += kind.byte_width();
            if total_bytes > 16 {
                return false;
            }
        }
        total_bytes > 0
    }

    /// Construct a new [`PackedMultiIntGroupValues`] for a non-nullable schema.
    pub fn try_new(schema: SchemaRef) -> Result<Self> {
        if !Self::supported_schema(schema.as_ref()) {
            return internal_err!(
                "Schema is not supported by PackedMultiIntGroupValues: {schema}"
            );
        }
        Self::try_new_inner(schema)
    }

    /// Construct a new [`PackedMultiIntGroupValues`] ignoring field nullability
    /// flags, for optimistic non-null execution with [`Self::try_intern_no_nulls`].
    pub fn try_new_optimistic(schema: SchemaRef) -> Result<Self> {
        if !Self::supported_types_ignoring_nullability(schema.as_ref()) {
            return internal_err!(
                "Schema types are not supported by PackedMultiIntGroupValues: {schema}"
            );
        }
        Self::try_new_inner(schema)
    }

    fn try_new_inner(schema: SchemaRef) -> Result<Self> {
        let mut cols = Vec::with_capacity(schema.fields().len());
        let mut bit_shift = 0u32;
        for field in schema.fields() {
            let kind =
                PackedColKind::from_data_type(field.data_type()).ok_or_else(|| {
                    datafusion_common::internal_datafusion_err!(
                        "Unsupported data type in PackedMultiIntGroupValues: {}",
                        field.data_type()
                    )
                })?;
            cols.push(PackedColSpec {
                kind,
                bit_shift,
                data_type: field.data_type().clone(),
            });
            bit_shift += (kind.byte_width() * 8) as u32;
        }
        let storage = if bit_shift <= 64 {
            PackedStorage::U64 {
                map: HashTable::new(),
                keys: Vec::new(),
                packed_buf: Vec::new(),
            }
        } else {
            PackedStorage::U128 {
                map: HashTable::new(),
                keys: Vec::new(),
                packed_buf: Vec::new(),
            }
        };
        Ok(Self {
            schema,
            cols,
            storage,
        })
    }

    /// Returns the schema of the group key columns.
    pub fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    /// Returns the current hash table slot capacity (useful for verifying
    /// capacity reuse and Phase-2 pre-sizing).
    pub fn map_capacity(&self) -> usize {
        match &self.storage {
            PackedStorage::U64 { map, .. } | PackedStorage::U128 { map, .. } => {
                map.capacity()
            }
        }
    }

    /// Intern `cols` if and only if no column contains any nulls.
    ///
    /// Returns `Ok(false)` without mutating internal state or `groups` when any
    /// input column has `null_count() > 0`, allowing optimistic callers to
    /// promote to a nullable [`GroupValues`] implementation seamlessly.
    pub fn try_intern_no_nulls(
        &mut self,
        cols: &[ArrayRef],
        groups: &mut Vec<usize>,
    ) -> Result<bool> {
        if cols.len() != self.cols.len() {
            return internal_err!(
                "PackedMultiIntGroupValues expected {} columns, got {}",
                self.cols.len(),
                cols.len()
            );
        }
        let num_rows = cols[0].len();
        if num_rows == 0 {
            groups.clear();
            return Ok(true);
        }
        if cols.iter().any(|c| c.null_count() > 0) {
            return Ok(false);
        }

        groups.clear();
        groups.try_reserve(num_rows).map_err(|e| {
            datafusion_common::exec_datafusion_err!(
                "PackedMultiIntGroupValues group index buffer allocation failed: {e}"
            )
        })?;

        if self.cols.len() == 2 {
            let r0 = extract_raw_slice(&cols[0], self.cols[0].kind)?;
            let r1 = extract_raw_slice(&cols[1], self.cols[1].kind)?;
            let shift1 = self.cols[1].bit_shift;
            match &mut self.storage {
                PackedStorage::U64 { map, keys, .. } => {
                    intern_two_cols_u64(r0, r1, shift1, map, keys, groups);
                }
                PackedStorage::U128 { map, keys, .. } => {
                    intern_two_cols_u128(r0, r1, shift1, map, keys, groups);
                }
            }
            return Ok(true);
        }

        match &mut self.storage {
            PackedStorage::U64 {
                map,
                keys,
                packed_buf,
            } => {
                packed_buf.clear();
                packed_buf.resize(num_rows, 0);
                for (col, spec) in cols.iter().zip(&self.cols) {
                    let raw = extract_raw_slice(col, spec.kind)?;
                    or_slice_into_u64(raw, spec.bit_shift, packed_buf);
                }
                for &key in packed_buf.iter() {
                    let gid = intern_one_u64(key, map, keys);
                    groups.push(gid);
                }
            }
            PackedStorage::U128 {
                map,
                keys,
                packed_buf,
            } => {
                packed_buf.clear();
                packed_buf.resize(num_rows, 0);
                for (col, spec) in cols.iter().zip(&self.cols) {
                    let raw = extract_raw_slice(col, spec.kind)?;
                    or_slice_into_u128(raw, spec.bit_shift, packed_buf);
                }
                for &key in packed_buf.iter() {
                    let gid = intern_one_u128(key, map, keys);
                    groups.push(gid);
                }
            }
        }
        Ok(true)
    }
}

#[inline(always)]
fn intern_one_u64(
    key: u64,
    map: &mut HashTable<(u64, usize)>,
    keys: &mut Vec<u64>,
) -> usize {
    let h = hash_u64(key);
    match map.find(h, |&(k, _)| k == key) {
        Some(&(_, gid)) => gid,
        None => {
            let gid = keys.len();
            keys.push(key);
            map.insert_unique(h, (key, gid), |&(k, _)| hash_u64(k));
            gid
        }
    }
}

#[inline(always)]
fn intern_one_u128(
    key: u128,
    map: &mut HashTable<(u64, usize)>,
    keys: &mut Vec<u128>,
) -> usize {
    let h = hash_u128(key);
    match map.find(h, |&(eh, gid)| {
        eh == h && unsafe { *keys.get_unchecked(gid) } == key
    }) {
        Some(&(_, gid)) => gid,
        None => {
            let gid = keys.len();
            keys.push(key);
            map.insert_unique(h, (h, gid), |&(eh, _)| eh);
            gid
        }
    }
}

macro_rules! dispatch_two_cols_u64 {
    ($s0:expr, $r1:expr, $shift1:expr, $map:expr, $keys:expr, $groups:expr) => {
        match $r1 {
            RawSlice::U8(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u64) | ((b as u64) << $shift1);
                    $groups.push(intern_one_u64(key, $map, $keys));
                }
            }
            RawSlice::U16(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u64) | ((b as u64) << $shift1);
                    $groups.push(intern_one_u64(key, $map, $keys));
                }
            }
            RawSlice::U32(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u64) | ((b as u64) << $shift1);
                    $groups.push(intern_one_u64(key, $map, $keys));
                }
            }
            RawSlice::U64(_) => unreachable!("two columns with u64 exceed 8 bytes"),
        }
    };
}

fn intern_two_cols_u64(
    r0: RawSlice<'_>,
    r1: RawSlice<'_>,
    shift1: u32,
    map: &mut HashTable<(u64, usize)>,
    keys: &mut Vec<u64>,
    groups: &mut Vec<usize>,
) {
    match r0 {
        RawSlice::U8(s0) => dispatch_two_cols_u64!(s0, r1, shift1, map, keys, groups),
        RawSlice::U16(s0) => dispatch_two_cols_u64!(s0, r1, shift1, map, keys, groups),
        RawSlice::U32(s0) => dispatch_two_cols_u64!(s0, r1, shift1, map, keys, groups),
        RawSlice::U64(_) => unreachable!("two columns with u64 exceed 8 bytes"),
    }
}

macro_rules! dispatch_two_cols_u128 {
    ($s0:expr, $r1:expr, $shift1:expr, $map:expr, $keys:expr, $groups:expr) => {
        match $r1 {
            RawSlice::U8(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u128) | ((b as u128) << $shift1);
                    $groups.push(intern_one_u128(key, $map, $keys));
                }
            }
            RawSlice::U16(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u128) | ((b as u128) << $shift1);
                    $groups.push(intern_one_u128(key, $map, $keys));
                }
            }
            RawSlice::U32(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u128) | ((b as u128) << $shift1);
                    $groups.push(intern_one_u128(key, $map, $keys));
                }
            }
            RawSlice::U64(s1) => {
                for (&a, &b) in $s0.iter().zip(s1.iter()) {
                    let key = (a as u128) | ((b as u128) << $shift1);
                    $groups.push(intern_one_u128(key, $map, $keys));
                }
            }
        }
    };
}

fn intern_two_cols_u128(
    r0: RawSlice<'_>,
    r1: RawSlice<'_>,
    shift1: u32,
    map: &mut HashTable<(u64, usize)>,
    keys: &mut Vec<u128>,
    groups: &mut Vec<usize>,
) {
    match r0 {
        RawSlice::U8(s0) => dispatch_two_cols_u128!(s0, r1, shift1, map, keys, groups),
        RawSlice::U16(s0) => dispatch_two_cols_u128!(s0, r1, shift1, map, keys, groups),
        RawSlice::U32(s0) => dispatch_two_cols_u128!(s0, r1, shift1, map, keys, groups),
        RawSlice::U64(s0) => dispatch_two_cols_u128!(s0, r1, shift1, map, keys, groups),
    }
}

fn or_slice_into_u64(raw: RawSlice<'_>, shift: u32, dst: &mut [u64]) {
    match raw {
        RawSlice::U8(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u64) << shift;
            }
        }
        RawSlice::U16(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u64) << shift;
            }
        }
        RawSlice::U32(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u64) << shift;
            }
        }
        RawSlice::U64(_) => unreachable!("column of width 8 in multi-col u64"),
    }
}

fn or_slice_into_u128(raw: RawSlice<'_>, shift: u32, dst: &mut [u128]) {
    match raw {
        RawSlice::U8(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u128) << shift;
            }
        }
        RawSlice::U16(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u128) << shift;
            }
        }
        RawSlice::U32(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u128) << shift;
            }
        }
        RawSlice::U64(s) => {
            for (d, &v) in dst.iter_mut().zip(s.iter()) {
                *d |= (v as u128) << shift;
            }
        }
    }
}

fn unpack_col_from_u64(keys: &[u64], spec: &PackedColSpec) -> ArrayRef {
    let shift = spec.bit_shift;
    macro_rules! build_prim {
        ($arrow_ty:ty, $u_ty:ty, $native:ty) => {{
            let vals: Vec<$native> = keys
                .iter()
                .map(|&k| ((k >> shift) as $u_ty) as $native)
                .collect();
            Arc::new(
                PrimitiveArray::<$arrow_ty>::new(vals.into(), None)
                    .with_data_type(spec.data_type.clone()),
            ) as ArrayRef
        }};
    }
    match spec.kind {
        PackedColKind::Int8 => build_prim!(Int8Type, u8, i8),
        PackedColKind::UInt8 => build_prim!(UInt8Type, u8, u8),
        PackedColKind::Int16 => build_prim!(Int16Type, u16, i16),
        PackedColKind::UInt16 => build_prim!(UInt16Type, u16, u16),
        PackedColKind::Int32 => build_prim!(Int32Type, u32, i32),
        PackedColKind::UInt32 => build_prim!(UInt32Type, u32, u32),
        PackedColKind::Date32 => build_prim!(Date32Type, u32, i32),
        PackedColKind::Time32Second => build_prim!(Time32SecondType, u32, i32),
        PackedColKind::Time32Millisecond => build_prim!(Time32MillisecondType, u32, i32),
        PackedColKind::Int64
        | PackedColKind::UInt64
        | PackedColKind::Date64
        | PackedColKind::Time64Microsecond
        | PackedColKind::Time64Nanosecond
        | PackedColKind::TimestampSecond
        | PackedColKind::TimestampMillisecond
        | PackedColKind::TimestampMicrosecond
        | PackedColKind::TimestampNanosecond => {
            unreachable!("8-byte column cannot be packed in multi-col u64")
        }
    }
}

fn unpack_col_from_u128(keys: &[u128], spec: &PackedColSpec) -> ArrayRef {
    let shift = spec.bit_shift;
    macro_rules! build_prim {
        ($arrow_ty:ty, $u_ty:ty, $native:ty) => {{
            let vals: Vec<$native> = keys
                .iter()
                .map(|&k| ((k >> shift) as $u_ty) as $native)
                .collect();
            Arc::new(
                PrimitiveArray::<$arrow_ty>::new(vals.into(), None)
                    .with_data_type(spec.data_type.clone()),
            ) as ArrayRef
        }};
    }
    match spec.kind {
        PackedColKind::Int8 => build_prim!(Int8Type, u8, i8),
        PackedColKind::UInt8 => build_prim!(UInt8Type, u8, u8),
        PackedColKind::Int16 => build_prim!(Int16Type, u16, i16),
        PackedColKind::UInt16 => build_prim!(UInt16Type, u16, u16),
        PackedColKind::Int32 => build_prim!(Int32Type, u32, i32),
        PackedColKind::UInt32 => build_prim!(UInt32Type, u32, u32),
        PackedColKind::Date32 => build_prim!(Date32Type, u32, i32),
        PackedColKind::Time32Second => build_prim!(Time32SecondType, u32, i32),
        PackedColKind::Time32Millisecond => build_prim!(Time32MillisecondType, u32, i32),
        PackedColKind::Int64 => build_prim!(Int64Type, u64, i64),
        PackedColKind::UInt64 => build_prim!(UInt64Type, u64, u64),
        PackedColKind::Date64 => build_prim!(Date64Type, u64, i64),
        PackedColKind::Time64Microsecond => build_prim!(Time64MicrosecondType, u64, i64),
        PackedColKind::Time64Nanosecond => build_prim!(Time64NanosecondType, u64, i64),
        PackedColKind::TimestampSecond => build_prim!(TimestampSecondType, u64, i64),
        PackedColKind::TimestampMillisecond => {
            build_prim!(TimestampMillisecondType, u64, i64)
        }
        PackedColKind::TimestampMicrosecond => {
            build_prim!(TimestampMicrosecondType, u64, i64)
        }
        PackedColKind::TimestampNanosecond => {
            build_prim!(TimestampNanosecondType, u64, i64)
        }
    }
}

impl GroupValues for PackedMultiIntGroupValues {
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        if !self.try_intern_no_nulls(cols, groups)? {
            return internal_err!(
                "PackedMultiIntGroupValues received null values for non-nullable schema"
            );
        }
        Ok(())
    }

    fn size(&self) -> usize {
        let dynamic = match &self.storage {
            PackedStorage::U64 {
                map,
                keys,
                packed_buf,
            } => map
                .allocation_size()
                .saturating_add(keys.capacity().saturating_mul(size_of::<u64>()))
                .saturating_add(packed_buf.capacity().saturating_mul(size_of::<u64>())),
            PackedStorage::U128 {
                map,
                keys,
                packed_buf,
            } => map
                .allocation_size()
                .saturating_add(keys.capacity().saturating_mul(size_of::<u128>()))
                .saturating_add(packed_buf.capacity().saturating_mul(size_of::<u128>())),
        };
        dynamic.saturating_add(size_of::<Self>())
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn len(&self) -> usize {
        match &self.storage {
            PackedStorage::U64 { keys, .. } => keys.len(),
            PackedStorage::U128 { keys, .. } => keys.len(),
        }
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        match &mut self.storage {
            PackedStorage::U64 { map, keys, .. } => match emit_to {
                EmitTo::All => {
                    let out = self
                        .cols
                        .iter()
                        .map(|spec| unpack_col_from_u64(keys, spec))
                        .collect();
                    map.clear();
                    keys.clear();
                    Ok(out)
                }
                EmitTo::First(n) => {
                    let out = self
                        .cols
                        .iter()
                        .map(|spec| unpack_col_from_u64(&keys[..n], spec))
                        .collect();
                    keys.drain(..n);
                    map.retain(|entry| match entry.1.checked_sub(n) {
                        Some(sub) => {
                            entry.1 = sub;
                            true
                        }
                        None => false,
                    });
                    Ok(out)
                }
            },
            PackedStorage::U128 { map, keys, .. } => match emit_to {
                EmitTo::All => {
                    let out = self
                        .cols
                        .iter()
                        .map(|spec| unpack_col_from_u128(keys, spec))
                        .collect();
                    map.clear();
                    keys.clear();
                    Ok(out)
                }
                EmitTo::First(n) => {
                    let out = self
                        .cols
                        .iter()
                        .map(|spec| unpack_col_from_u128(&keys[..n], spec))
                        .collect();
                    keys.drain(..n);
                    map.retain(|entry| match entry.1.checked_sub(n) {
                        Some(sub) => {
                            entry.1 = sub;
                            true
                        }
                        None => false,
                    });
                    Ok(out)
                }
            },
        }
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        match &mut self.storage {
            PackedStorage::U64 {
                map,
                keys,
                packed_buf,
            } => {
                map.clear();
                map.shrink_to(num_rows, |_| 0);
                keys.clear();
                keys.shrink_to(num_rows);
                packed_buf.clear();
                packed_buf.shrink_to(num_rows);
            }
            PackedStorage::U128 {
                map,
                keys,
                packed_buf,
            } => {
                map.clear();
                map.shrink_to(num_rows, |_| 0);
                keys.clear();
                keys.shrink_to(num_rows);
                packed_buf.clear();
                packed_buf.shrink_to(num_rows);
            }
        }
    }

    fn clear_keeping_capacity(&mut self) {
        match &mut self.storage {
            PackedStorage::U64 {
                map,
                keys,
                packed_buf,
            } => {
                map.clear();
                keys.clear();
                packed_buf.clear();
            }
            PackedStorage::U128 {
                map,
                keys,
                packed_buf,
            } => {
                map.clear();
                keys.clear();
                packed_buf.clear();
            }
        }
    }

    fn reserve(&mut self, additional: usize) {
        match &mut self.storage {
            PackedStorage::U64 { map, keys, .. } => {
                map.reserve(additional, |&(k, _)| hash_u64(k));
                let _ = keys.try_reserve(additional);
            }
            PackedStorage::U128 { map, keys, .. } => {
                map.reserve(additional, |&(h, _)| h);
                let _ = keys.try_reserve(additional);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        Date32Array, Date64Array, Int8Array, Int16Array, Int32Array, Int64Array,
        Time32MillisecondArray, Time32SecondArray, Time64MicrosecondArray,
        Time64NanosecondArray, TimestampMicrosecondArray, TimestampMillisecondArray,
        TimestampNanosecondArray, TimestampSecondArray, UInt8Array, UInt16Array,
        UInt32Array, UInt64Array,
    };
    use arrow::datatypes::Field;

    #[test]
    fn supported_schema_checks_nullability_types_and_width() {
        // Non-null (i64, i32) = 12 bytes -> supported (u128)
        let s_i64_i32 = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]);
        assert!(PackedMultiIntGroupValues::supported_schema(&s_i64_i32));

        // Non-null (i64, i64) = 16 bytes -> supported (u128)
        let s_i64_i64 = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
        ]);
        assert!(PackedMultiIntGroupValues::supported_schema(&s_i64_i64));

        // 17 bytes -> NOT supported
        let s_17 = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int64, false),
            Field::new("c", DataType::Int8, false),
        ]);
        assert!(!PackedMultiIntGroupValues::supported_schema(&s_17));

        // Single column -> NOT supported (handled by GroupValuesPrimitive)
        let s_1 = Schema::new(vec![Field::new("a", DataType::Int64, false)]);
        assert!(!PackedMultiIntGroupValues::supported_schema(&s_1));

        // Nullable column -> NOT supported by strict supported_schema,
        // but supported by optimistic check
        let s_nullable = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, true),
        ]);
        assert!(!PackedMultiIntGroupValues::supported_schema(&s_nullable));
        assert!(
            PackedMultiIntGroupValues::supported_types_ignoring_nullability(&s_nullable)
        );

        // Float / Utf8 -> NOT supported
        let s_float = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Float64, false),
        ]);
        assert!(!PackedMultiIntGroupValues::supported_schema(&s_float));
    }

    #[test]
    fn packed_u64_negative_and_boundary_roundtrip() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int16, false),
            Field::new("c", DataType::Int8, false),
            Field::new("d", DataType::UInt8, false),
        ]));
        let mut gv = PackedMultiIntGroupValues::try_new(Arc::clone(&schema))?;
        assert!(matches!(gv.storage, PackedStorage::U64 { .. }));

        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from(vec![-1, i32::MIN, i32::MAX, -1, 0])),
            Arc::new(Int16Array::from(vec![-2, i16::MIN, i16::MAX, -2, -1])),
            Arc::new(Int8Array::from(vec![-3, i8::MIN, i8::MAX, -3, -128])),
            Arc::new(UInt8Array::from(vec![255, 0, 128, 255, 1])),
        ];
        let mut groups = Vec::new();
        gv.intern(&cols, &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0, 3]);
        assert_eq!(gv.len(), 4);

        let emitted = gv.emit(EmitTo::All)?;
        assert_eq!(emitted.len(), 4);
        assert_eq!(
            emitted[0].as_primitive::<Int32Type>().values(),
            &[-1, i32::MIN, i32::MAX, 0]
        );
        assert_eq!(
            emitted[1].as_primitive::<Int16Type>().values(),
            &[-2, i16::MIN, i16::MAX, -1]
        );
        assert_eq!(
            emitted[2].as_primitive::<Int8Type>().values(),
            &[-3, i8::MIN, i8::MAX, -128]
        );
        assert_eq!(
            emitted[3].as_primitive::<UInt8Type>().values(),
            &[255, 0, 128, 1]
        );
        assert!(gv.is_empty());
        Ok(())
    }

    #[test]
    fn packed_u128_i64_i32_and_emit_first_preserves_order() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("watch_id", DataType::Int64, false),
            Field::new("client_ip", DataType::Int32, false),
        ]));
        let mut gv = PackedMultiIntGroupValues::try_new(Arc::clone(&schema))?;
        assert!(matches!(gv.storage, PackedStorage::U128 { .. }));

        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![-100, i64::MIN, i64::MAX, -100, 42])),
            Arc::new(Int32Array::from(vec![-1, 7, -999, -1, 0])),
        ];
        let mut groups = Vec::new();
        gv.intern(&cols, &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2, 0, 3]);

        // Emit first 2 groups, then re-intern a mix of evicted, retained, and new keys.
        let first = gv.emit(EmitTo::First(2))?;
        assert_eq!(
            first[0].as_primitive::<Int64Type>().values(),
            &[-100, i64::MIN]
        );
        assert_eq!(first[1].as_primitive::<Int32Type>().values(), &[-1, 7]);
        assert_eq!(gv.len(), 2);

        let cols2: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![i64::MAX, 42, -100])),
            Arc::new(Int32Array::from(vec![-999, 0, -1])),
        ];
        gv.intern(&cols2, &mut groups)?;
        assert_eq!(groups, vec![0, 1, 2]);
        let rest = gv.emit(EmitTo::All)?;
        assert_eq!(
            rest[0].as_primitive::<Int64Type>().values(),
            &[i64::MAX, 42, -100]
        );
        assert_eq!(rest[1].as_primitive::<Int32Type>().values(), &[-999, 0, -1]);
        Ok(())
    }

    #[test]
    fn packed_dates_times_timestamps_preserve_exact_types() -> Result<()> {
        let tz: Option<Arc<str>> = Some(Arc::from("UTC"));
        let ts_type = DataType::Timestamp(TimeUnit::Microsecond, tz);
        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", ts_type.clone(), false),
            Field::new("d32", DataType::Date32, false),
            Field::new("t32", DataType::Time32(TimeUnit::Millisecond), false),
        ]));
        let mut gv = PackedMultiIntGroupValues::try_new(Arc::clone(&schema))?;

        let cols: Vec<ArrayRef> = vec![
            Arc::new(
                TimestampMicrosecondArray::from(vec![1000, 2000, 1000])
                    .with_data_type(ts_type.clone()),
            ),
            Arc::new(Date32Array::from(vec![19000, 19001, 19000])),
            Arc::new(Time32MillisecondArray::from(vec![500, 600, 500])),
        ];
        let mut groups = Vec::new();
        gv.intern(&cols, &mut groups)?;
        assert_eq!(groups, vec![0, 1, 0]);
        let emitted = gv.emit(EmitTo::All)?;
        assert_eq!(emitted[0].data_type(), &ts_type);
        assert_eq!(emitted[1].data_type(), &DataType::Date32);
        assert_eq!(
            emitted[2].data_type(),
            &DataType::Time32(TimeUnit::Millisecond)
        );

        // Also cover Date64, Time32Second, Time64, Timestamp Sec/Ms/Ns, UInt16/32/64.
        let pairs: Vec<(SchemaRef, Vec<ArrayRef>)> = vec![
            (
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Date64, false),
                    Field::new("b", DataType::Time32(TimeUnit::Second), false),
                ])),
                vec![
                    Arc::new(Date64Array::from(vec![10, 20, 10])),
                    Arc::new(Time32SecondArray::from(vec![1, 2, 1])),
                ],
            ),
            (
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Time64(TimeUnit::Microsecond), false),
                    Field::new("b", DataType::Time64(TimeUnit::Nanosecond), false),
                ])),
                vec![
                    Arc::new(Time64MicrosecondArray::from(vec![10, 20, 10])),
                    Arc::new(Time64NanosecondArray::from(vec![100, 200, 100])),
                ],
            ),
            (
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Timestamp(TimeUnit::Second, None), false),
                    Field::new(
                        "b",
                        DataType::Timestamp(
                            TimeUnit::Millisecond,
                            Some("America/New_York".into()),
                        ),
                        false,
                    ),
                ])),
                vec![
                    Arc::new(TimestampSecondArray::from(vec![1, 2, 1])),
                    Arc::new(
                        TimestampMillisecondArray::from(vec![1000, 2000, 1000])
                            .with_timezone("America/New_York"),
                    ),
                ],
            ),
            (
                Arc::new(Schema::new(vec![
                    Field::new(
                        "a",
                        DataType::Timestamp(TimeUnit::Nanosecond, None),
                        false,
                    ),
                    Field::new("b", DataType::UInt64, false),
                ])),
                vec![
                    Arc::new(TimestampNanosecondArray::from(vec![9, 8, 9])),
                    Arc::new(UInt64Array::from(vec![u64::MAX, 0, u64::MAX])),
                ],
            ),
            (
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::UInt16, false),
                    Field::new("b", DataType::UInt32, false),
                ])),
                vec![
                    Arc::new(UInt16Array::from(vec![u16::MAX, 1, u16::MAX])),
                    Arc::new(UInt32Array::from(vec![u32::MAX, 2, u32::MAX])),
                ],
            ),
        ];

        for (schema, cols) in pairs {
            let mut gv = PackedMultiIntGroupValues::try_new(Arc::clone(&schema))?;
            let mut groups = Vec::new();
            gv.intern(&cols, &mut groups)?;
            assert_eq!(groups, vec![0, 1, 0]);
            let out = gv.emit(EmitTo::All)?;
            for (field, arr) in schema.fields().iter().zip(out.iter()) {
                assert_eq!(arr.data_type(), field.data_type());
                assert_eq!(arr.len(), 2);
                assert_eq!(arr.null_count(), 0);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_handles_sliced_arrays_capacity_reuse_and_reserve() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let mut gv = PackedMultiIntGroupValues::try_new(Arc::clone(&schema))?;
        gv.reserve(1024);
        let cap_after_reserve = gv.map_capacity();
        assert!(cap_after_reserve >= 1024);

        let full_a: ArrayRef = Arc::new(Int64Array::from_iter_values(0..200i64));
        let full_b: ArrayRef = Arc::new(Int32Array::from_iter_values(0..200i32));
        let sliced = vec![full_a.slice(50, 100), full_b.slice(50, 100)];
        let mut groups = Vec::new();
        gv.intern(&sliced, &mut groups)?;
        assert_eq!(gv.len(), 100);

        let emitted = gv.emit(EmitTo::All)?;
        assert_eq!(emitted[0].as_primitive::<Int64Type>().value(0), 50);
        assert_eq!(emitted[1].as_primitive::<Int32Type>().value(99), 149);
        gv.clear_keeping_capacity();
        assert_eq!(gv.map_capacity(), cap_after_reserve);

        gv.clear_shrink(0);
        assert_eq!(gv.map_capacity(), 0);
        Ok(())
    }

    #[test]
    fn packed_optimistic_rejects_null_without_mutating() -> Result<()> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let mut gv = PackedMultiIntGroupValues::try_new_optimistic(Arc::clone(&schema))?;
        let non_null: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(Int32Array::from(vec![10, 20])),
        ];
        let mut groups = Vec::new();
        assert!(gv.try_intern_no_nulls(&non_null, &mut groups)?);
        assert_eq!(groups, vec![0, 1]);

        let with_null: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from(vec![Some(3), None])),
            Arc::new(Int32Array::from(vec![Some(30), Some(40)])),
        ];
        assert!(!gv.try_intern_no_nulls(&with_null, &mut groups)?);
        assert_eq!(gv.len(), 2);
        Ok(())
    }
}
