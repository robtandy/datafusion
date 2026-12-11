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

//! [`GroupValues`] trait for storing and interning group keys

use arrow::array::types::{
    Date32Type, Date64Type, Decimal128Type, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType,
};
use arrow::array::{ArrayRef, downcast_primitive};
use arrow::datatypes::{DataType, SchemaRef, TimeUnit};
use datafusion_common::Result;
use datafusion_common::hash_utils::RandomState;

use datafusion_expr::EmitTo;

pub mod multi_group_by;

mod row;
pub use row::GroupValuesRows;
mod single_group_by;
use datafusion_physical_expr::binary_map::OutputType;
use multi_group_by::GroupValuesColumn;
pub use multi_group_by::packed_int::PackedMultiIntGroupValues;

pub(crate) use single_group_by::primitive::HashValue;

use crate::aggregates::{
    group_values::single_group_by::{
        boolean::GroupValuesBoolean, bytes::GroupValuesBytes,
        bytes_view::GroupValuesBytesView, primitive::GroupValuesPrimitive,
    },
    order::GroupOrdering,
};

mod metrics;
mod null_builder;

pub(crate) use metrics::GroupByMetrics;

/// Stores the group values during hash aggregation.
///
/// # Background
///
/// In a query such as `SELECT a, b, count(*) FROM t GROUP BY a, b`, the group values
/// identify each group, and correspond to all the distinct values of `(a,b)`.
///
/// ```sql
/// -- Input has 4 rows with 3 distinct combinations of (a,b) ("groups")
/// create table t(a int, b varchar)
/// as values (1, 'a'), (2, 'b'), (1, 'a'), (3, 'c');
///
/// select a, b, count(*) from t group by a, b;
/// ----
/// 1 a 2
/// 2 b 1
/// 3 c 1
/// ```
///
/// # Design
///
/// Managing group values is a performance critical operation in hash
/// aggregation. The major operations are:
///
/// 1. Intern: Quickly finding existing and adding new group values
/// 2. Emit: Returning the group values as an array
///
/// There are multiple specialized implementations of this trait optimized for
/// different data types and number of columns, optimized for these operations.
/// See [`new_group_values`] for details.
///
/// # Group Ids
///
/// Each distinct group in a hash aggregation is identified by a unique group id
/// (usize) which is assigned by instances of this trait. Group ids are
/// continuous without gaps, starting from 0.
pub trait GroupValues: Send {
    /// Calculates the group id for each input row of `cols`, assigning new
    /// group ids as necessary.
    ///
    /// When the function returns, `groups`  must contain the group id for each
    /// row in `cols`.
    ///
    /// If a row has the same value as a previous row, the same group id is
    /// assigned. If a row has a new value, the next available group id is
    /// assigned.
    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()>;

    /// Like [`Self::intern`], but reuses caller-provided per-row `u64` hashes
    /// instead of recomputing hashes from `cols`.
    ///
    /// Callers must ensure `hashes.len() == cols[0].len()` and that `hashes`
    /// were computed using `create_hashes` with the same [`RandomState`] seed
    /// as this [`GroupValues`] instance. Non-specialized implementations
    /// default to [`Self::intern`].
    fn intern_with_hashes(
        &mut self,
        cols: &[ArrayRef],
        _hashes: &[u64],
        groups: &mut Vec<usize>,
    ) -> Result<()> {
        self.intern(cols, groups)
    }

    /// Returns the number of bytes of memory used by this [`GroupValues`].
    ///
    /// May be expensive; check the implementation before calling on hot paths.
    fn size(&self) -> usize;

    /// Returns true if this [`GroupValues`] is empty
    fn is_empty(&self) -> bool;

    /// The number of values (distinct group values) stored in this [`GroupValues`]
    fn len(&self) -> usize;

    /// Emits the group values
    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>>;

    /// Like [`Self::emit`], and when this implementation retains
    /// `create_hashes`-compatible per-group `u64` hashes computed with its
    /// [`RandomState`], writes them into `hashes` in emitted group order
    /// (`0..len`) and returns `Ok((cols, true))`.
    ///
    /// Implementations that do not retain compatible hashes (or for partial
    /// `EmitTo::First` emits where hashes are not extracted) return
    /// `Ok((cols, false))`.
    fn emit_with_hashes(
        &mut self,
        emit_to: EmitTo,
        _hashes: &mut Vec<u64>,
    ) -> Result<(Vec<ArrayRef>, bool)> {
        Ok((self.emit(emit_to)?, false))
    }

    /// Clear the contents and shrink the capacity to the size of the batch (free up memory usage)
    fn clear_shrink(&mut self, num_rows: usize);

    /// Clear the stored group values while preserving the underlying hash table
    /// allocation so subsequent flushes do not rehash from capacity 0.
    fn clear_keeping_capacity(&mut self) {
        self.clear_shrink(usize::MAX);
    }

    /// Pre-allocate hash table capacity for at least `additional` distinct groups.
    fn reserve(&mut self, _additional: usize) {}
}

/// Return a specialized implementation of [`GroupValues`] for the given schema.
///
/// [`GroupValues`] implementations choosing logic:
///
///   - If group by single column, and type of this column has
///     the specific [`GroupValues`] implementation, such implementation
///     will be chosen.
///
///   - If group by multiple columns, and all column types have the specific
///     `GroupColumn` implementations, `GroupValuesColumn` will be chosen.
///
///   - Otherwise, the general implementation `GroupValuesRows` will be chosen.
///
/// `GroupColumn`:  crate::aggregates::group_values::multi_group_by::GroupColumn
/// `GroupValuesColumn`: crate::aggregates::group_values::multi_group_by::GroupValuesColumn
/// `GroupValuesRows`: crate::aggregates::group_values::GroupValuesRows
pub fn new_group_values(
    schema: SchemaRef,
    group_ordering: &GroupOrdering,
) -> Result<Box<dyn GroupValues>> {
    if schema.fields.len() == 1 {
        let d = schema.fields[0].data_type();

        macro_rules! downcast_helper {
            ($t:ty, $d:ident) => {
                return Ok(Box::new(GroupValuesPrimitive::<$t>::new($d.clone())))
            };
        }

        downcast_primitive! {
            d => (downcast_helper, d),
            _ => {}
        }

        match d {
            DataType::Date32 => {
                downcast_helper!(Date32Type, d);
            }
            DataType::Date64 => {
                downcast_helper!(Date64Type, d);
            }
            DataType::Time32(t) => match t {
                TimeUnit::Second => downcast_helper!(Time32SecondType, d),
                TimeUnit::Millisecond => downcast_helper!(Time32MillisecondType, d),
                _ => {}
            },
            DataType::Time64(t) => match t {
                TimeUnit::Microsecond => downcast_helper!(Time64MicrosecondType, d),
                TimeUnit::Nanosecond => downcast_helper!(Time64NanosecondType, d),
                _ => {}
            },
            DataType::Timestamp(t, _tz) => match t {
                TimeUnit::Second => downcast_helper!(TimestampSecondType, d),
                TimeUnit::Millisecond => downcast_helper!(TimestampMillisecondType, d),
                TimeUnit::Microsecond => downcast_helper!(TimestampMicrosecondType, d),
                TimeUnit::Nanosecond => downcast_helper!(TimestampNanosecondType, d),
            },
            DataType::Decimal128(_, _) => {
                downcast_helper!(Decimal128Type, d);
            }
            DataType::Utf8 => {
                return Ok(Box::new(GroupValuesBytes::<i32>::new(OutputType::Utf8)));
            }
            DataType::LargeUtf8 => {
                return Ok(Box::new(GroupValuesBytes::<i64>::new(OutputType::Utf8)));
            }
            DataType::Utf8View => {
                return Ok(Box::new(GroupValuesBytesView::new(OutputType::Utf8View)));
            }
            DataType::Binary => {
                return Ok(Box::new(GroupValuesBytes::<i32>::new(OutputType::Binary)));
            }
            DataType::LargeBinary => {
                return Ok(Box::new(GroupValuesBytes::<i64>::new(OutputType::Binary)));
            }
            DataType::BinaryView => {
                return Ok(Box::new(GroupValuesBytesView::new(OutputType::BinaryView)));
            }
            DataType::Boolean => {
                return Ok(Box::new(GroupValuesBoolean::new()));
            }
            _ => {}
        }
    }

    if PackedMultiIntGroupValues::supported_schema(schema.as_ref()) {
        return Ok(Box::new(PackedMultiIntGroupValues::try_new(schema)?));
    }

    if multi_group_by::supported_schema(schema.as_ref()) {
        if matches!(group_ordering, GroupOrdering::None) {
            Ok(Box::new(GroupValuesColumn::<false>::try_new(schema)?))
        } else {
            Ok(Box::new(GroupValuesColumn::<true>::try_new(schema)?))
        }
    } else {
        Ok(Box::new(GroupValuesRows::try_new(schema)?))
    }
}

/// Like [`new_group_values`], but configures all hash-based [`GroupValues`]
/// implementations with `random_state` so precomputed hashes produced with the
/// same seed can be reused across [`GroupValues::emit_with_hashes`] and
/// [`GroupValues::intern_with_hashes`].
pub fn new_group_values_with_random_state(
    schema: SchemaRef,
    group_ordering: &GroupOrdering,
    random_state: RandomState,
) -> Result<Box<dyn GroupValues>> {
    if schema.fields.len() == 1 {
        let d = schema.fields[0].data_type();

        macro_rules! downcast_helper {
            ($t:ty, $d:ident) => {
                return Ok(Box::new(GroupValuesPrimitive::<$t>::with_random_state(
                    $d.clone(),
                    random_state,
                )))
            };
        }

        downcast_primitive! {
            d => (downcast_helper, d),
            _ => {}
        }

        match d {
            DataType::Date32 => {
                downcast_helper!(Date32Type, d);
            }
            DataType::Date64 => {
                downcast_helper!(Date64Type, d);
            }
            DataType::Time32(t) => match t {
                TimeUnit::Second => downcast_helper!(Time32SecondType, d),
                TimeUnit::Millisecond => downcast_helper!(Time32MillisecondType, d),
                _ => {}
            },
            DataType::Time64(t) => match t {
                TimeUnit::Microsecond => downcast_helper!(Time64MicrosecondType, d),
                TimeUnit::Nanosecond => downcast_helper!(Time64NanosecondType, d),
                _ => {}
            },
            DataType::Timestamp(t, _tz) => match t {
                TimeUnit::Second => downcast_helper!(TimestampSecondType, d),
                TimeUnit::Millisecond => downcast_helper!(TimestampMillisecondType, d),
                TimeUnit::Microsecond => downcast_helper!(TimestampMicrosecondType, d),
                TimeUnit::Nanosecond => downcast_helper!(TimestampNanosecondType, d),
            },
            DataType::Decimal128(_, _) => {
                downcast_helper!(Decimal128Type, d);
            }
            DataType::Utf8 => {
                return Ok(Box::new(GroupValuesBytes::<i32>::with_random_state(
                    OutputType::Utf8,
                    random_state,
                )));
            }
            DataType::LargeUtf8 => {
                return Ok(Box::new(GroupValuesBytes::<i64>::with_random_state(
                    OutputType::Utf8,
                    random_state,
                )));
            }
            DataType::Utf8View => {
                return Ok(Box::new(GroupValuesBytesView::with_random_state(
                    OutputType::Utf8View,
                    random_state,
                )));
            }
            DataType::Binary => {
                return Ok(Box::new(GroupValuesBytes::<i32>::with_random_state(
                    OutputType::Binary,
                    random_state,
                )));
            }
            DataType::LargeBinary => {
                return Ok(Box::new(GroupValuesBytes::<i64>::with_random_state(
                    OutputType::Binary,
                    random_state,
                )));
            }
            DataType::BinaryView => {
                return Ok(Box::new(GroupValuesBytesView::with_random_state(
                    OutputType::BinaryView,
                    random_state,
                )));
            }
            DataType::Boolean => {
                return Ok(Box::new(GroupValuesBoolean::new()));
            }
            _ => {}
        }
    }

    if PackedMultiIntGroupValues::supported_schema(schema.as_ref()) {
        return Ok(Box::new(PackedMultiIntGroupValues::try_new(schema)?));
    }

    new_group_values_unpacked_with_random_state(schema, group_ordering, random_state)
}

/// Like [`new_group_values`], but skips the non-null [`PackedMultiIntGroupValues`]
/// fast path (used when promoting an optimistic packed table after encountering
/// a runtime NULL).
pub fn new_group_values_unpacked(
    schema: SchemaRef,
    group_ordering: &GroupOrdering,
) -> Result<Box<dyn GroupValues>> {
    if multi_group_by::supported_schema(schema.as_ref()) {
        if matches!(group_ordering, GroupOrdering::None) {
            Ok(Box::new(GroupValuesColumn::<false>::try_new(schema)?))
        } else {
            Ok(Box::new(GroupValuesColumn::<true>::try_new(schema)?))
        }
    } else {
        Ok(Box::new(GroupValuesRows::try_new(schema)?))
    }
}

/// Like [`new_group_values_unpacked`], configuring the returned [`GroupValues`]
/// with `random_state`.
pub fn new_group_values_unpacked_with_random_state(
    schema: SchemaRef,
    group_ordering: &GroupOrdering,
    random_state: RandomState,
) -> Result<Box<dyn GroupValues>> {
    if multi_group_by::supported_schema(schema.as_ref()) {
        if matches!(group_ordering, GroupOrdering::None) {
            Ok(Box::new(
                GroupValuesColumn::<false>::try_new_with_random_state(
                    schema,
                    random_state,
                )?,
            ))
        } else {
            Ok(Box::new(
                GroupValuesColumn::<true>::try_new_with_random_state(
                    schema,
                    random_state,
                )?,
            ))
        }
    } else {
        Ok(Box::new(GroupValuesRows::try_new_with_random_state(
            schema,
            random_state,
        )?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{
        BooleanArray, Int32Array, Int64Array, StringArray, StringViewArray,
    };
    use arrow::datatypes::{Field, Schema};
    use std::sync::Arc;

    #[test]
    fn clear_keeping_capacity_and_reserve_across_group_values_impls() -> Result<()> {
        let cases: Vec<(&str, SchemaRef, Vec<ArrayRef>, bool)> = vec![
            (
                "single_primitive_i64",
                Arc::new(Schema::new(vec![Field::new("a", DataType::Int64, true)])),
                vec![Arc::new(Int64Array::from_iter_values(0..1000i64))],
                true,
            ),
            (
                "single_utf8",
                Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, true)])),
                vec![Arc::new(StringArray::from(
                    (0..1000).map(|i| format!("key-{i:06}")).collect::<Vec<_>>(),
                ))],
                true,
            ),
            (
                "single_utf8view",
                Arc::new(Schema::new(vec![Field::new(
                    "sv",
                    DataType::Utf8View,
                    true,
                )])),
                vec![Arc::new(StringViewArray::from(
                    (0..1000)
                        .map(|i| format!("view-key-{i:06}-long"))
                        .collect::<Vec<_>>(),
                ))],
                true,
            ),
            (
                "single_boolean",
                Arc::new(Schema::new(vec![Field::new("b", DataType::Boolean, true)])),
                vec![Arc::new(BooleanArray::from(vec![
                    Some(true),
                    Some(false),
                    None,
                ]))],
                false,
            ),
            (
                "multi_packed_non_null_i64_i32",
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Int64, false),
                    Field::new("b", DataType::Int32, false),
                ])),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..1000i64)),
                    Arc::new(Int32Array::from_iter_values(0..1000i32)),
                ],
                true,
            ),
            (
                "multi_column_nullable_i64_i32",
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Int64, true),
                    Field::new("b", DataType::Int32, true),
                ])),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..1000i64)),
                    Arc::new(Int32Array::from_iter_values(0..1000i32)),
                ],
                true,
            ),
            (
                "multi_column_i64_utf8",
                Arc::new(Schema::new(vec![
                    Field::new("a", DataType::Int64, false),
                    Field::new("s", DataType::Utf8, false),
                ])),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..1000i64)),
                    Arc::new(StringArray::from(
                        (0..1000).map(|i| format!("s-{i:05}")).collect::<Vec<_>>(),
                    )),
                ],
                true,
            ),
        ];

        for (label, schema, cols, expect_retained_capacity) in cases {
            let mut gv = new_group_values(Arc::clone(&schema), &GroupOrdering::None)?;
            gv.reserve(2048);
            let reserved_size = gv.size();
            if expect_retained_capacity {
                assert!(
                    reserved_size >= 2048 * 8,
                    "{label}: expected reserve(2048) to allocate map capacity, got size={reserved_size}"
                );
            }

            let mut groups = Vec::new();
            gv.intern(&cols, &mut groups)?;
            let expected_len = cols[0].len();
            assert_eq!(gv.len(), expected_len, "{label}");

            let emitted1 = gv.emit(EmitTo::All)?;
            assert_eq!(emitted1[0].len(), expected_len, "{label}");
            gv.clear_keeping_capacity();
            assert!(gv.is_empty(), "{label}");
            if expect_retained_capacity {
                assert!(
                    gv.size() >= 2048 * 8,
                    "{label}: clear_keeping_capacity must retain hash table allocation, got {}",
                    gv.size()
                );
            }

            // Second cycle after clear_keeping_capacity must assign identical group IDs 0..N
            gv.intern(&cols, &mut groups)?;
            assert_eq!(groups, (0..expected_len).collect::<Vec<_>>(), "{label}");
            let emitted2 = gv.emit(EmitTo::All)?;
            assert_eq!(emitted1, emitted2, "{label}");

            gv.clear_shrink(0);
            assert!(gv.is_empty(), "{label}");
        }

        // Also exercise GroupValuesRows directly
        let rows_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]));
        let mut rows_gv = GroupValuesRows::try_new(rows_schema)?;
        rows_gv.reserve(2048);
        assert!(rows_gv.size() >= 2048 * 8);
        let cols: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from_iter_values(0..1000i64)),
            Arc::new(Int32Array::from_iter_values(0..1000i32)),
        ];
        let mut groups = Vec::new();
        rows_gv.intern(&cols, &mut groups)?;
        let e1 = rows_gv.emit(EmitTo::All)?;
        rows_gv.clear_keeping_capacity();
        assert!(rows_gv.size() >= 2048 * 8);
        rows_gv.intern(&cols, &mut groups)?;
        let e2 = rows_gv.emit(EmitTo::All)?;
        assert_eq!(e1, e2);

        Ok(())
    }

    #[test]
    fn intern_and_emit_with_hashes_parity_across_group_values_impls() -> Result<()> {
        use arrow::array::{BinaryViewArray, Float64Array};
        use datafusion_common::hash_utils::create_hashes;

        let seed = RandomState::with_seed(0x9e37_79b9_7f4a_7c15);

        struct TestCase {
            label: &'static str,
            schema: SchemaRef,
            b1: Vec<ArrayRef>,
            b2: Vec<ArrayRef>,
            expect_emitted_hashes: bool,
        }

        let cases = vec![
            TestCase {
                label: "single_utf8view",
                schema: Arc::new(Schema::new(vec![Field::new(
                    "url",
                    DataType::Utf8View,
                    true,
                )])),
                b1: vec![Arc::new(StringViewArray::from(vec![
                    Some("short"),
                    Some("https://clickbench.example.com/path/alpha?x=1&y=2"),
                    None,
                    Some("https://clickbench.example.com/path/beta?x=3"),
                    Some("short"),
                    None,
                ]))],
                b2: vec![Arc::new(StringViewArray::from(vec![
                    Some("https://clickbench.example.com/path/beta?x=3"),
                    Some("https://clickbench.example.com/path/gamma?z=9"),
                    Some(""),
                    None,
                    Some("short"),
                ]))],
                expect_emitted_hashes: true,
            },
            TestCase {
                label: "single_binaryview",
                schema: Arc::new(Schema::new(vec![Field::new(
                    "bin",
                    DataType::BinaryView,
                    true,
                )])),
                b1: vec![Arc::new(BinaryViewArray::from(vec![
                    Some(b"hi".as_slice()),
                    Some(b"longer-than-12-bytes-binary-1".as_slice()),
                    None,
                    Some(b"hi".as_slice()),
                ]))],
                b2: vec![Arc::new(BinaryViewArray::from(vec![
                    Some(b"longer-than-12-bytes-binary-1".as_slice()),
                    Some(b"longer-than-12-bytes-binary-2".as_slice()),
                    None,
                ]))],
                expect_emitted_hashes: true,
            },
            TestCase {
                label: "single_utf8",
                schema: Arc::new(Schema::new(vec![Field::new(
                    "s",
                    DataType::Utf8,
                    true,
                )])),
                b1: vec![Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("long-string-for-bytes-map-001"),
                    None,
                    Some("a"),
                ]))],
                b2: vec![Arc::new(StringArray::from(vec![
                    Some("long-string-for-bytes-map-001"),
                    Some("long-string-for-bytes-map-002"),
                    None,
                ]))],
                expect_emitted_hashes: true,
            },
            TestCase {
                label: "single_primitive_f64",
                schema: Arc::new(Schema::new(vec![Field::new(
                    "f",
                    DataType::Float64,
                    true,
                )])),
                b1: vec![Arc::new(Float64Array::from(vec![
                    Some(0.0),
                    Some(-0.0),
                    Some(1.5),
                    None,
                ]))],
                b2: vec![Arc::new(Float64Array::from(vec![
                    Some(-0.0),
                    Some(2.5),
                    None,
                ]))],
                expect_emitted_hashes: true,
            },
            TestCase {
                label: "multi_column_utf8view_i64",
                schema: Arc::new(Schema::new(vec![
                    Field::new("url", DataType::Utf8View, true),
                    Field::new("id", DataType::Int64, true),
                ])),
                b1: vec![
                    Arc::new(StringViewArray::from(vec![
                        Some("https://example.com/a/00000000001"),
                        Some("https://example.com/b/00000000002"),
                        None,
                        Some("https://example.com/a/00000000001"),
                    ])),
                    Arc::new(Int64Array::from(vec![Some(1), Some(2), None, Some(1)])),
                ],
                b2: vec![
                    Arc::new(StringViewArray::from(vec![
                        Some("https://example.com/b/00000000002"),
                        Some("https://example.com/c/00000000003"),
                        None,
                    ])),
                    Arc::new(Int64Array::from(vec![Some(2), Some(3), None])),
                ],
                expect_emitted_hashes: true,
            },
        ];

        for TestCase {
            label,
            schema,
            b1,
            b2,
            expect_emitted_hashes,
        } in cases
        {
            let mut h1 = vec![0u64; b1[0].len()];
            create_hashes(&b1, &seed, &mut h1)?;
            let mut h2 = vec![0u64; b2[0].len()];
            create_hashes(&b2, &seed, &mut h2)?;

            let mut gv_ref = new_group_values_with_random_state(
                Arc::clone(&schema),
                &GroupOrdering::None,
                seed.clone(),
            )?;
            let mut gv_prehashed = new_group_values_with_random_state(
                Arc::clone(&schema),
                &GroupOrdering::None,
                seed.clone(),
            )?;
            let mut gv_mixed = new_group_values_with_random_state(
                Arc::clone(&schema),
                &GroupOrdering::None,
                seed.clone(),
            )?;

            let mut g_ref = Vec::new();
            let mut g_pre = Vec::new();
            let mut g_mix = Vec::new();

            gv_ref.intern(&b1, &mut g_ref)?;
            gv_prehashed.intern_with_hashes(&b1, &h1, &mut g_pre)?;
            gv_mixed.intern(&b1, &mut g_mix)?;
            assert_eq!(g_ref, g_pre, "{label} batch1");
            assert_eq!(g_ref, g_mix, "{label} batch1 mixed");

            gv_ref.intern(&b2, &mut g_ref)?;
            gv_prehashed.intern_with_hashes(&b2, &h2, &mut g_pre)?;
            gv_mixed.intern_with_hashes(&b2, &h2, &mut g_mix)?;
            assert_eq!(g_ref, g_pre, "{label} batch2");
            assert_eq!(g_ref, g_mix, "{label} batch2 mixed");
            assert_eq!(gv_ref.len(), gv_prehashed.len(), "{label} len");
            // Prehashed table should account for its hash table & storage without
            // growing larger than the reference table (which also allocates hashes_buffer).
            assert!(
                gv_prehashed.size() > 0 && gv_prehashed.size() <= gv_ref.size(),
                "{label}: size mismatch ref={} prehashed={}",
                gv_ref.size(),
                gv_prehashed.size()
            );

            let mut emitted_hashes = Vec::new();
            let (emitted_pre, got_hashes) =
                gv_prehashed.emit_with_hashes(EmitTo::All, &mut emitted_hashes)?;
            let emitted_ref = gv_ref.emit(EmitTo::All)?;
            let emitted_mix = gv_mixed.emit(EmitTo::All)?;
            assert_eq!(emitted_ref, emitted_pre, "{label} emitted");
            assert_eq!(emitted_ref, emitted_mix, "{label} emitted mixed");
            assert_eq!(got_hashes, expect_emitted_hashes, "{label} got_hashes");

            if got_hashes {
                let mut recomputed = vec![0u64; emitted_pre[0].len()];
                create_hashes(&emitted_pre, &seed, &mut recomputed)?;
                assert_eq!(
                    emitted_hashes, recomputed,
                    "{label}: emit_with_hashes must match create_hashes bit-for-bit"
                );
            }
        }

        // Verify GroupValuesColumn (both non-streaming with non-inlined collision chains
        // and streaming) handles forced hash collisions in `intern_with_hashes` and `emit_with_hashes`.
        let col_schema = Arc::new(Schema::new(vec![
            Field::new("s", DataType::Utf8View, true),
            Field::new("n", DataType::Int64, true),
        ]));
        let cols: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from(vec![
                Some("collide_key_long_string_0001"),
                Some("collide_key_long_string_0002"),
                Some("collide_key_long_string_0003"),
                Some("collide_key_long_string_0001"),
                None,
            ])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(30),
                Some(10),
                None,
            ])),
        ];
        let same_hash = vec![0x1234_5678_9abc_def0_u64; cols[0].len()];

        for streaming in [false, true] {
            let mut gv: Box<dyn GroupValues> = if streaming {
                Box::new(GroupValuesColumn::<true>::try_new_with_random_state(
                    Arc::clone(&col_schema),
                    seed.clone(),
                )?)
            } else {
                Box::new(GroupValuesColumn::<false>::try_new_with_random_state(
                    Arc::clone(&col_schema),
                    seed.clone(),
                )?)
            };
            let mut gids = Vec::new();
            gv.intern_with_hashes(&cols, &same_hash, &mut gids)?;
            assert_eq!(gids, vec![0, 1, 2, 0, 3], "streaming={streaming}");
            let mut out_hashes = Vec::new();
            let (emitted, ok) = gv.emit_with_hashes(EmitTo::All, &mut out_hashes)?;
            assert!(ok);
            assert_eq!(emitted[0].len(), 4);
            assert_eq!(out_hashes, vec![0x1234_5678_9abc_def0_u64; 4]);
        }

        Ok(())
    }

    #[cfg(not(feature = "force_hash_collisions"))]
    #[test]
    fn h2_tag_and_h1_distribution_preserved_after_radix_partitioning_for_bytes_view()
    -> Result<()> {
        use datafusion_common::hash_utils::create_hashes;

        // Mirrors morsel/radix.rs level-0 layout:
        // bits [57..64) = hashbrown 7-bit H2 control tag
        // bits [51..57) = 6-bit L0 radix partition (64 partitions)
        // bits [0..33)  = hashbrown H1 bucket bits
        const RADIX_BITS: u32 = 6;
        const RADIX_SHIFT: u32 = 57 - RADIX_BITS; // 51
        const NUM_PARTS: usize = 1 << RADIX_BITS;
        const N: usize = 65_536;

        let seed = RandomState::with_seed(0x9e37_79b9_7f4a_7c15);
        let urls: ArrayRef = Arc::new(StringViewArray::from(
            (0..N)
                .map(|i| {
                    format!(
                        "https://clickbench.example.org/watch?v={i:08x}&ref=search_{}",
                        i % 997
                    )
                })
                .collect::<Vec<_>>(),
        ));
        let mut hashes = vec![0u64; N];
        create_hashes([&urls], &seed, &mut hashes)?;

        let mut h2_seen = vec![[false; 128]; NUM_PARTS];
        let mut h1_seen = vec![[false; 64]; NUM_PARTS];
        let mut part_rows: Vec<Vec<usize>> = vec![Vec::new(); NUM_PARTS];

        for (row, &h) in hashes.iter().enumerate() {
            let p = ((h >> RADIX_SHIFT) & ((NUM_PARTS - 1) as u64)) as usize;
            part_rows[p].push(row);
            h2_seen[p][(h >> 57) as usize] = true;
            h1_seen[p][(h & 63) as usize] = true;
        }

        let expected = N / NUM_PARTS;
        for p in 0..NUM_PARTS {
            assert!(
                part_rows[p].len() > expected / 2 && part_rows[p].len() < expected * 2,
                "partition {p} imbalanced: {}",
                part_rows[p].len()
            );
            let distinct_h2 = h2_seen[p].iter().filter(|&&b| b).count();
            let distinct_h1 = h1_seen[p].iter().filter(|&&b| b).count();
            assert!(
                distinct_h2 >= 120,
                "partition {p} lost hashbrown H2 entropy: {distinct_h2}/128"
            );
            assert_eq!(
                distinct_h1, 64,
                "partition {p} lost hashbrown H1 entropy: {distinct_h1}/64"
            );
        }

        // Verify partition 0 interns cleanly via `intern_with_hashes` with
        // identical group IDs to `intern`.
        let p0_urls: ArrayRef = Arc::new(StringViewArray::from(
            part_rows[0]
                .iter()
                .map(|&r| {
                    urls.as_any()
                        .downcast_ref::<StringViewArray>()
                        .unwrap()
                        .value(r)
                })
                .collect::<Vec<_>>(),
        ));
        let p0_hashes: Vec<u64> = part_rows[0].iter().map(|&r| hashes[r]).collect();
        let mut gv_pre =
            GroupValuesBytesView::with_random_state(OutputType::Utf8View, seed.clone());
        let mut gv_ref =
            GroupValuesBytesView::with_random_state(OutputType::Utf8View, seed);
        let mut g_pre = Vec::new();
        let mut g_ref = Vec::new();
        gv_pre.intern_with_hashes(&[Arc::clone(&p0_urls)], &p0_hashes, &mut g_pre)?;
        gv_ref.intern(&[Arc::clone(&p0_urls)], &mut g_ref)?;
        assert_eq!(g_pre, g_ref);
        // Re-inserting duplicates hits every existing entry
        gv_pre.intern_with_hashes(&[p0_urls], &p0_hashes, &mut g_pre)?;
        assert_eq!(g_pre, g_ref);
        assert_eq!(gv_pre.len(), part_rows[0].len());

        Ok(())
    }
}
