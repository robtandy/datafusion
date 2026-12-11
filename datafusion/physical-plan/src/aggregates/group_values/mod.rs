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
}
