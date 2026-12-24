//! Stands in where there is no vector code.

use super::{Block, Output};

pub(crate) fn inverse_dct(_: &mut [i32], _: u32, _: u32, _: usize, _: usize) -> bool {
    false
}

pub(crate) fn inverse_dst(_: &mut [i32], _: u32) -> bool {
    false
}

pub(crate) fn add_residual(_: &mut [u16], _: usize, _: &[i32], _: usize, _: i16) -> bool {
    false
}

pub(crate) fn output(_: &Output, _: &mut [u16], _: usize) -> bool {
    false
}

pub(crate) fn rows_of_bytes(_: &Block<u8>, _: &mut [i16]) -> bool {
    false
}

pub(crate) fn rows_of_words(_: &Block<u16>, _: &mut [i16]) -> bool {
    false
}

pub(crate) fn columns_of_bytes(_: &Block<u8>, _: &mut [i16]) -> bool {
    false
}

pub(crate) fn columns_of_words(_: &Block<u16>, _: &mut [i16]) -> bool {
    false
}

pub(crate) fn columns_of_sums(_: &Block<i16>, _: &mut [i16]) -> bool {
    false
}
