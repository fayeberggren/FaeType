//! Numbers as the tests print them: grouped and with a decimal comma, as
//! the project's prose writes them. The suites include this file as their
//! `common` module, and the crate's unit tests as `crate::test_common`.

use std::fmt::Display;

/// `value` as Rust displays it, its whole part grouped in threes by full
/// stops and its decimal point a comma: 58565 as "58.565", 14.9 as "14,9".
/// A fixed precision goes through `format_args!`, such as
/// `number(format_args!("{margin:.1}"))`. Text that is not a number, such
/// as `NaN`, comes back as displayed. O(d) for d digits.
pub fn number(value: impl Display) -> String {
    let text = value.to_string();
    let unsigned = text.strip_prefix('-').unwrap_or(&text);
    let (whole, fraction) = match unsigned.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (unsigned, None),
    };
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    if !digits(whole) || !fraction.is_none_or(digits) {
        return text;
    }
    let mut out = String::with_capacity(text.len() + whole.len() / 3);
    if unsigned.len() < text.len() {
        out.push('-');
    }
    for (index, digit) in whole.chars().enumerate() {
        if index > 0 && (whole.len() - index) % 3 == 0 {
            out.push('.');
        }
        out.push(digit);
    }
    if let Some(fraction) = fraction {
        out.push(',');
        out.push_str(fraction);
    }
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn groups_the_whole_part_and_writes_a_decimal_comma() {
        use super::number;
        assert_eq!(number(0), "0");
        assert_eq!(number(999), "999");
        assert_eq!(number(1_000), "1.000");
        assert_eq!(number(58_565usize), "58.565");
        assert_eq!(number(-1_234_567i64), "-1.234.567");
        assert_eq!(number(1_234.5f64), "1.234,5");
        assert_eq!(number(4_096f32), "4.096");
        assert_eq!(number(format_args!("{:.1}", 14.94)), "14,9");
        assert_eq!(number(f64::NAN), "NaN");
        assert_eq!(number(f64::NEG_INFINITY), "-inf");
    }
}
