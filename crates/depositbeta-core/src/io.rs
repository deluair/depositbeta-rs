//! Zero-dependency streaming RFC-4180 CSV reader/writer, lossless IEEE-754 JSON
//! serializer, and FDIC Call Report / Summary of Deposits / UST / panel data loaders.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Cursor, Write};
use std::path::Path;

use crate::dss::{DepositPanel, DepositPanelObs};
use crate::error::{DepositbetaError, Result};
use crate::jmps::{AociRegime, AssetBucket, AssetClass, BankBalanceSheet};
use crate::linalg::NeumaierSum;

/// Parsed tabular CSV document with named headers and row slices.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column header names from row 1.
    pub headers: Vec<String>,
    /// Data rows, each matching `headers.len()`.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Looks up the zero-based column index for `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Returns the number of data rows.
    #[inline]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// Returns `true` if there are zero data rows.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Parses a required finite `f64` from `(row_idx, col_idx)`.
    pub fn get_f64(&self, row_idx: usize, col_idx: usize) -> Result<f64> {
        let col_name = self
            .headers
            .get(col_idx)
            .map(String::as_str)
            .unwrap_or("unknown");
        let cell = self.rows.get(row_idx).and_then(|r| r.get(col_idx)).ok_or(
            DepositbetaError::DimensionMismatch {
                expected: self.rows.len(),
                actual: row_idx,
                context: "CsvTable::get_f64",
            },
        )?;
        parse_req_f64(cell, row_idx + 2, col_name)
    }

    /// Parses a required `i64` from `(row_idx, col_idx)`.
    pub fn get_i64(&self, row_idx: usize, col_idx: usize) -> Result<i64> {
        let col_name = self
            .headers
            .get(col_idx)
            .map(String::as_str)
            .unwrap_or("unknown");
        let cell = self.rows.get(row_idx).and_then(|r| r.get(col_idx)).ok_or(
            DepositbetaError::DimensionMismatch {
                expected: self.rows.len(),
                actual: row_idx,
                context: "CsvTable::get_i64",
            },
        )?;
        parse_req_i64(cell, row_idx + 2, col_name)
    }

    /// Returns a trimmed string slice at `(row_idx, col_idx)`.
    pub fn get_str(&self, row_idx: usize, col_idx: usize) -> Result<&str> {
        let cell = self.rows.get(row_idx).and_then(|r| r.get(col_idx)).ok_or(
            DepositbetaError::DimensionMismatch {
                expected: self.rows.len(),
                actual: row_idx,
                context: "CsvTable::get_str",
            },
        )?;
        Ok(cell.trim())
    }
}

/// Fast zero-dependency streaming RFC-4180 CSV reader over any `BufRead` source.
///
/// Reuses an internal row buffer across records so 180,000+ row panels stream in
/// $O(\text{row width})$ working memory without loading the entire file into RAM.
pub struct StreamingCsvReader<R: BufRead> {
    reader: R,
    headers: Vec<String>,
    line_buf: String,
    line_number: usize,
    eof: bool,
}

impl StreamingCsvReader<BufReader<File>> {
    /// Opens a CSV file from disk with a 64 KiB read buffer and parses the header row.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::with_capacity(64 * 1024, file);
        Self::from_buf_read(reader)
    }
}

impl<R: BufRead> StreamingCsvReader<R> {
    /// Initializes a streaming CSV reader from any buffered byte stream and reads row 1 headers.
    pub fn from_buf_read(reader: R) -> Result<Self> {
        let mut this = Self {
            reader,
            headers: Vec::new(),
            line_buf: String::with_capacity(512),
            line_number: 0,
            eof: false,
        };
        let mut header_row = Vec::new();
        let has_header = this.read_raw_record(&mut header_row, true)?;
        if !has_header || header_row.is_empty() {
            return Err(DepositbetaError::EmptyInput {
                context: "io::StreamingCsvReader (missing header)",
            });
        }
        this.headers = header_row;
        Ok(this)
    }

    /// Returns the parsed header column names.
    #[inline]
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Looks up the zero-based column index for `name`.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }

    /// Looks up a required column index for `name`, returning `ParseError` if absent.
    pub fn require_column(&self, name: &str) -> Result<usize> {
        self.column_index(name)
            .ok_or_else(|| DepositbetaError::ParseError {
                line: 1,
                column: name.to_string(),
                detail: format!("missing required column `{name}`"),
            })
    }

    /// Returns the 1-based source line number of the most recently read record.
    #[inline]
    pub const fn current_line(&self) -> usize {
        self.line_number
    }

    /// Reads the next CSV data record into `out_fields`, verifying column count against `headers`.
    /// Returns `Ok(true)` if a row was read, or `Ok(false)` at EOF.
    pub fn next_record(&mut self, out_fields: &mut Vec<String>) -> Result<bool> {
        let got = self.read_raw_record(out_fields, false)?;
        if !got {
            return Ok(false);
        }
        let expected = self.headers.len();
        if out_fields.len() != expected {
            return Err(DepositbetaError::ParseError {
                line: self.line_number,
                column: format!("{}", out_fields.len()),
                detail: format!("expected {expected} columns, found {}", out_fields.len()),
            });
        }
        Ok(true)
    }

    fn read_raw_record(&mut self, out_fields: &mut Vec<String>, strip_bom: bool) -> Result<bool> {
        if self.eof {
            out_fields.clear();
            return Ok(false);
        }

        let mut field_count = 0usize;
        let push_reused = |dst: &mut Vec<String>, idx: &mut usize, val: &str| {
            if *idx < dst.len() {
                dst[*idx].clear();
                dst[*idx].push_str(val);
            } else {
                dst.push(val.to_string());
            }
            *idx += 1;
        };

        let mut field = String::new();
        let mut in_quotes = false;
        let mut field_started = false;
        let mut first_line_of_record = true;
        let mut record_start_line = self.line_number + 1;

        loop {
            self.line_buf.clear();
            let bytes = self.reader.read_line(&mut self.line_buf)?;
            if bytes == 0 {
                self.eof = true;
                if in_quotes {
                    out_fields.clear();
                    return Err(DepositbetaError::ParseError {
                        line: self.line_number,
                        column: format!("{field_count}"),
                        detail: "unterminated quoted CSV field".to_string(),
                    });
                }
                if field_started || field_count > 0 {
                    push_reused(out_fields, &mut field_count, &field);
                    out_fields.truncate(field_count);
                    if out_fields.len() == 1 && out_fields[0].is_empty() {
                        out_fields.clear();
                        return Ok(false);
                    }
                    self.line_number = record_start_line;
                    return Ok(true);
                }
                out_fields.clear();
                return Ok(false);
            }

            self.line_number += 1;
            if first_line_of_record {
                record_start_line = self.line_number;
            }

            let mut slice: &str = &self.line_buf;
            if strip_bom && self.line_number == 1 {
                if let Some(stripped) = slice.strip_prefix('\u{feff}') {
                    slice = stripped;
                }
            }

            // Skip blank unquoted lines cleanly.
            if !in_quotes
                && field_count == 0
                && !field_started
                && (slice == "\n" || slice == "\r\n" || slice == "\r")
            {
                first_line_of_record = true;
                continue;
            }
            first_line_of_record = false;

            // Zero-allocation fast path for unquoted single-line CSV records.
            if !in_quotes && field_count == 0 && !field_started && !slice.contains('"') {
                let trimmed = slice
                    .strip_suffix("\r\n")
                    .or_else(|| slice.strip_suffix('\n'))
                    .or_else(|| slice.strip_suffix('\r'))
                    .unwrap_or(slice);
                for part in trimmed.split(',') {
                    push_reused(out_fields, &mut field_count, part);
                }
                out_fields.truncate(field_count);
                return Ok(true);
            }

            let mut chars = slice.chars().peekable();
            while let Some(ch) = chars.next() {
                if in_quotes {
                    if ch == '"' {
                        if chars.peek() == Some(&'"') {
                            let _ = chars.next();
                            field.push('"');
                        } else {
                            in_quotes = false;
                        }
                    } else {
                        field.push(ch);
                    }
                } else {
                    match ch {
                        '"' if !field_started => {
                            in_quotes = true;
                            field_started = true;
                        }
                        ',' => {
                            push_reused(out_fields, &mut field_count, &field);
                            field.clear();
                            field_started = false;
                        }
                        '\r' => {
                            if chars.peek() == Some(&'\n') {
                                let _ = chars.next();
                            }
                            push_reused(out_fields, &mut field_count, &field);
                            out_fields.truncate(field_count);
                            let saved_end = self.line_number;
                            self.line_number = record_start_line.max(saved_end);
                            return Ok(true);
                        }
                        '\n' => {
                            push_reused(out_fields, &mut field_count, &field);
                            out_fields.truncate(field_count);
                            let saved_end = self.line_number;
                            self.line_number = record_start_line.max(saved_end);
                            return Ok(true);
                        }
                        other => {
                            field.push(other);
                            field_started = true;
                        }
                    }
                }
            }

            if !in_quotes {
                push_reused(out_fields, &mut field_count, &field);
                out_fields.truncate(field_count);
                return Ok(true);
            }
        }
    }
}

/// Raw FDIC Call Report bank–quarter record matching `fdic_call_reports_real.csv`.
#[derive(Debug, Clone)]
pub struct CallReportRow {
    /// Federal Reserve RSSD bank identifier (`idrssd`).
    pub idrssd: u64,
    /// Reporting quarter-end date (`YYYY-MM-DD`).
    pub report_date: String,
    /// FDIC certificate number (optional).
    pub fdic_cert: Option<u64>,
    /// Legal bank name.
    pub bank_name: String,
    /// Two-letter US headquarters state code.
    pub state: String,
    /// Total book assets (thousands USD).
    pub total_assets: f64,
    /// Total deposits (thousands USD).
    pub total_deposits: f64,
    /// Total GAAP book equity (thousands USD).
    pub total_equity: f64,
    /// Net loans and leases (thousands USD).
    pub total_loans_net: Option<f64>,
    /// Tier 1 capital (thousands USD).
    pub tier1_capital: Option<f64>,
    /// Tier 1 leverage ratio in percentage points.
    pub tier1_leverage_ratio_pct: Option<f64>,
    /// Calendar year-to-date net income (thousands USD).
    pub net_income_ytd: Option<f64>,
    /// Calendar year-to-date total interest income (thousands USD).
    pub interest_income_ytd: Option<f64>,
    /// Calendar year-to-date total interest expense (thousands USD).
    pub interest_expense_ytd: Option<f64>,
}

/// Raw FDIC Summary of Deposits county/state market structure row matching `fdic_sod_hhi_real.csv`.
#[derive(Debug, Clone)]
pub struct SodMarketRow {
    /// Geographic level (`"county"` or `"state"`).
    pub geo_level: String,
    /// SOD survey year (June 30).
    pub year: u32,
    /// Two-letter US state code.
    pub state: String,
    /// Five-digit county FIPS code (empty for state-level rows).
    pub county_fips: String,
    /// County name.
    pub county_name: String,
    /// Number of physical branches in the market.
    pub branches: u64,
    /// Aggregate market deposits (thousands USD).
    pub total_deposits_thousands_usd: f64,
    /// Number of distinct depository institutions in the market.
    pub n_institutions: u64,
    /// Herfindahl–Hirschman Index on the DOJ `[0, 10000]` scale.
    pub hhi_doj: f64,
}

/// Collateralized and overnight wholesale funding record matching `bank_wholesale_funding_real.csv`.
#[derive(Debug, Clone)]
pub struct WholesaleFundingRow {
    /// Federal Reserve RSSD bank identifier (`idrssd`).
    pub idrssd: u64,
    /// Reporting quarter-end date (`YYYY-MM-DD`).
    pub report_date: String,
    /// Federal funds purchased (thousands USD).
    pub fed_funds_purchased_thousands: f64,
    /// Securities sold under agreements to repurchase (thousands USD).
    pub repo_borrowings_thousands: f64,
    /// Federal Home Loan Bank (FHLB) advances (thousands USD).
    pub fhlb_advances_thousands: f64,
}

/// Minimal zero-dependency JSON value AST for deterministic CLI and benchmark reporting.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Finite IEEE-754 floating-point number (`NaN`/`Inf` serialize as `null`).
    Float(f64),
    /// UTF-8 JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Key-ordered JSON object preserving insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Serializes this value into a compact single-line JSON string.
    pub fn to_json_compact(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    /// Serializes this value into a human-readable pretty-printed JSON string.
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        self.write_pretty(&mut out, 0);
        out
    }

    fn write_escaped(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let code = c as u32;
                    out.push_str(&format!("\\u{code:04x}"));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(i) => out.push_str(&i.to_string()),
            Self::Float(v) => {
                if v.is_finite() {
                    if *v == 0.0 {
                        out.push_str("0.0");
                    } else {
                        // Exact Ryū shortest lossless IEEE-754 f64 representation.
                        out.push_str(&format!("{v:?}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => Self::write_escaped(out, s),
            Self::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    Self::write_escaped(out, k);
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
        }
    }

    fn write_pretty(&self, out: &mut String, indent: usize) {
        match self {
            Self::Array(items) if !items.is_empty() => {
                out.push_str("[\n");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    item.write_pretty(out, indent + 2);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push(']');
            }
            Self::Object(entries) if !entries.is_empty() => {
                out.push_str("{\n");
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(",\n");
                    }
                    for _ in 0..(indent + 2) {
                        out.push(' ');
                    }
                    Self::write_escaped(out, k);
                    out.push_str(": ");
                    v.write_pretty(out, indent + 2);
                }
                out.push('\n');
                for _ in 0..indent {
                    out.push(' ');
                }
                out.push('}');
            }
            _ => self.write_compact(out),
        }
    }
}

/// Parses an RFC-4180 CSV file from disk into a [`CsvTable`] via [`StreamingCsvReader`].
pub fn read_csv_file(path: &Path) -> Result<CsvTable> {
    let mut reader = StreamingCsvReader::open(path)?;
    let headers = reader.headers().to_vec();
    let mut rows = Vec::new();
    let mut record = Vec::with_capacity(headers.len());
    while reader.next_record(&mut record)? {
        rows.push(record.clone());
    }
    Ok(CsvTable { headers, rows })
}

/// Parses an RFC-4180 CSV string slice into a [`CsvTable`].
///
/// Supports UTF-8 BOM stripping, `\r\n` and `\n` line endings, quoted fields with
/// embedded commas/newlines, and escaped double quotes (`""`).
pub fn parse_csv_str(content: &str) -> Result<CsvTable> {
    let cursor = Cursor::new(content.as_bytes());
    let mut reader = StreamingCsvReader::from_buf_read(cursor)?;
    let headers = reader.headers().to_vec();
    let mut rows = Vec::new();
    let mut record = Vec::with_capacity(headers.len());
    while reader.next_record(&mut record)? {
        rows.push(record.clone());
    }
    Ok(CsvTable { headers, rows })
}

fn write_csv_field<W: Write>(writer: &mut W, value: &str) -> std::io::Result<()> {
    let needs_quotes =
        value.contains(',') || value.contains('"') || value.contains('\n') || value.contains('\r');
    if !needs_quotes {
        writer.write_all(value.as_bytes())
    } else {
        writer.write_all(b"\"")?;
        for ch in value.chars() {
            if ch == '"' {
                writer.write_all(b"\"\"")?;
            } else {
                let mut buf = [0u8; 4];
                writer.write_all(ch.encode_utf8(&mut buf).as_bytes())?;
            }
        }
        writer.write_all(b"\"")
    }
}

/// Writes a [`CsvTable`] to disk in RFC-4180 format.
pub fn write_csv_file(path: &Path, table: &CsvTable) -> Result<()> {
    if table.headers.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::write_csv_file",
        });
    }
    let file = File::create(path)?;
    let mut writer = BufWriter::new(file);

    for (i, h) in table.headers.iter().enumerate() {
        if i > 0 {
            writer.write_all(b",")?;
        }
        write_csv_field(&mut writer, h)?;
    }
    writer.write_all(b"\n")?;

    let expected = table.headers.len();
    for row in &table.rows {
        if row.len() != expected {
            return Err(DepositbetaError::DimensionMismatch {
                expected,
                actual: row.len(),
                context: "io::write_csv_file",
            });
        }
        for (i, cell) in row.iter().enumerate() {
            if i > 0 {
                writer.write_all(b",")?;
            }
            write_csv_field(&mut writer, cell)?;
        }
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    Ok(())
}

/// Parses a required `u64` cell (tolerating exact integer float strings such as `"58312.0"`
/// within the exact IEEE-754 integer range `[0, 2^53]`).
pub fn parse_req_u64(raw: &str, line: usize, col: &str) -> Result<u64> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    let trimmed = raw.trim();
    if let Ok(v) = trimmed.parse::<u64>() {
        return Ok(v);
    }
    if let Ok(fv) = trimmed.parse::<f64>() {
        if fv.is_finite()
            && (0.0..=MAX_EXACT_F64_INT).contains(&fv)
            && (fv - fv.trunc()).abs() == 0.0
        {
            return Ok(fv as u64);
        }
    }
    Err(DepositbetaError::ParseError {
        line,
        column: col.to_string(),
        detail: format!("failed to parse u64 from `{raw}`"),
    })
}

/// Parses an optional `u64` cell (empty string yields `Ok(None)`).
pub fn parse_opt_u64(raw: &str, line: usize, col: &str) -> Result<Option<u64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    parse_req_u64(trimmed, line, col).map(Some)
}

/// Parses a required `i64` cell (tolerating exact integer float strings within `[-2^53, 2^53]`).
pub fn parse_req_i64(raw: &str, line: usize, col: &str) -> Result<i64> {
    const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    let trimmed = raw.trim();
    if let Ok(v) = trimmed.parse::<i64>() {
        return Ok(v);
    }
    if let Ok(fv) = trimmed.parse::<f64>() {
        if fv.is_finite() && fv.abs() <= MAX_EXACT_F64_INT && (fv - fv.trunc()).abs() == 0.0 {
            return Ok(fv as i64);
        }
    }
    Err(DepositbetaError::ParseError {
        line,
        column: col.to_string(),
        detail: format!("failed to parse i64 from `{raw}`"),
    })
}

/// Parses a required finite `f64` cell.
pub fn parse_req_f64(raw: &str, line: usize, col: &str) -> Result<f64> {
    let trimmed = raw.trim();
    let v = trimmed
        .parse::<f64>()
        .map_err(|_| DepositbetaError::ParseError {
            line,
            column: col.to_string(),
            detail: format!("failed to parse f64 from `{raw}`"),
        })?;
    if !v.is_finite() {
        return Err(DepositbetaError::ParseError {
            line,
            column: col.to_string(),
            detail: format!("non-finite float `{raw}`"),
        });
    }
    Ok(v)
}

/// Parses an optional finite `f64` cell (empty string yields `Ok(None)`).
pub fn parse_opt_f64(raw: &str, line: usize, col: &str) -> Result<Option<f64>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    parse_req_f64(trimmed, line, col).map(Some)
}

/// Streams FDIC Call Report records from a CSV file matching `fdic_call_reports_real.csv`.
pub fn load_call_reports_csv(path: &Path) -> Result<Vec<CallReportRow>> {
    let mut reader = StreamingCsvReader::open(path)?;
    let idx_idrssd = reader.require_column("idrssd")?;
    let idx_date = reader.require_column("report_date")?;
    let idx_cert = reader.column_index("fdic_cert");
    let idx_name = reader.require_column("bank_name")?;
    let idx_state = reader.require_column("state")?;
    let idx_assets = reader.require_column("total_assets")?;
    let idx_deposits = reader.require_column("total_deposits")?;
    let idx_equity = reader.require_column("total_equity")?;
    let idx_loans = reader.column_index("total_loans_net");
    let idx_t1_cap = reader.column_index("tier1_capital");
    let idx_t1_lev = reader.column_index("tier1_leverage_ratio_pct");
    let idx_net_inc = reader.column_index("net_income");
    let idx_int_inc = reader.column_index("interest_income");
    let idx_int_exp = reader.column_index("interest_expense");

    let mut out = Vec::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        let line = reader.current_line();
        let idrssd = parse_req_u64(&row[idx_idrssd], line, "idrssd")?;
        let report_date = row[idx_date].trim().to_string();
        let fdic_cert = match idx_cert {
            Some(c) => parse_opt_u64(&row[c], line, "fdic_cert")?,
            None => None,
        };
        let bank_name = row[idx_name].trim().to_string();
        let state = row[idx_state].trim().to_string();
        let total_assets = parse_req_f64(&row[idx_assets], line, "total_assets")?;
        let total_deposits = parse_req_f64(&row[idx_deposits], line, "total_deposits")?;
        let total_equity = parse_req_f64(&row[idx_equity], line, "total_equity")?;
        let total_loans_net = match idx_loans {
            Some(c) => parse_opt_f64(&row[c], line, "total_loans_net")?,
            None => None,
        };
        let tier1_capital = match idx_t1_cap {
            Some(c) => parse_opt_f64(&row[c], line, "tier1_capital")?,
            None => None,
        };
        let tier1_leverage_ratio_pct = match idx_t1_lev {
            Some(c) => parse_opt_f64(&row[c], line, "tier1_leverage_ratio_pct")?,
            None => None,
        };
        let net_income_ytd = match idx_net_inc {
            Some(c) => parse_opt_f64(&row[c], line, "net_income")?,
            None => None,
        };
        let interest_income_ytd = match idx_int_inc {
            Some(c) => parse_opt_f64(&row[c], line, "interest_income")?,
            None => None,
        };
        let interest_expense_ytd = match idx_int_exp {
            Some(c) => parse_opt_f64(&row[c], line, "interest_expense")?,
            None => None,
        };

        out.push(CallReportRow {
            idrssd,
            report_date,
            fdic_cert,
            bank_name,
            state,
            total_assets,
            total_deposits,
            total_equity,
            total_loans_net,
            tier1_capital,
            tier1_leverage_ratio_pct,
            net_income_ytd,
            interest_income_ytd,
            interest_expense_ytd,
        });
    }

    Ok(out)
}

/// Streams FDIC Summary of Deposits market structure rows from `fdic_sod_hhi_real.csv`.
///
/// Rows with zero market deposits and an empty `hhi` cell (undefined $0/0$ concentration,
/// such as empty rural counties) are cleanly skipped.
pub fn load_sod_hhi_csv(path: &Path) -> Result<Vec<SodMarketRow>> {
    let mut reader = StreamingCsvReader::open(path)?;
    let idx_geo = reader.require_column("geo_level")?;
    let idx_year = reader.require_column("year")?;
    let idx_state = reader.require_column("state")?;
    let idx_fips = reader.require_column("county_fips")?;
    let idx_cname = reader.require_column("county_name")?;
    let idx_branches = reader.require_column("branches")?;
    let idx_deps = reader.require_column("total_deposits_thousands_usd")?;
    let idx_ninst = reader.require_column("n_institutions")?;
    let idx_hhi = reader.require_column("hhi")?;

    let mut out = Vec::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        let line = reader.current_line();
        let total_deposits_thousands_usd =
            parse_req_f64(&row[idx_deps], line, "total_deposits_thousands_usd")?;
        let raw_hhi = row[idx_hhi].trim();
        if raw_hhi.is_empty() && total_deposits_thousands_usd == 0.0 {
            continue;
        }
        let hhi_doj = parse_req_f64(raw_hhi, line, "hhi")?;
        let year_u64 = parse_req_u64(&row[idx_year], line, "year")?;
        let year = u32::try_from(year_u64).map_err(|_| DepositbetaError::ParseError {
            line,
            column: "year".to_string(),
            detail: format!("year out of u32 range: {year_u64}"),
        })?;
        let branches = parse_req_u64(&row[idx_branches], line, "branches")?;
        let n_institutions = parse_req_u64(&row[idx_ninst], line, "n_institutions")?;

        out.push(SodMarketRow {
            geo_level: row[idx_geo].trim().to_string(),
            year,
            state: row[idx_state].trim().to_string(),
            county_fips: row[idx_fips].trim().to_string(),
            county_name: row[idx_cname].trim().to_string(),
            branches,
            total_deposits_thousands_usd,
            n_institutions,
            hhi_doj,
        });
    }

    Ok(out)
}

/// Streams wholesale funding records from `bank_wholesale_funding_real.csv`.
pub fn load_wholesale_funding_csv(path: &Path) -> Result<Vec<WholesaleFundingRow>> {
    let mut reader = StreamingCsvReader::open(path)?;
    let idx_id = reader.require_column("idrssd")?;
    let idx_date = reader.require_column("report_date")?;
    let idx_ff = reader.require_column("fed_funds_purchased_thousands")?;
    let idx_repo = reader.require_column("repo_borrowings_thousands")?;
    let idx_fhlb = reader.require_column("fhlb_advances_thousands")?;

    let mut out = Vec::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        let line = reader.current_line();
        out.push(WholesaleFundingRow {
            idrssd: parse_req_u64(&row[idx_id], line, "idrssd")?,
            report_date: row[idx_date].trim().to_string(),
            fed_funds_purchased_thousands: parse_req_opt_zero(
                &row[idx_ff],
                line,
                "fed_funds_purchased_thousands",
            )?,
            repo_borrowings_thousands: parse_req_opt_zero(
                &row[idx_repo],
                line,
                "repo_borrowings_thousands",
            )?,
            fhlb_advances_thousands: parse_req_opt_zero(
                &row[idx_fhlb],
                line,
                "fhlb_advances_thousands",
            )?,
        });
    }
    Ok(out)
}

fn parse_req_opt_zero(raw: &str, line: usize, col: &str) -> Result<f64> {
    Ok(parse_opt_f64(raw, line, col)?.unwrap_or(0.0))
}

/// Streams daily US Treasury yield curve rows from `ust_yield_curve_real.csv` and aggregates
/// the requested `tenor` (e.g., `"3M"` or `"2Y"`) into quarterly average decimal yields `(quarter_id, rate_decimal)`.
pub fn load_ust_quarterly_rates_csv(path: &Path, tenor: &str) -> Result<Vec<(i32, f64)>> {
    let mut reader = StreamingCsvReader::open(path)?;
    let idx_date = reader.require_column("date")?;
    let idx_tenor = reader.require_column("tenor")?;
    let idx_yield = reader.require_column("yield_pct")?;

    let mut q_acc: BTreeMap<i32, (NeumaierSum, usize)> = BTreeMap::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        if !row[idx_tenor].trim().eq_ignore_ascii_case(tenor.trim()) {
            continue;
        }
        let line = reader.current_line();
        let (year, q) = parse_calendar_quarter(&row[idx_date])?;
        let Some(y_pct) = parse_opt_f64(&row[idx_yield], line, "yield_pct")? else {
            continue;
        };
        let qid = year * 4 + (i32::from(q) - 1);
        let entry = q_acc.entry(qid).or_insert_with(|| (NeumaierSum::new(), 0));
        entry.0.add(y_pct / 100.0);
        entry.1 += 1;
    }

    if q_acc.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_ust_quarterly_rates_csv (no matching tenor rows)",
        });
    }

    Ok(q_acc
        .into_iter()
        .filter(|(_, (_, cnt))| *cnt > 0)
        .map(|(qid, (sum, cnt))| (qid, sum.total() / (cnt as f64)))
        .collect())
}

/// Streams a regression-ready DSS [`DepositPanel`] from CSV.
///
/// Uses a zero-allocation byte-slice fast path for unquoted CSV lines (eliminating
/// per-field `String` copies across 180,000+ rows) and falls back cleanly to the full
/// RFC-4180 [`StreamingCsvReader`] if any record contains a quote byte (`"`).
///
/// Required columns: `bank_id`, `quarter_id`, `outcome`, `delta_rate`, `bank_hhi`.
/// Optional columns: `weight`, `delta_rate_lag1`..`delta_rate_lagK`, and any control columns
/// prefixed with `ctrl_`.
pub fn load_dss_panel_csv(path: &Path) -> Result<DepositPanel> {
    if let Some(panel) = try_load_dss_panel_unquoted_fast(path)? {
        return Ok(panel);
    }

    let mut reader = StreamingCsvReader::open(path)?;
    let idx_bank = reader.require_column("bank_id")?;
    let idx_qtr = reader.require_column("quarter_id")?;
    let idx_out = reader.require_column("outcome")?;
    let idx_dr = reader.require_column("delta_rate")?;
    let idx_hhi = reader.require_column("bank_hhi")?;
    let idx_w = reader.column_index("weight");

    let mut lag_cols = Vec::new();
    for lag in 1..=16 {
        let cname = format!("delta_rate_lag{lag}");
        if let Some(c) = reader.column_index(&cname) {
            lag_cols.push((cname, c));
        } else {
            break;
        }
    }

    let mut ctrl_cols = Vec::new();
    let mut control_names = Vec::new();
    for (idx, h) in reader.headers().iter().enumerate() {
        if let Some(stripped) = h.strip_prefix("ctrl_") {
            ctrl_cols.push((h.clone(), idx));
            control_names.push(stripped.to_string());
        }
    }

    let mut observations = Vec::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        let line = reader.current_line();
        let bank_id = parse_req_u64(&row[idx_bank], line, "bank_id")?;
        let q_i64 = parse_req_i64(&row[idx_qtr], line, "quarter_id")?;
        let quarter_id = i32::try_from(q_i64).map_err(|_| DepositbetaError::ParseError {
            line,
            column: "quarter_id".to_string(),
            detail: format!("quarter_id {q_i64} out of i32 range"),
        })?;
        let outcome = parse_req_f64(&row[idx_out], line, "outcome")?;
        let delta_rate = parse_req_f64(&row[idx_dr], line, "delta_rate")?;
        let bank_hhi = parse_req_f64(&row[idx_hhi], line, "bank_hhi")?;
        let weight = match idx_w {
            Some(c) => parse_opt_f64(&row[c], line, "weight")?,
            None => None,
        };
        let mut lagged_delta_rates = Vec::with_capacity(lag_cols.len());
        for (cname, c) in &lag_cols {
            lagged_delta_rates.push(parse_req_f64(&row[*c], line, cname)?);
        }
        let mut controls = Vec::with_capacity(ctrl_cols.len());
        for (cname, c) in &ctrl_cols {
            controls.push(parse_req_f64(&row[*c], line, cname)?);
        }

        observations.push(DepositPanelObs {
            bank_id,
            quarter_id,
            outcome,
            delta_rate,
            lagged_delta_rates,
            bank_hhi,
            weight,
            controls,
        });
    }

    if observations.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_dss_panel_csv",
        });
    }

    Ok(DepositPanel {
        observations,
        control_names,
    })
}

fn try_load_dss_panel_unquoted_fast(path: &Path) -> Result<Option<DepositPanel>> {
    use std::thread;

    let raw_bytes = std::fs::read(path)?;
    if raw_bytes.is_empty() {
        return Ok(None);
    }

    let first_nl = raw_bytes
        .iter()
        .position(|&b| b == b'\n')
        .unwrap_or(raw_bytes.len());
    let header_bytes = &raw_bytes[..first_nl];
    if header_bytes.contains(&b'"') {
        return Ok(None);
    }
    let header_str = match std::str::from_utf8(header_bytes) {
        Ok(s) => s.strip_prefix('\u{feff}').unwrap_or(s),
        Err(_) => return Ok(None),
    };
    let header_trimmed = header_str.strip_suffix('\r').unwrap_or(header_str);
    let headers: Vec<String> = header_trimmed.split(',').map(str::to_string).collect();
    let expected_cols = headers.len();
    let col_idx = |name: &str| headers.iter().position(|h| h == name);
    let req_col = |name: &str| {
        col_idx(name).ok_or_else(|| DepositbetaError::ParseError {
            line: 1,
            column: name.to_string(),
            detail: format!("missing required column `{name}`"),
        })
    };

    let idx_bank = req_col("bank_id")?;
    let idx_qtr = req_col("quarter_id")?;
    let idx_out = req_col("outcome")?;
    let idx_dr = req_col("delta_rate")?;
    let idx_hhi = req_col("bank_hhi")?;
    let idx_w = col_idx("weight");

    let mut lag_cols: Vec<(String, usize)> = Vec::new();
    for lag in 1..=16 {
        let cname = format!("delta_rate_lag{lag}");
        if let Some(c) = col_idx(&cname) {
            lag_cols.push((cname, c));
        } else {
            break;
        }
    }
    let mut ctrl_cols: Vec<(String, usize)> = Vec::new();
    let mut control_names = Vec::new();
    for (idx, h) in headers.iter().enumerate() {
        if let Some(stripped) = h.strip_prefix("ctrl_") {
            ctrl_cols.push((h.clone(), idx));
            control_names.push(stripped.to_string());
        }
    }

    let body = if first_nl < raw_bytes.len() {
        &raw_bytes[first_nl + 1..]
    } else {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_dss_panel_csv",
        });
    };
    if body.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_dss_panel_csv",
        });
    }

    // Fast parallel chunk parsing over newline-aligned slices via std::thread::scope.
    // Returns Ok(None) if any quote byte or invalid UTF-8 is encountered (full RFC-4180 fallback).
    let avail = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    let n_threads = if body.len() < 512 * 1024 {
        1
    } else {
        avail.clamp(1, 8)
    };

    let mut boundaries = Vec::with_capacity(n_threads + 1);
    boundaries.push(0usize);
    if n_threads > 1 {
        let approx = body.len() / n_threads;
        for t in 1..n_threads {
            let start = (t * approx).max(*boundaries.last().unwrap_or(&0));
            if start >= body.len() {
                break;
            }
            if let Some(rel) = body[start..].iter().position(|&b| b == b'\n') {
                boundaries.push(start + rel + 1);
            } else {
                break;
            }
        }
    }
    boundaries.push(body.len());

    let lag_ref = lag_cols.as_slice();
    let ctrl_ref = ctrl_cols.as_slice();
    let parse_chunk = |chunk: &[u8]| -> Result<Option<Vec<DepositPanelObs>>> {
        if chunk.contains(&b'"') {
            return Ok(None);
        }
        let text = match std::str::from_utf8(chunk) {
            Ok(s) => s,
            Err(_) => return Ok(None),
        };
        let est = (chunk.len() / 140).max(16);
        let mut local = Vec::with_capacity(est);
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(expected_cols);
        let mut line_num = 1usize;

        for raw_line in text.split('\n') {
            line_num += 1;
            let trimmed = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            if trimmed.is_empty() {
                continue;
            }
            let tb = trimmed.as_bytes();
            spans.clear();
            let mut start = 0usize;
            for (idx, &b) in tb.iter().enumerate() {
                if b == b',' {
                    spans.push((start, idx));
                    start = idx + 1;
                }
            }
            spans.push((start, tb.len()));
            if spans.len() != expected_cols {
                return Err(DepositbetaError::ParseError {
                    line: line_num,
                    column: format!("{}", spans.len()),
                    detail: format!("expected {expected_cols} columns, found {}", spans.len()),
                });
            }
            let cell = |col: usize| -> &str {
                let (a, b) = spans[col];
                &trimmed[a..b]
            };

            let bank_id = parse_req_u64(cell(idx_bank), line_num, "bank_id")?;
            let q_i64 = parse_req_i64(cell(idx_qtr), line_num, "quarter_id")?;
            let quarter_id = i32::try_from(q_i64).map_err(|_| DepositbetaError::ParseError {
                line: line_num,
                column: "quarter_id".to_string(),
                detail: format!("quarter_id {q_i64} out of i32 range"),
            })?;
            let outcome = parse_req_f64(cell(idx_out), line_num, "outcome")?;
            let delta_rate = parse_req_f64(cell(idx_dr), line_num, "delta_rate")?;
            let bank_hhi = parse_req_f64(cell(idx_hhi), line_num, "bank_hhi")?;
            let weight = match idx_w {
                Some(c) => parse_opt_f64(cell(c), line_num, "weight")?,
                None => None,
            };
            let mut lagged_delta_rates = Vec::with_capacity(lag_ref.len());
            for (cname, c) in lag_ref {
                lagged_delta_rates.push(parse_req_f64(cell(*c), line_num, cname)?);
            }
            let mut controls = Vec::with_capacity(ctrl_ref.len());
            for (cname, c) in ctrl_ref {
                controls.push(parse_req_f64(cell(*c), line_num, cname)?);
            }

            local.push(DepositPanelObs {
                bank_id,
                quarter_id,
                outcome,
                delta_rate,
                lagged_delta_rates,
                bank_hhi,
                weight,
                controls,
            });
        }
        Ok(Some(local))
    };

    let n_chunks = boundaries.len() - 1;
    let observations = if n_chunks <= 1 {
        let Some(obs) = parse_chunk(body)? else {
            return Ok(None);
        };
        obs
    } else {
        let mut results: Vec<Option<Result<Option<Vec<DepositPanelObs>>>>> =
            (0..n_chunks).map(|_| None).collect();
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(n_chunks);
            for (c_idx, slot) in results.iter_mut().enumerate() {
                let slice = &body[boundaries[c_idx]..boundaries[c_idx + 1]];
                handles.push(scope.spawn(move || {
                    *slot = Some(parse_chunk(slice));
                }));
            }
            for h in handles {
                let _ = h.join();
            }
        });
        let mut total_len = 0usize;
        let mut parts = Vec::with_capacity(n_chunks);
        for slot in results.into_iter().flatten() {
            let Some(part) = slot? else {
                return Ok(None);
            };
            total_len += part.len();
            parts.push(part);
        }
        let mut merged = Vec::with_capacity(total_len);
        for mut part in parts {
            merged.append(&mut part);
        }
        merged
    };

    if observations.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_dss_panel_csv",
        });
    }

    Ok(Some(DepositPanel {
        observations,
        control_names,
    }))
}

/// Writes a DSS [`DepositPanel`] to a clean RFC-4180 CSV file for cross-language parity benchmarks.
pub fn write_dss_panel_csv(path: &Path, panel: &DepositPanel) -> Result<()> {
    if panel.observations.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::write_dss_panel_csv",
        });
    }
    let n_lags = panel.observations[0].lagged_delta_rates.len();
    let n_ctrls = panel.observations[0].controls.len();
    let has_w = panel.observations.iter().any(|o| o.weight.is_some());

    let mut headers = vec![
        "bank_id".to_string(),
        "quarter_id".to_string(),
        "outcome".to_string(),
        "delta_rate".to_string(),
        "bank_hhi".to_string(),
    ];
    if has_w {
        headers.push("weight".to_string());
    }
    for lag in 1..=n_lags {
        headers.push(format!("delta_rate_lag{lag}"));
    }
    for c in 0..n_ctrls {
        let label = panel
            .control_names
            .get(c)
            .cloned()
            .unwrap_or_else(|| format!("c{c}"));
        headers.push(format!("ctrl_{label}"));
    }

    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    writeln!(writer, "{}", headers.join(","))?;

    for obs in &panel.observations {
        write!(
            writer,
            "{},{},{:?},{:?},{:?}",
            obs.bank_id, obs.quarter_id, obs.outcome, obs.delta_rate, obs.bank_hhi
        )?;
        if has_w {
            match obs.weight {
                Some(w) => write!(writer, ",{w:?}")?,
                None => write!(writer, ",")?,
            }
        }
        for &lr in obs.lagged_delta_rates.iter().take(n_lags) {
            write!(writer, ",{lr:?}")?;
        }
        for &cv in obs.controls.iter().take(n_ctrls) {
            write!(writer, ",{cv:?}")?;
        }
        writeln!(writer)?;
    }
    writer.flush()?;
    Ok(())
}

/// Writes a cross-section of JMPS [`BankBalanceSheet`] records to flat CSV for external parity verification.
pub fn write_jmps_banks_csv(path: &Path, banks: &[BankBalanceSheet]) -> Result<()> {
    if banks.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::write_jmps_banks_csv",
        });
    }
    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);
    writeln!(
        w,
        "bank_id,bank_name,cash_and_reserves,insured_deposits,uninsured_deposits,secured_wholesale,unsecured_other_liabilities,book_equity,aoci_opt_out,deposit_beta,htm_book,htm_dur,htm_conv,afs_book,afs_dur,afs_conv,loan_book,loan_dur,loan_conv,other_book"
    )?;

    for b in banks {
        let aggregate_group = |pred: fn(AssetClass) -> bool| -> (f64, f64, f64) {
            let mut bv = NeumaierSum::new();
            let mut bd = NeumaierSum::new();
            let mut bc = NeumaierSum::new();
            for bucket in &b.asset_buckets {
                if pred(bucket.asset_class) {
                    bv.add(bucket.book_value);
                    bd.add(bucket.book_value * bucket.modified_duration);
                    bc.add(bucket.book_value * bucket.convexity);
                }
            }
            let tot = bv.total();
            if tot > 0.0 {
                (tot, bd.total() / tot, bc.total() / tot)
            } else {
                (0.0, 0.0, 0.0)
            }
        };

        let (htm_b, htm_d, htm_c) = aggregate_group(AssetClass::is_htm);
        let (afs_b, afs_d, afs_c) = aggregate_group(AssetClass::is_afs);
        let (ln_b, ln_d, ln_c) = aggregate_group(AssetClass::is_loan);
        let (oth_b, _, _) = aggregate_group(|ac| {
            !ac.is_htm() && !ac.is_afs() && !ac.is_loan() && ac != AssetClass::Cash
        });
        let opt_out = if b.aoci_regime == AociRegime::OptOut {
            1
        } else {
            0
        };
        let dbeta = b.deposit_beta.unwrap_or(0.35);

        write!(w, "{},", b.bank_id)?;
        write_csv_field(&mut w, &b.bank_name)?;
        writeln!(
            w,
            ",{:?},{:?},{:?},{:?},{:?},{:?},{},{:?},{:?},{:?},{:?},{:?},{:?},{:?},{:?},{:?},{:?},{:?}",
            b.cash_and_reserves,
            b.insured_deposits,
            b.uninsured_deposits,
            b.secured_wholesale,
            b.unsecured_other_liabilities,
            b.book_equity,
            opt_out,
            dbeta,
            htm_b,
            htm_d,
            htm_c,
            afs_b,
            afs_d,
            afs_c,
            ln_b,
            ln_d,
            ln_c,
            oth_b
        )?;
    }
    w.flush()?;
    Ok(())
}

/// Loads JMPS [`BankBalanceSheet`] records from a flat CSV file formatted by [`write_jmps_banks_csv`].
pub fn load_jmps_banks_csv(path: &Path) -> Result<Vec<BankBalanceSheet>> {
    let mut reader = StreamingCsvReader::open(path)?;
    let idx_id = reader.require_column("bank_id")?;
    let idx_name = reader.column_index("bank_name");
    let idx_cash = reader.require_column("cash_and_reserves")?;
    let idx_ins = reader.require_column("insured_deposits")?;
    let idx_unins = reader.require_column("uninsured_deposits")?;
    let idx_secw = reader.require_column("secured_wholesale")?;
    let idx_unsecw = reader.require_column("unsecured_other_liabilities")?;
    let idx_eq = reader.require_column("book_equity")?;
    let idx_opt = reader.column_index("aoci_opt_out");
    let idx_beta = reader.column_index("deposit_beta");

    let idx_hb = reader.require_column("htm_book")?;
    let idx_hd = reader.require_column("htm_dur")?;
    let idx_hc = reader.require_column("htm_conv")?;
    let idx_ab = reader.require_column("afs_book")?;
    let idx_ad = reader.require_column("afs_dur")?;
    let idx_ac = reader.require_column("afs_conv")?;
    let idx_lb = reader.require_column("loan_book")?;
    let idx_ld = reader.require_column("loan_dur")?;
    let idx_lc = reader.require_column("loan_conv")?;
    let idx_ob = reader.column_index("other_book");

    let mut banks = Vec::new();
    let mut row = Vec::with_capacity(reader.headers().len());
    while reader.next_record(&mut row)? {
        let line = reader.current_line();
        let bank_id = parse_req_u64(&row[idx_id], line, "bank_id")?;
        let bank_name = idx_name
            .map(|c| row[c].trim().to_string())
            .unwrap_or_else(|| format!("BANK_{bank_id}"));
        let cash_and_reserves = parse_req_f64(&row[idx_cash], line, "cash_and_reserves")?;
        let insured_deposits = parse_req_f64(&row[idx_ins], line, "insured_deposits")?;
        let uninsured_deposits = parse_req_f64(&row[idx_unins], line, "uninsured_deposits")?;
        let secured_wholesale = parse_req_f64(&row[idx_secw], line, "secured_wholesale")?;
        let unsecured_other_liabilities =
            parse_req_f64(&row[idx_unsecw], line, "unsecured_other_liabilities")?;
        let book_equity = parse_req_f64(&row[idx_eq], line, "book_equity")?;
        let aoci_regime = match idx_opt {
            Some(c) => {
                if parse_req_i64(&row[c], line, "aoci_opt_out")? != 0 {
                    AociRegime::OptOut
                } else {
                    AociRegime::IncludedInCapital
                }
            }
            None => AociRegime::OptOut,
        };
        let deposit_beta = match idx_beta {
            Some(c) => parse_opt_f64(&row[c], line, "deposit_beta")?,
            None => None,
        };

        let htm_b = parse_req_f64(&row[idx_hb], line, "htm_book")?;
        let htm_d = parse_req_f64(&row[idx_hd], line, "htm_dur")?;
        let htm_c = parse_req_f64(&row[idx_hc], line, "htm_conv")?;
        let afs_b = parse_req_f64(&row[idx_ab], line, "afs_book")?;
        let afs_d = parse_req_f64(&row[idx_ad], line, "afs_dur")?;
        let afs_c = parse_req_f64(&row[idx_ac], line, "afs_conv")?;
        let ln_b = parse_req_f64(&row[idx_lb], line, "loan_book")?;
        let ln_d = parse_req_f64(&row[idx_ld], line, "loan_dur")?;
        let ln_c = parse_req_f64(&row[idx_lc], line, "loan_conv")?;
        let oth_b = match idx_ob {
            Some(c) => parse_opt_f64(&row[c], line, "other_book")?.unwrap_or(0.0),
            None => 0.0,
        };

        let asset_buckets = vec![
            AssetBucket {
                asset_class: AssetClass::HtmTreasury,
                book_value: htm_b,
                modified_duration: htm_d,
                convexity: htm_c,
                maturity_years: (htm_d * 1.15).max(0.0),
                baseline_yield: 0.02,
            },
            AssetBucket {
                asset_class: AssetClass::AfsTreasury,
                book_value: afs_b,
                modified_duration: afs_d,
                convexity: afs_c,
                maturity_years: (afs_d * 1.15).max(0.0),
                baseline_yield: 0.02,
            },
            AssetBucket {
                asset_class: AssetClass::RealEstateLoans,
                book_value: ln_b,
                modified_duration: ln_d,
                convexity: ln_c,
                maturity_years: (ln_d * 1.20).max(0.0),
                baseline_yield: 0.038,
            },
            AssetBucket {
                asset_class: AssetClass::OtherAssets,
                book_value: oth_b,
                modified_duration: 0.0,
                convexity: 0.0,
                maturity_years: 0.0,
                baseline_yield: 0.0,
            },
        ];

        banks.push(BankBalanceSheet {
            bank_id,
            bank_name,
            cash_and_reserves,
            asset_buckets,
            insured_deposits,
            uninsured_deposits,
            secured_wholesale,
            unsecured_other_liabilities,
            book_equity,
            cet1_capital: Some(book_equity * 0.95),
            aoci_regime,
            deposit_beta,
        });
    }

    if banks.is_empty() {
        return Err(DepositbetaError::EmptyInput {
            context: "io::load_jmps_banks_csv",
        });
    }
    Ok(banks)
}

/// Converts a `YYYY-MM-DD` date string into a `(year, quarter)` calendar tuple (`quarter` in `1..=4`).
pub fn parse_calendar_quarter(date_str: &str) -> Result<(i32, u8)> {
    let trimmed = date_str.trim();
    let mut parts = trimmed.split('-');
    let year_s = parts.next().ok_or_else(|| DepositbetaError::ParseError {
        line: 0,
        column: "report_date".to_string(),
        detail: format!("invalid date `{date_str}`: expected YYYY-MM-DD"),
    })?;
    let month_s = parts.next().ok_or_else(|| DepositbetaError::ParseError {
        line: 0,
        column: "report_date".to_string(),
        detail: format!("invalid date `{date_str}`: missing month"),
    })?;
    let day_s = parts.next().ok_or_else(|| DepositbetaError::ParseError {
        line: 0,
        column: "report_date".to_string(),
        detail: format!("invalid date `{date_str}`: missing day"),
    })?;
    if parts.next().is_some() {
        return Err(DepositbetaError::ParseError {
            line: 0,
            column: "report_date".to_string(),
            detail: format!("invalid date `{date_str}`: extra segments"),
        });
    }

    let year = year_s
        .parse::<i32>()
        .map_err(|_| DepositbetaError::ParseError {
            line: 0,
            column: "report_date".to_string(),
            detail: format!("invalid year in `{date_str}`"),
        })?;
    let month = month_s
        .parse::<u8>()
        .map_err(|_| DepositbetaError::ParseError {
            line: 0,
            column: "report_date".to_string(),
            detail: format!("invalid month in `{date_str}`"),
        })?;
    let day = day_s
        .parse::<u8>()
        .map_err(|_| DepositbetaError::ParseError {
            line: 0,
            column: "report_date".to_string(),
            detail: format!("invalid day in `{date_str}`"),
        })?;

    if !(1..=9999).contains(&year) || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return Err(DepositbetaError::ParseError {
            line: 0,
            column: "report_date".to_string(),
            detail: format!("out-of-range year/month/day in `{date_str}`"),
        });
    }
    let quarter = ((month - 1) / 3) + 1;
    Ok((year, quarter))
}
