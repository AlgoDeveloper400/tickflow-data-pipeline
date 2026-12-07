// Generic CSV/Parquet output writing.
//
// The Python engine gets this for free from pandas (DataFrame.to_csv /
// to_parquet). C++ has no equivalent built in, so this is the low-level
// primitive every future output module (trade logs, summaries, metrics,
// rolling-window results, ...) builds on: fill in a Table, hand it to
// write_csv() or write_parquet().
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <variant>
#include <vector>

namespace core::data {

enum class ColumnType { BigInt, Double, Varchar };

struct ColumnDef {
    std::string name;
    ColumnType type;
};

// One cell's value. std::monostate represents SQL NULL.
using Cell = std::variant<std::monostate, int64_t, double, std::string>;

// A minimal in-memory table: schema + row-major cell values.
struct Table {
    std::vector<ColumnDef> columns;
    std::vector<std::vector<Cell>> rows;

    // Appends one row. Throws std::runtime_error if row.size() doesn't
    // match columns.size() — catches column/row mismatches immediately
    // rather than producing a malformed file later.
    void add_row(std::vector<Cell> row);
};

// Writes a header row plus one row per Table row, RFC-4180-style quoting
// (fields containing a comma/quote/newline are quoted, quotes doubled).
// Creates parent directories if needed. Throws std::runtime_error on failure.
void write_csv(const Table& table, const std::filesystem::path& path);

// Writes a Parquet file via DuckDB (CREATE TABLE + Appender + COPY, all in a
// private in-memory DuckDB instance — doesn't touch any other module's
// connections). Creates parent directories if needed. Throws
// std::runtime_error on failure.
void write_parquet(const Table& table, const std::filesystem::path& path);

}  // namespace core::data
