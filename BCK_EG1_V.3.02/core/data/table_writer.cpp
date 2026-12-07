#include "core/data/table_writer.h"

#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "duckdb.hpp"

namespace core::data {

void Table::add_row(std::vector<Cell> row) {
    if (row.size() != columns.size()) {
        throw std::runtime_error("Table::add_row: row has " + std::to_string(row.size()) +
                                  " cells, expected " + std::to_string(columns.size()));
    }
    rows.push_back(std::move(row));
}

namespace {

std::string csv_escape(const std::string& value) {
    const bool needs_quotes = value.find_first_of(",\"\n\r") != std::string::npos;
    if (!needs_quotes) {
        return value;
    }
    std::string out = "\"";
    for (char c : value) {
        if (c == '"') out += "\"\"";
        else out += c;
    }
    out += "\"";
    return out;
}

std::string cell_to_csv(const Cell& cell) {
    return std::visit(
        [](auto&& v) -> std::string {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::monostate>) {
                return "";
            } else if constexpr (std::is_same_v<T, std::string>) {
                return csv_escape(v);
            } else if constexpr (std::is_same_v<T, double>) {
                // std::format's default float formatting is the shortest
                // representation that round-trips exactly back to the same
                // double — unlike std::to_string, which truncates to 6
                // decimal places and can silently lose precision.
                return std::format("{}", v);
            } else {
                return std::to_string(v);  // int64_t: exact by construction
            }
        },
        cell);
}

const char* sql_type_name(ColumnType type) {
    switch (type) {
        case ColumnType::BigInt: return "BIGINT";
        case ColumnType::Double: return "DOUBLE";
        case ColumnType::Varchar: return "VARCHAR";
    }
    throw std::runtime_error("Unknown ColumnType");
}

void ensure_parent_dir(const std::filesystem::path& path) {
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
}

}  // namespace

void write_csv(const Table& table, const std::filesystem::path& path) {
    ensure_parent_dir(path);

    std::ofstream out(path, std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Failed to open for writing: " + path.string());
    }

    for (size_t i = 0; i < table.columns.size(); ++i) {
        if (i > 0) out << ",";
        out << csv_escape(table.columns[i].name);
    }
    out << "\r\n";

    for (const auto& row : table.rows) {
        for (size_t i = 0; i < row.size(); ++i) {
            if (i > 0) out << ",";
            out << cell_to_csv(row[i]);
        }
        out << "\r\n";
    }

    if (!out) {
        throw std::runtime_error("Failed while writing: " + path.string());
    }
}

void write_parquet(const Table& table, const std::filesystem::path& path) {
    ensure_parent_dir(path);

    // A private in-memory DuckDB instance for this write only — no shared
    // state with core::data's read-side connections.
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);

    std::ostringstream create_sql;
    create_sql << "CREATE TABLE out_table (";
    for (size_t i = 0; i < table.columns.size(); ++i) {
        if (i > 0) create_sql << ", ";
        create_sql << "\"" << table.columns[i].name << "\" " << sql_type_name(table.columns[i].type);
    }
    create_sql << ")";

    auto create_result = con.Query(create_sql.str());
    if (create_result->HasError()) {
        throw std::runtime_error("write_parquet: CREATE TABLE failed: " + create_result->GetError());
    }

    {
        duckdb::Appender appender(con, "out_table");
        for (const auto& row : table.rows) {
            appender.BeginRow();
            for (const auto& cell : row) {
                std::visit(
                    [&appender](auto&& v) {
                        using T = std::decay_t<decltype(v)>;
                        if constexpr (std::is_same_v<T, std::monostate>) {
                            appender.Append(nullptr);
                        } else if constexpr (std::is_same_v<T, std::string>) {
                            appender.Append(v.c_str());
                        } else {
                            appender.Append(v);  // int64_t or double
                        }
                    },
                    cell);
            }
            appender.EndRow();
        }
        appender.Close();
    }

    const std::string copy_sql =
        std::format("COPY out_table TO '{}' (FORMAT PARQUET)", path.generic_string());
    auto copy_result = con.Query(copy_sql);
    if (copy_result->HasError()) {
        throw std::runtime_error("write_parquet: COPY failed: " + copy_result->GetError());
    }
}

}  // namespace core::data
