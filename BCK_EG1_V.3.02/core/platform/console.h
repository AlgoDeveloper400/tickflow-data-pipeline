// Console setup for the CLI entry points.
//
// The engine's progress lines contain UTF-8 (the ▶ / ✓ markers that mirror the
// Python engine's rolling log). A Windows console defaults to a legacy OEM code
// page — usually CP437 — and renders each UTF-8 byte on its own, so "▶"
// (E2 96 B6) prints as "Γû╢" and "✓" (E2 9C 93) as "Γ£ô". Switching the console
// to CP_UTF8 makes it decode the bytes properly.
//
// This only affects the console. Redirected output already received valid
// UTF-8 bytes and is unchanged.
#pragma once

namespace core::platform {

// Call once at the top of main(). No-op off Windows.
void enable_utf8_console();

// Makes std::cout flush after every write for the rest of the process, not
// just at buffer-full/exit. Needed by any CLI that interleaves its own
// progress output with a std::system()-spawned child process's output when
// stdout is redirected to a file/pipe (not a real console): a real console
// auto-flushes on newline, but a redirected stream is normally fully
// buffered, so this process's own lines can sit unflushed for a long time
// while an eagerly-flushing child process's own output races ahead of them
// -- producing a log where this process's banners appear wildly out of
// chronological order relative to what actually happened (confirmed
// 2026-10 in core/pipelines/full_pipeline.cpp's orchestrator: the final
// broker-comparison step's real output landed thousands of lines earlier in
// the log than its own "--- Broker comparison ---" header). Call once at
// the top of main(), alongside enable_utf8_console() -- only worth it for a
// CLI that actually shells out to children, which single-purpose CLIs
// generally don't do themselves (their own chart-generation subprocess call
// is the one exception not yet worth chasing, since it hasn't caused this
// symptom).
void enable_unbuffered_stdout();

}  // namespace core::platform
