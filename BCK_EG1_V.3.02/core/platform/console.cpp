#include "core/platform/console.h"

#include <cstdlib>
#include <exception>
#include <iostream>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace core::platform {

namespace {

// An exception nobody caught used to kill the program with no message at all (just exit code 0xC0000409), e.g. a
// missing specs file. Say what it was, then abort exactly as before -- same exit code, so callers that treat a
// crash code specially (the pipeline's one retry) behave the same.
void report_uncaught_and_abort() {
    std::cerr << "\nFATAL: ";
    if (const auto ep = std::current_exception()) {
        try {
            std::rethrow_exception(ep);
        } catch (const std::exception& e) {
            std::cerr << e.what();
        } catch (...) {
            std::cerr << "unknown exception";
        }
    } else {
        std::cerr << "terminate called without an active exception";
    }
    std::cerr << "\n" << std::flush;
    std::abort();
}

}  // namespace

void enable_utf8_console() {
    std::set_terminate(report_uncaught_and_abort);
#ifdef _WIN32
    // Failure is not worth reporting: the run is still correct, the progress
    // markers just render as mojibake the way they did before.
    SetConsoleOutputCP(CP_UTF8);
#endif
}

void enable_unbuffered_stdout() { std::cout << std::unitbuf; }

}  // namespace core::platform
