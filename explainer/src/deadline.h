#pragma once

#include <chrono>

class Deadline {
public:
    Deadline() = default;

    Deadline(int time_limit) {
        if (time_limit == 0) {
            time_limit = 1e9;
        }
        dl = std::chrono::high_resolution_clock::now() + std::chrono::seconds(time_limit);
    }

    bool has_passed() const {
        return std::chrono::high_resolution_clock::now() >= dl;
    }

    int seconds_remaining() const {
        auto now = std::chrono::high_resolution_clock::now();
        auto remaining =  std::chrono::duration_cast<std::chrono::seconds>(dl - now);
        return static_cast<int>(remaining.count() + 1);
    }

private:
    std::chrono::high_resolution_clock::time_point dl;
};
