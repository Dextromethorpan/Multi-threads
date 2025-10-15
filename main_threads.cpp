#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// ---------------- Config ----------------
// Choose ONE of these sweeps (set the other to false):
constexpr bool SWEEP_DURATION = true;   // vary duration (seconds)


// Sweep ranges:
const std::vector<float> DURATIONS_SEC = { 0.05f, 0.1f, 0.25f, 0.5f, 1.f, 2.f, 5.f, 10.f };
const std::vector<int>   WORK_ITERS   = { 1, 2, 5, 10, 20, 50, 100, 200 }; // per-sample dummy work

// Timing:
constexpr int TRIALS = 7;                 // run each case multiple times, take median
constexpr double MT_MARGIN = 0.0;         // require MT < ST * (1 - margin). Keep 0 for simple crossover.

// CPU setup:
inline unsigned threads_available() {
    unsigned n = std::thread::hardware_concurrency();
    return n ? n : 2;
}

// --------------- Helper: envelope ---------------
inline float envelope(int i, int N, int fadeSamples) {
    if (i < fadeSamples) return i / static_cast<float>(fadeSamples);
    if (i > N - fadeSamples) return (N - i) / static_cast<float>(fadeSamples);
    return 1.0f;
}

// --------------- Work kernel per sample ---------------
// Adds optional "work_iters" to make each sample heavier without changing output too much.
inline float sample_value(int i, int sr, float freq, float amp, int N, int work_iters) {
    float t = i / static_cast<float>(sr);
    float env = envelope(i, N, static_cast<int>(0.05f * N));
    float v = amp * sinf(2.0f * float(M_PI) * freq * t);

    // Artificial extra work per sample (pure compute; no memory)
    // Keeps output essentially the same (bounded, smooth) while burning cycles.
    for (int k = 0; k < work_iters; ++k) {
        v = std::tanh(v + 0.0001f * (k + 1));
    }
    return v * env;
}

// --------------- Single-thread generator ---------------
void gen_single(std::vector<float>& buf, int sr, float freq, float amp, int work_iters) {
    const int N = static_cast<int>(buf.size());
    for (int i = 0; i < N; ++i) {
        buf[i] = sample_value(i, sr, freq, amp, N, work_iters);
    }
}

// --------------- Multi-thread generator ---------------
void gen_multi(std::vector<float>& buf, int sr, float freq, float amp, int work_iters, unsigned numThreads) {
    const int N = static_cast<int>(buf.size());
    const int chunk = (N + int(numThreads) - 1) / int(numThreads);
    std::vector<std::thread> workers;
    workers.reserve(numThreads);

    for (unsigned t = 0; t < numThreads; ++t) {
        int start = int(t) * chunk;
        int end   = std::min(start + chunk, N);
        if (start >= end) break;

        workers.emplace_back([&, start, end]() {
            for (int i = start; i < end; ++i) {
                buf[i] = sample_value(i, sr, freq, amp, N, work_iters);
            }
        });
    }
    for (auto& th : workers) th.join();
}

// --------------- Median timing utility ---------------
template <class F>
double time_median(F&& fn) {
    std::vector<double> samples;
    samples.reserve(TRIALS);

    // Warmup
    fn();

    for (int t = 0; t < TRIALS; ++t) {
        auto t0 = std::chrono::high_resolution_clock::now();
        fn();
        auto t1 = std::chrono::high_resolution_clock::now();
        samples.push_back(std::chrono::duration<double>(t1 - t0).count());
    }
    std::nth_element(samples.begin(), samples.begin() + samples.size()/2, samples.end());
    return samples[samples.size()/2];
}

int main() {
    const int   sampleRate = 44100;
    const float freq = 440.0f;
    const float amp  = 0.5f;
    const unsigned numThreads = threads_available();

    std::cout << "Cores/threads detected: " << numThreads << "\n";
    std::cout << std::fixed << std::setprecision(3);

    // ---------------- SWEEP BY DURATION ----------------
    if (SWEEP_DURATION) {
        const int work_iters = 1; // change to 2, 4, 8, etc. to test heavier per-sample work
        std::cout << "\n=== Sweep by DURATION (work_iters=" << work_iters << ") ===\n";
        std::cout << "Duration(s)\tSingle(µs)\tMulti(µs)\tDelta(µs)\tSpeedup\tWork/thread\n";

        float break_even_duration = -1.0f;

        for (float dur : DURATIONS_SEC) {
            const int N = static_cast<int>(dur * sampleRate);
            std::vector<float> buf(N, 0.0f);

            auto single_fn = [&]() { gen_single(buf, sampleRate, freq, amp, work_iters); };
            auto multi_fn  = [&]() { gen_multi(buf, sampleRate, freq, amp, work_iters, numThreads); };

            double t_single = time_median(single_fn);
            double t_multi  = time_median(multi_fn);
            double speedup  = t_single / t_multi;

            // Convert to microseconds
            double single_us = t_single * 1e6;
            double multi_us  = t_multi * 1e6;
            double delta_us  = multi_us - single_us;

            // Compute workload per thread
            double total_work = static_cast<double>(N) * work_iters;
            double workload_per_thread = total_work / numThreads;

            // Print result
            std::cout << dur << " s\t\t"
                      << single_us << " µs\t"
                      << multi_us  << " µs\t"
                      << delta_us  << " µs\t"
                      << speedup   << "x\t"
                      << workload_per_thread << "\n";

            if (break_even_duration < 0.0f && (t_multi < t_single * (1.0 - MT_MARGIN))) {
                break_even_duration = dur;
            }
        }

        if (break_even_duration > 0.0f) {
            std::cout << "\nBreak-even (MT < ST) around duration ≈ "
                      << break_even_duration << " s\n";
        } else {
            std::cout << "\nNo break-even found in tested durations.\n";
        }
    }
    

    std::cout << "\nTip: set SWEEP_DURATION or SWEEP_WORK to true at the top of the file.\n";
    return 0;
}


