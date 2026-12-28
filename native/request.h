// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include <vector>
#include <map>
#include <string>
#include <cstdint>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <memory>
using std::string, std::vector, std::map, std::to_string;
using Shape = vector<int64_t>;
inline void require(bool ok, const string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}

struct Mapping {
    int fd;
    size_t size;
    char *base;
    explicit Mapping(const string &path) {
        fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "Cannot open " + path);
        struct stat st;
        if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 9) {
            close(fd);
            throw std::runtime_error("Invalid file: " + path);
        }
        size = st.st_size;
        base = static_cast<char *>(mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0));
        if (base == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("Cannot map " + path);
        }
    }
    Mapping(const Mapping &) = delete;
    ~Mapping() {
        munmap(base, size);
        close(fd);
    }
    void release(size_t start, size_t stop) const {
        const size_t page = sysconf(_SC_PAGESIZE);
        auto a = start / page * page;
        if (stop > a)
            madvise(base + a, stop - a, MADV_DONTNEED);
    }
};
struct Entry {
    std::shared_ptr<Mapping> file;
    Shape shape;
    size_t begin, end;
    string dtype;
};
struct Patch {
    Entry down, up;
    double scale;
};
using Table = map<string, Entry>;
struct Input {
    Shape q, t5;
};
enum class Sampler { Euler, EulerAncestral, Heun, Dpm2M, Dpm2MSde };
struct SamplerInfo {
    Sampler kind;
    const char *id, *label;
};
inline constexpr SamplerInfo samplers[] = {
    {Sampler::Euler, "euler", "Euler"},
    {Sampler::EulerAncestral, "euler_ancestral", "Euler ancestral"},
    {Sampler::Heun, "heun", "Heun"},
    {Sampler::Dpm2M, "dpmpp_2m", "DPM++ 2M"},
    {Sampler::Dpm2MSde, "dpmpp_2m_sde", "DPM++ 2M SDE"},
};
inline const SamplerInfo &sampler_info(string name) {
    for (char &c : name) {
        if (c == '-' || c == ' ')
            c = '_';
        if (c >= 'A' && c <= 'Z')
            c += 'a' - 'A';
    }
    if (name == "euler_a")
        name = "euler_ancestral";
    if (name.starts_with("dpm++_"))
        name.replace(0, 5, "dpmpp");
    for (const auto &item : samplers)
        if (name == item.id)
            return item;
    throw std::runtime_error("Invalid sampler: use euler, euler_ancestral, heun, dpmpp_2m or dpmpp_2m_sde");
}

struct Request {
    int width, height, rows, threads, steps;
    uint64_t seed;
    double cfg;
    float initial_sigma = 1.f;
    vector<float> sigmas;
    string mode, backend, kernel_dir;
    bool shared;
    Sampler sampler = Sampler::Euler;
    Table model, encoder, vae;
    map<string, vector<Patch>> patches;
    Input pos, neg;
};
struct Output {
    vector<unsigned char> rgb;
};
using Infer = void (*)(const Request &, Output &);
