// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include <arpa/inet.h>
const string sig = "\211PNG\r\n\032\n";
string be(uint32_t n) {
    n = htonl(n);
    return string(reinterpret_cast<char *>(&n), 4);
}
string chunk(string type, const string &body) {
    require(body.size() <= INT32_MAX, "PNG chunk too large");
    auto crc = crc32(0, (const Bytef *)type.data(), 4);
    crc = crc32(crc, (const Bytef *)body.data(), body.size());
    return be(body.size()) + type + body + be(crc);
}
string make_png(const Request &r, const Output &out, const J &meta) {
    string bytes = sig + chunk("IHDR", be(r.width) + be(r.height) + string("\x08\x02\0\0\0", 5));
    if (!meta.is_null()) {
        auto &s = meta.at("settings");
        string params =
            s.at("prompt").get<string>() +
            "\nNegative prompt: " + s.at("negative_prompt").get<string>() +
            "\nSteps: " + to_string(r.steps) +
            ", Sampler: " + meta.at("sampler").get<string>() +
            ", Schedule type: " + s.at("scheduler").get<string>() +
            ", CFG scale: " + s.at("cfg").dump() + ", Seed: " + to_string(r.seed) +
            ", Size: " + s.at("size").get<string>() + ", Shift: " + s.at("shift").dump() +
            ", Model: " + fs::path(s.at("model").get<string>()).stem().string() +
            ", Mode: " + r.mode + ", Backend: " + r.backend + ", Threads: " + to_string(r.threads);
        for (auto &a : s.at("loras"))
            params += ", LoRA: " + a.at("file").get<string>() + "@" + a.at("strength").dump();
        bytes += chunk("iTXt", "anima" + string(5, '\0') + meta.dump());
        bytes += chunk("iTXt", "parameters" + string(5, '\0') + params);
    }
    size_t stride = r.width * 3;
    string raw;
    raw.reserve((stride + 1) * r.height);
    for (int y = 0; y < r.height; y++) {
        raw.push_back(1);
        auto p = out.rgb.data() + stride * y;
        for (size_t i = 0; i < stride; i++)
            raw.push_back(char(p[i] - (i < 3 ? 0 : p[i - 3])));
    }
    uLongf n = compressBound(raw.size());
    string data(n, '\0');
    require(compress2((Bytef *)data.data(), &n, (const Bytef *)raw.data(), raw.size(), 6) == Z_OK,
            "PNG compression failed");
    data.resize(n);
    return bytes + chunk("IDAT", data) + chunk("IEND", "");
}
J metadata(const string &path) {
    std::ifstream f(path, std::ios::binary);
    auto read = [&](size_t n) {
        string s(n, '\0');
        require(bool(f.read(s.data(), n)), "Bad PNG: " + path);
        return s;
    };
    auto number = [&]() {
        uint32_t v;
        std::memcpy(&v, read(4).data(), 4);
        return ntohl(v);
    };
    require(read(8) == sig, "Invalid PNG signature");
    for (;;) {
        size_t n = number();
        auto tag = read(4);
        if (tag == "IEND")
            break;
        if (tag != "iTXt" || n > 16 * 1024 * 1024) {
            f.seekg(n + 4, std::ios::cur);
            continue;
        }
        string body = read(n), crc = read(4);
        require(chunk(tag, body).substr(n + 8) == crc, "Invalid PNG metadata CRC");
        if (body.starts_with("anima" + string(5, '\0'))) {
            auto v = parse(body.substr(10));
            require(v.at("version") == 1 && v.at("settings").is_object(), "Unsupported Anima PNG");
            return v;
        }
    }
    throw std::runtime_error("No Anima metadata in " + path);
}
