// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "request.h"
#include <json.hpp>
#include <openssl/sha.h>
#include <set>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <bit>
#include <zlib.h>
namespace fs = std::filesystem;
using J = nlohmann::json;
using std::min, std::max;
J parse(const string &value) {
    map<int, std::set<string>> seen;
    return J::parse(value, [&](int depth, J::parse_event_t event, J &obj) {
        require(depth < 96, "Excessive JSON nesting");
        if (event == J::parse_event_t::object_start)
            seen[depth + 1].clear();
        if (event == J::parse_event_t::key)
            require(seen[depth].insert(obj.get<string>()).second, "Duplicate JSON key");
        return true;
    });
}
string read_file(fs::path name) {
    std::ifstream f(name, std::ios::binary);
    require(bool(f), "Cannot open " + name.string());
    return string(std::istreambuf_iterator<char>(f), {});
}
void write_new(fs::path name, const string &bytes) {
    if (name.has_parent_path())
        fs::create_directories(name.parent_path());
    auto file = fopen(name.c_str(), "wbx");
    require(file, "Cannot create file (already exists or permission denied): " + name.string());
    bool success = fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    int status = fclose(file);
    require(success && status == 0, "Could not finish writing " + name.string());
}
string hex_digest(const unsigned char (&bytes)[SHA256_DIGEST_LENGTH]) {
    string s;
    for (auto b : bytes) {
        const char *hex = "0123456789abcdef";
        s += hex[b >> 4];
        s += hex[b & 15];
    }
    return s;
}
string digest(const string &data) {
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char *>(data.data()), data.size(), bytes);
    return hex_digest(bytes);
}
const vector<string> roles = {"model", "text_encoder", "vae"};
string resolve(string path, bool adapter = false) {
    require(path.ends_with(".safetensors") && fs::path(path).extension() == ".safetensors" &&
                path.find('\0') == string::npos && path.find("://") == string::npos &&
                path.find('\\') == string::npos,
            "Use a full local .safetensors filename or path: " + path);
    return path.find('/') == string::npos ? (adapter ? "loras/" : "models/") + path : path;
}
Table header(const string &path, const J &manifest, string &role, bool lora = false) {
    auto file = std::make_shared<Mapping>(path);
    uint64_t n;
    std::memcpy(&n, file->base, 8);
    require(n > 0 && n % 8 == 0 && n <= 16777216 && n + 8 < file->size,
            "Invalid safetensors header: " + path);
    J data = parse(string(file->base + 8, n));
    require(data.is_object(), "Invalid weight header");
    data.erase("__metadata__");
    size_t size = file->size - 8 - n;
    J ref;
    if (!lora) {
        for (int i = 0; i < 3; i++) {
            if (manifest.at("files").at(i).at("data_bytes") == size) {
                role = roles[i];
                ref = manifest.at("files").at(i);
                break;
            }
        }
        require(!ref.is_null(), "Incompatible Anima model size: " + path);
    }
    string prefix;
    if (role == "model") {
        for (string cand : {"model.diffusion_model.", "diffusion_model.", ""}) {
            bool all = true;
            for (auto &[k, v] : data.items())
                if (!k.starts_with(cand)) {
                    all = false;
                    break;
                }
            if (all) {
                prefix = cand;
                break;
            }
        }
    } else if (role == "text_encoder")
        prefix = "model.";
    Table table;
    vector<std::pair<size_t, size_t>> ranges;
    J schema = J::object();
    size_t pos = 0;
    for (auto &[name, e] : data.items()) {
        require(name.starts_with(prefix), "Invalid key prefix");
        auto &shape = e.at("shape");
        auto &offsets = e.at("data_offsets");
        string dtype = e.at("dtype");
        require(dtype == "BF16" || (lora && (dtype == "F16" || dtype == "F32")),
                "Expected BF16 weights or supported LoRA");
        require(shape.is_array() && shape.size() <= 8 && offsets.is_array() &&
                    offsets.size() == 2 && offsets[0].is_number_unsigned() &&
                    offsets[1].is_number_unsigned(),
                "Invalid shape or offset");
        size_t length = dtype == "F32" ? 4 : 2;
        for (auto &d : shape) {
            require(d.is_number_unsigned() && d > 0 && d <= size / length, "Invalid tensor shape");
            length *= d.get<size_t>();
        }
        size_t a = offsets[0], b = offsets[1];
        require(a < b && b <= size && b - a == length, "Wrong tensor length");
        ranges.emplace_back(a, b);
        string key = name.substr(prefix.size());
        table.emplace(key, Entry{file, shape.get<Shape>(), 8 + n + a, 8 + n + b, dtype});
        if (!lora) {
            e["data_offsets"] = {pos, pos + length};
            pos += length;
            schema[role == "model" ? "model.diffusion_model." + key : name] = std::move(e);
        }
    }
    std::sort(ranges.begin(), ranges.end());
    size_t tail = 0;
    for (auto [a, b] : ranges) {
        require(a == tail, "Overlapping or missing tensor data");
        tail = b;
    }
    require(tail == size, "Incomplete tensor data");
    if (!lora)
        require(digest(schema.dump()) == ref.at("layout_sha256").get<string>(),
                "Incompatible Anima tensor layout: " + path);
    file->release(0, 8 + n);
    return table;
}
float alpha(const Entry &e) {
    auto p = e.file->base + e.begin;
    if (e.dtype == "F32") {
        float f;
        require(e.end - e.begin == 4, "Invalid LoRA alpha");
        std::memcpy(&f, p, 4);
        return f;
    }
    uint16_t v;
    require(e.end - e.begin == 2, "Invalid LoRA alpha");
    std::memcpy(&v, p, 2);
    return e.dtype == "BF16" ? std::bit_cast<float>(uint32_t(v) << 16)
                             : float(std::bit_cast<_Float16>(v));
}
J adapters(Request &r, const J &items, const J &manifest) {
    J result = J::array();
    if (items.empty())
        return result;
    map<string, string> names;
    for (auto t : {&r.model, &r.encoder})
        for (auto &[name, e] : *t) {
            bool enc = t == &r.encoder;
            if (e.shape.size() != 2 || !name.ends_with(".weight") ||
                name == "llm_adapter.embed.weight" || (enc && !name.starts_with("layers.")))
                continue;
            string stem = name.substr(0, name.size() - 7), flat = stem;
            std::replace(flat.begin(), flat.end(), '.', '_');
            if (enc) {
                for (string p : {"lora_te_", "lora_te1_"})
                    names[p + flat] = name;
                for (string p : {"text_encoder.model.", "text_encoder.",
                                 "text_encoders.qwen3_06b.transformer.model."})
                    names[p + stem] = name;
            } else {
                for (string p : {"", "diffusion_model.", "model.diffusion_model.", "transformer.",
                                 "base_model.model.", "base_model.model.transformer.",
                                 "base_model.model.diffusion_model."})
                    names[p + stem] = name;
                for (string p : {"lora_unet_", "lora_transformer_", "lycoris_"})
                    names[p + flat] = name;
            }
        }
    const map<string, string> pairs = {{".lora_A.weight", ".lora_B.weight"},
                                       {".lora_down.weight", ".lora_up.weight"},
                                       {".lora_A.default.weight", ".lora_B.default.weight"},
                                       {".lora.down.weight", ".lora.up.weight"}};
    for (auto &a : items) {
        string path = resolve(a.at("file"), true), role = "lora";
        double strength = a.at("strength");
        Table data = header(path, manifest, role, true);
        std::set<string> used, done;
        for (auto &[k, down] : data)
            for (auto &[suffix, other] : pairs)
                if (k.ends_with(suffix)) {
                    string stem = k.substr(0, k.size() - suffix.size());
                    require(names.count(stem) && data.count(stem + other),
                            "Unsupported or unpaired LoRA: " + stem);
                    string key = names.at(stem);
                    require(done.insert(key).second, "Duplicate LoRA target " + key);
                    const auto &shape = (r.model.count(key) ? r.model : r.encoder).at(key).shape;
                    auto &up = data.at(stem + other);
                    int64_t rank = down.shape.empty() ? 0 : down.shape.front();
                    require(rank > 0 && rank <= 1024 && down.shape == Shape{rank, shape[1]} &&
                                up.shape == Shape{shape[0], rank},
                            "Incompatible LoRA shape: " + stem);
                    string ak = stem + ".alpha";
                    double ratio = 1;
                    if (data.count(ak)) {
                        ratio = double(alpha(data.at(ak))) / rank;
                        used.insert(ak);
                    }
                    double scale = ratio * strength;
                    require(std::abs(scale) <= std::numeric_limits<float>::max(),
                            "Invalid LoRA scale");
                    if (scale != 0)
                        r.patches[key].push_back({down, up, scale});
                    used.insert(k);
                    used.insert(stem + other);
                }
        require(!done.empty() && used.size() == data.size(), "Unrecognized LoRA tensors: " + path);
        result.push_back({{"file", fs::path(path).filename().string()},
                          {"strength", strength},
                          {"targets", done.size()}});
    }
    return result;
}
