// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include "schedule.h"
#include "prompt_parts.h"
#include <sched.h>
#include <random>
#include <iomanip>
#include <ctime>
#include <cctype>
#include <charconv>
#include <sys/random.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <chrono>
#include <dlfcn.h>
#include <cerrno>
#include <cstdlib>
#include <cmath>
using std::cout, std::cerr;
string env(const char *name) {
    auto p = getenv(name);
    return p ? p : "";
}
void put(string key, string val) { require(!setenv(key.c_str(), val.c_str(), 1), "setenv failed"); }
bool blank(const string &a) { return a.find_first_not_of(" \n\t\v\r\f") == string::npos; }
uint64_t integer(string s) {
    uint64_t n = 0;
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    require(!s.empty() && ec == std::errc{} && p == s.data() + s.size(),
            "Expected nonnegative integer: " + s);
    return n;
}
double decimal(const string &s) {
    char *end;
    double v = strtod(s.c_str(), &end);
    require(end != s.c_str() && end == s.c_str() + s.size() && std::isfinite(v),
            "Invalid number: " + s);
    return v;
}
J list_cpus(string text) {
    J a = J::array();
    for (size_t start = 0;;) {
        auto end = text.find(',', start);
        a.push_back(integer(text.substr(start, end - start)));
        if (end == string::npos)
            break;
        start = end + 1;
    }
    return a;
}
J parse_lora(J value) {
    if (value.is_string()) {
        string name = value;
        double strength = 1;
        auto split = name.rfind(':');
        if (!name.ends_with(".safetensors") && split != string::npos) {
            strength = decimal(name.substr(split + 1));
            name.resize(split);
        }
        value = {{"file", name}, {"strength", strength}};
    }
    require(value.is_object() && value.contains("file"), "Expected a LoRA filename");
    if (!value.contains("strength"))
        value["strength"] = 1.;
    require(value.size() == 2 && value["strength"].is_number() &&
                std::abs(value["strength"].get<double>()) <= std::numeric_limits<float>::max(),
            "Invalid LoRA strength or key");
    resolve(value.at("file"), true);
    return value;
}
std::pair<int, int> size_of(string value) {
    auto sep = value.find_first_of("xX");
    if (sep == string::npos) {
        sep = value.find("×");
        if (sep != string::npos)
            value.replace(sep, 2, "x");
    }
    require(sep != string::npos, "Expected WIDTHxHEIGHT");
    auto w = integer(value.substr(0, sep)), h = integer(value.substr(sep + 1));
    require(w >= 16 && h >= 16 && w <= 999999999 && h <= 999999999 &&
                ((w + 15) / 16) * ((h + 15) / 16) <= INT32_MAX / 2048,
            "Image size outside native bounds");
    return {int(w), int(h)};
}
void validate(J &opt) {
    auto &cpus = opt["cpus"];
    auto &threads = opt["threads"];
    require(threads.is_null() || threads == "auto" ||
                (threads.is_number_integer() && threads > 0 && threads <= INT32_MAX),
            "threads must be a positive integer or auto");
    if (!cpus.is_null()) {
        require(threads.is_null() && cpus.is_array() && !cpus.empty(),
                "Choose either threads or cpus");
        std::set<int> ids;
        for (auto &c : cpus)
            require(c.is_number_integer() && c >= 0 && c < CPU_SETSIZE &&
                        ids.insert(c.get<int>()).second,
                    "CPU IDs must be distinct and valid");
    }
    for (auto k : {"model", "text_encoder", "vae"})
        resolve(opt.at(k));
    require(opt.at("loras").is_array(), "loras must be an array");
    for (auto &a : opt["loras"])
        a = parse_lora(a);
    for (auto k : {"negative_prompt", "prompt", "size", "backend", "mode"}) {
        string s = opt.at(k);
        require((string(k) == "negative_prompt" || !blank(s)) && s.find('\0') == string::npos,
                string("Invalid ") + k);
    }
    require(opt["shared_cfg"].is_boolean() && opt["metadata"].is_boolean(),
            "Expected boolean shared_cfg and metadata");
    require(opt["seed"] == "random" || opt["seed"].is_number_unsigned() ||
                (opt["seed"].is_number_integer() && opt["seed"] >= 0),
            "Expected uint64 seed or random");
    require(opt["steps"].is_number_integer() && opt["steps"] >= 1 && opt["steps"] <= 1000,
            "steps must be 1 to 1000");
    for (auto k : {"cfg", "shift"})
        require(opt[k].is_number() && opt[k] >= 0 && opt[k] <= std::numeric_limits<float>::max(),
                "Invalid CFG or shift");
    require(opt.at("scheduler").is_string(), "Expected a scheduler name");
    opt["scheduler"] = sampling::scheduler_id(opt.at("scheduler").get<string>());
    require(opt.at("sampler").is_string(), "Expected a sampler name");
    opt["sampler"] = sampler_info(opt.at("sampler").get<string>()).id;
    require(opt["shift"] > 0, "Positive shift required");
    require(opt["backend"] == "auto" || opt["backend"] == "avx2" || opt["backend"] == "avx512",
            "Invalid backend");
    require(opt["mode"] == "exact" || opt["mode"] == "fast-safe" || opt["mode"] == "fast-turbo",
            "Invalid mode");
    if (!opt["output"].is_null()) {
        string f = opt["output"];
        require(f.find('\0') == string::npos && fs::path(f).extension() == ".png",
                "Expected .png output");
    }
    auto [w, h] = size_of(opt["size"]);
    opt["size"] = to_string(w) + "x" + to_string(h);
}
void choose(J &opt, bool activate = true) {
    cpu_set_t mask;
    require(!sched_getaffinity(0, sizeof mask, &mask), "Cannot read CPU affinity");
    vector<int> ids;
    if (!opt["cpus"].is_null())
        ids = opt["cpus"].get<vector<int>>();
    else {
        int available = CPU_COUNT(&mask), n = opt["threads"] == "auto" ? available
                                              : opt["threads"].is_null()
                                                  ? min(2, available)
                                                  : opt["threads"].get<int>();
        require(n > 0 && n <= available, "Requested " + to_string(n) + " threads, only " +
                                             to_string(available) + " available");
        vector<int> siblings;
        std::set<string> groups;
        for (int i = 0; i < CPU_SETSIZE; i++)
            if (CPU_ISSET(i, &mask)) {
                std::ifstream list("/sys/devices/system/cpu/cpu" + to_string(i) +
                                   "/cache/index2/shared_cpu_list");
                string group;
                if (!getline(list, group))
                    group = to_string(i);
                (groups.insert(group).second ? ids : siblings).push_back(i);
            }
        ids.insert(ids.end(), siblings.begin(), siblings.end());
        ids.resize(n);
    }
    std::ifstream cpu("/proc/cpuinfo");
    map<int, std::set<string>> flags;
    string line;
    int index = -1;
    while (getline(cpu, line)) {
        auto sep = line.find(':');
        if (sep == string::npos)
            continue;
        std::istringstream in(line.substr(sep + 1));
        if (line.starts_with("processor"))
            in >> index;
        if (line.starts_with("flags"))
            for (string v; in >> v;)
                flags[index].insert(v);
    }
    bool wide = true;
    cpu_set_t selected;
    CPU_ZERO(&selected);
    for (int i : ids) {
        require(CPU_ISSET(i, &mask), "Unavailable CPU " + to_string(i));
        CPU_SET(i, &selected);
        auto &f = flags[i];
        require(f.count("avx2") && f.count("fma"), "AVX2 + FMA required");
        for (auto v : {"avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512_bf16"})
            wide &= bool(f.count(v));
        if (opt["mode"] != "exact")
            wide &= bool(f.count("avx512_vnni"));
    }
    if (opt["backend"] == "auto")
        opt["backend"] = wide ? "avx512" : "avx2";
    require(opt["backend"] != "avx512" || wide,
            "AVX-512 BF16 unavailable (fast modes also need VNNI)");
    opt["cpus"] = ids;
    opt["threads"] = ids.size();
    if (!activate)
        return;
    require(!sched_setaffinity(0, sizeof selected, &selected) &&
                !sched_getaffinity(0, sizeof mask, &mask) && CPU_EQUAL(&mask, &selected),
            "Cannot set CPU affinity");
    for (auto k : {"OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS"})
        put(k, to_string(ids.size()));
    if (opt["backend"] == "avx2") {
        for (auto k :
             {"ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "MKL_ENABLE_INSTRUCTIONS", "MKL_CBWR"})
            put(k, "AVX2");
    }
}
string prompt_file(string path) {
    string s = path == "-" ? string(std::istreambuf_iterator<char>(std::cin), {}) : read_file(path);
    if (s.starts_with("\xef\xbb\xbf"))
        s.erase(0, 3);
    string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r') {
            out += '\n';
            if (i + 1 < s.size() && s[i + 1] == '\n')
                ++i;
        } else
            out += s[i];
    }
    while (!out.empty() && out.back() == '\n')
        out.pop_back();
    return out;
}
void help() {
    cout << R"(Anima-Muse | CPU inference
bash run.sh models [--json]
bash run.sh queue JOBS.json [--dry-run | --status | --resume] [--json]
bash run.sh save-parts NAME.json [--parts FILE ...] [--base TEXT] [--outfit TEXT] ...
bash run.sh check [PRESET.json | --config PRESET.json | --from-png FILE] [options] [--json]
bash run.sh save PRESET.json [--config FILE | --from-png FILE] [options]
bash run.sh draw (PRESET.json | --config PRESET.json) ["prompt" | --prompt-file FILE] [options]
bash run.sh [--config FILE | --no-config | --from-png FILE | --show-metadata FILE]
  --prompt TEXT (-p) | --prompt-file FILE     - reads stdin
  --parts PRESET.json   merge prompt_parts only, repeatable, last wins
  --base TEXT --composition TEXT --outfit TEXT --background TEXT
    Each accepts --NAME-file FILE instead. With parts, prompt supplies composition.
    --replace-base OLD=NEW (unique literal, repeatable) | --no-parts
  --negative-prompt TEXT (-n) | --negative-prompt-file FILE
  --model FILE --text-encoder FILE --vae FILE   full .safetensors names or paths
  --lora FILE[:STRENGTH] (repeatable) | --no-lora
  --size WIDTHxHEIGHT --steps N --cfg N --shift N --seed N|random
  --sampler euler|euler_ancestral|heun|dpmpp_2m|dpmpp_2m_sde   default euler
  --scheduler simple|normal|sgm_uniform|karras|exponential|beta   default simple
  --backend auto|avx2|avx512 --mode exact|fast-safe|fast-turbo
  --threads N|auto | --cpus ID[,ID...]    default up to 2
  --[no-]metadata --[no-]shared-cfg -o FILE.png (--output)
  --dry-run   --json (except save and save-parts)

Quick start:
  bash run.sh check muse.json --json
  bash run.sh draw muse.json "a white fox in the snow" --json
  bash run.sh draw muse.json --prompt-file - --json

Use --threads auto for all allowed CPUs. For reproducibility, keep the
sampler, scheduler, backend, mode, seed and thread count fixed. See MUSE.md and docs/REFERENCE.md.
)";
}
struct Settings {
    J opt, requested;
    string command, preset;
    bool machine = false, dry = false;
    Settings(int argc, char **argv) : Settings(vector<string>(argv + 1, argv + argc)) {}
    explicit Settings(const vector<string> &words, bool activate = true) {
        auto is = [](string a, std::initializer_list<string> b) {
            return std::find(b.begin(), b.end(), a) != b.end();
        };
        size_t i = 0;
        if (!words.empty() && is(words[0], {"check", "save", "draw", "models"}))
            command = words[i++];
        const bool parts_only = !words.empty() && words[0] == "save-parts";
        if (parts_only) {
            command = "save";
            ++i;
        }
        map<string, string> args;
        vector<string> positional, edits, part_files;
        J loras = J::array();
        for (; i < words.size(); ++i) {
            string a = words[i];
            if (a == "--") {
                positional.insert(positional.end(), words.begin() + i + 1, words.end());
                break;
            }
            if (a.empty() || a[0] != '-') {
                positional.push_back(a);
                continue;
            }
            auto sep = a.find('=');
            string key = a.substr(0, sep);
            if (key == "--help" || key == "-h") {
                help();
                std::exit(0);
            }
            if (key == "-p")
                key = "--prompt";
            if (key == "-o")
                key = "--output";
            if (key == "-n" || key == "--negative")
                key = "--negative-prompt";
            require(key.starts_with("--"), "Unknown option " + key);
            key.erase(0, 2);
            std::replace(key.begin(), key.end(), '-', '_');
            if (parts_only)
                require(prompts::option(key) || is(key, {"parts", "replace_base", "dry_run"}),
                        "save-parts only accepts prompt parts and --dry-run");
            bool flag = is(key, {"no_config", "no_parts", "dry_run", "no_lora", "json", "metadata",
                                 "no_metadata", "shared_cfg", "no_shared_cfg"});
            require(flag || prompts::option(key) ||
                        is(key, {"backend", "mode", "size", "threads", "cpus", "cfg", "scheduler",
                                 "sampler", "steps", "shift", "seed", "model", "vae", "text_encoder",
                                 "lora", "prompt", "negative_prompt", "config", "from_png",
                                 "show_metadata", "prompt_file", "negative_prompt_file", "output",
                                 "parts", "replace_base"}),
                    "Unknown argument " + a);
            require(!flag || sep == string::npos, "Unexpected option value");
            if (!flag && sep == string::npos)
                require(++i < words.size(), "Missing argument " + a);
            string value = flag ? "" : sep == string::npos ? words[i] : a.substr(sep + 1);
            if (key == "config" && (command == "check" || command == "draw")) {
                require(!args.count("config") && positional.empty(),
                        "Specify one preset before the prompt");
            }
            if (key == "parts")
                part_files.push_back(value);
            else if (key == "replace_base")
                edits.push_back(value);
            else if (key == "lora")
                loras.push_back(parse_lora(value));
            else
                args[key] = value;
        }
        if (parts_only)
            args["no_config"] = "";
        auto has = [&](string k) { return args.count(k) != 0; };
        machine = has("json");
        dry = has("dry_run");
        if (command == "models") {
            require(positional.empty() && args.size() == size_t(machine) && loras.empty() &&
                        edits.empty() && part_files.empty(),
                    "Use models [--json]");
            return;
        }
        auto take_positional = [&]() {
            string value = positional.front();
            positional.erase(positional.begin());
            return value;
        };
        if (command == "save") {
            require(!positional.empty(), "Missing preset JSON");
            preset = take_positional();
            require(!machine && !has("prompt") && !has("prompt_file") && !has("output") &&
                        fs::path(preset).extension() == ".json",
                    "save requires a new .json, without --json, prompt or output");
        }
        if (command == "check" || command == "draw") {
            if (!has("config") && !positional.empty())
                args["config"] = take_positional();
            if (command == "draw") {
                require(has("config"), "Missing preset JSON");
                if (!positional.empty()) {
                    require(!has("prompt"), "Provide only one prompt");
                    args["prompt"] = take_positional();
                }
            }
        }
        if (command.empty() && !positional.empty()) {
            require(!has("backend") && positional.size() <= 2, "Unexpected positional arguments");
            args["backend"] = positional[0];
            if (positional.size() == 2) {
                require(!has("output"), "Specify output once");
                args["output"] = positional[1];
            }
            positional.clear();
        }
        require(positional.empty() && !(command == "check" && dry), "Unexpected arguments");
        require(has("config") + has("no_config") + has("from_png") + has("show_metadata") <= 1,
                "Choose one configuration source");
        require(!has("no_lora") || loras.empty(), "Choose --lora or --no-lora");
        require(!(has("prompt") && has("prompt_file")) &&
                    !(has("negative_prompt") && has("negative_prompt_file")),
                "Use a single prompt source per branch");
        if (has("show_metadata")) {
            require(command.empty(), "Use --show-metadata alone");
            cout << metadata(args.at("show_metadata")).dump(2) << "\n";
            std::exit(0);
        }
        const J defaults = parse(read_file("native/defaults.json"));
        opt = defaults;
        J parts = J::object();
        bool config_scene = false;
        if (has("from_png")) {
            J data = metadata(args.at("from_png")), s = data.at("settings");
            // Old PNGs recorded the display label only, or implicitly used Euler.
            if (!s.contains("sampler"))
                s["sampler"] = data.value("sampler", "Euler");
            else if (data.contains("sampler"))
                require(sampler_info(s.at("sampler").get<string>()).kind ==
                            sampler_info(data.at("sampler").get<string>()).kind,
                        "PNG sampler does not match settings");
            if (!s.contains("scheduler"))
                s["scheduler"] = data.value("scheduler", "simple");
            else if (data.contains("scheduler"))
                require(sampling::scheduler_id(s.at("scheduler").get<string>()) ==
                            sampling::scheduler_id(data.at("scheduler").get<string>()),
                        "PNG scheduler does not match settings");
            for (auto &k : data.value("external_weights", J::array())) {
                string name = k;
                require(is(name, {"model", "text_encoder", "vae"}) && has(name),
                        "Respecify external " + name);
            }
            for (auto &k : roles)
                if (s.contains(k))
                    require(s.at(k).get<string>().find('/') == string::npos,
                            "External path in PNG");
            if (has("no_lora") || !loras.empty())
                s["loras"] = J::array();
            else {
                require(!data.value("external_loras", false),
                        "Respecify external LoRAs or use --no-lora");
                for (auto &a : s.value("loras", J::array()))
                    require(parse_lora(a)["file"].get<string>().find('/') == string::npos,
                            "External LoRA path in PNG");
            }
            for (auto &[k, v] : defaults.items())
                if (!is(k, {"threads", "loras", "shared_cfg", "metadata", "model", "text_encoder",
                            "vae"}))
                    require(s.contains(k), "Incomplete PNG settings: " + k);
            require(s.at("seed").is_number_integer(), "Invalid PNG seed");
            s["cpus"] = nullptr;
            s["output"] = nullptr;
            if (s.contains("prompt_parts")) {
                parts = s.at("prompt_parts");
                prompts::check(parts);
                require(prompts::join(parts) == s.at("prompt").get<string>(), "PNG prompt does not match parts");
                s.erase("prompt_parts");
                // Reusable presets omit the scene captured in a PNG.
                if (command == "save")
                    parts.erase("composition");
            }
            opt.update(s);
        } else if (!has("no_config") && (has("config") || fs::exists("config.json"))) {
            J values = parse(read_file(has("config") ? args["config"] : "config.json"));
            require(values.is_object(), "Expected JSON object");
            if (values.contains("prompt_parts")) {
                parts = values.at("prompt_parts");
                prompts::check(parts);
                values.erase("prompt_parts");
                config_scene = !parts.empty() && values.contains("prompt") &&
                               command != "draw" && command != "save" &&
                               prompts::join(parts) != values.at("prompt").get<string>();
                require(!config_scene || !parts.contains("composition"),
                        "Choose prompt or prompt_parts.composition");
            }
            opt.update(values);
        }
        for (auto &[key, v] : opt.items())
            require(defaults.contains(key), "Unknown setting " + key);
        validate(opt);
        if (command != "save") {
            if (!has("mode") && !env("MUSE_MODE").empty())
                args["mode"] = env("MUSE_MODE");
            if (!has("cpus") && !has("threads")) {
                if (!env("MUSE_THREADS").empty())
                    args["threads"] = env("MUSE_THREADS");
                if (!env("MUSE_CPUS").empty())
                    args["cpus"] = env("MUSE_CPUS");
            }
        }
        require(!has("cpus") || !has("threads"), "Choose threads or cpus");
        if (has("threads"))
            opt["cpus"] = nullptr;
        if (has("cpus"))
            opt["threads"] = nullptr;
        if (command == "draw")
            opt["output"] = nullptr;
        for (auto &[key, value] : args)
            if (defaults.contains(key)) {
                if (key == "cfg" || key == "shift")
                    opt[key] = decimal(value);
                else if (key == "cpus")
                    opt[key] = list_cpus(value);
                else if (key == "steps" || (key == "threads" && value != "auto") ||
                         (key == "seed" && value != "random"))
                    opt[key] = integer(value);
                else
                    opt[key] = value;
            }
        for (string k : {"metadata", "shared_cfg"}) {
            require(!has(k) || !has("no_" + k), "Conflicting flags");
            if (has(k) || has("no_" + k))
                opt[k] = has(k);
        }
        if (!loras.empty() || has("no_lora"))
            opt["loras"] = loras;
        const bool supplied = has("prompt") || has("prompt_file");
        int stdin_count = 0;
        bool editing = !edits.empty() || !part_files.empty();
        for (auto &[k, v] : args) {
            if (k.ends_with("_file") && v == "-")
                ++stdin_count;
            editing |= prompts::option(k);
        }
        require(stdin_count <= 1, "stdin used twice");
        require(!has("no_parts") || !editing, "Cannot combine --no-parts with part edits");
        require(!supplied || !(has("composition") || has("composition_file")),
                "Choose prompt or --composition");
        if (has("no_parts")) {
            require(command == "save" || command == "check" || supplied,
                    "Supply a replacement prompt with --no-parts");
            parts.clear();
        }
        // Only explicitly supplied files are read. PNG and JSON parts are plain text.
        for (const auto &file : part_files) {
            J source = parse(read_file(file));
            require(source.contains("prompt_parts"), "No prompt_parts in " + file);
            const auto &extra = source.at("prompt_parts");
            prompts::check(extra);
            parts.update(extra);
        }
        for (string name : prompts::order) {
            string file = name + "_file";
            require(!has(name) || !has(file), "Provide only one source for " + name);
            if (has(name) || has(file))
                parts[name] = has(name) ? args.at(name) : prompt_file(args.at(file));
        }
        for (auto &edit : edits)
            prompts::replace_base(parts, edit);
        for (string k : {"prompt", "negative_prompt"})
            if (has(k + "_file"))
                opt[k] = prompt_file(args.at(k + "_file"));
        if (!parts.empty() || editing) {
            if (supplied || (config_scene && !has("composition") && !has("composition_file")))
                parts["composition"] = opt.at("prompt");
            prompts::check(parts);
            for (string name : prompts::order)
                if (parts.contains(name) && blank(parts.at(name)))
                    parts.erase(name);
            if (!parts.empty())
                opt["prompt_parts"] = parts;
            if (command != "save")
                opt["prompt"] = prompts::join(parts);
        } else if (command == "draw")
            require(supplied, "Supply a prompt, --prompt-file or prompt parts");
        validate(opt);
        if (command == "save") {
            opt.erase("prompt");
            opt.erase("output");
            if (parts_only) {
                require(!prompts::join(parts).empty(), "Supply at least one nonempty prompt part");
                opt = {{"prompt_parts", parts}};
            }
            return;
        }
        for (string k : {"backend", "seed", "cpus", "threads"})
            requested[k] = opt[k];
        bool random = opt["seed"] == "random";
        if (random) {
            uint32_t seed;
            require(getrandom(&seed, 4, 0) == 4, "Random seed unavailable");
            opt["seed"] = seed;
        }
        if (opt["output"].is_null()) {
            auto now = time(nullptr);
            std::ostringstream name;
            name << "output/" << std::put_time(std::localtime(&now), "%Y%m%d-%H%M%S");
            if (random)
                name << "-seed-" << opt["seed"];
            opt["output"] = name.str() + ".png";
        }
        choose(opt, activate);
    }
};
