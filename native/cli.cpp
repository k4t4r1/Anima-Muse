// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#include "files.h"
#include "png.h"
#include "settings.h"

void wait_child(pid_t child) {
    int status = 0;
    while (waitpid(child, &status, 0) < 0)
        if (errno != EINTR)
            throw std::runtime_error("waitpid failed");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "Tokenizer failed. Check bin/anima-tokens and tokenizer data.");
}
// Never place prompt text in a command or command-line argument.
J tokenize(const J &batch) {
    string raw = batch.dump();
    int in = memfd_create("prompts", MFD_CLOEXEC), out = memfd_create("token-ids", MFD_CLOEXEC);
    require(in >= 0 && out >= 0 && write(in, raw.data(), raw.size()) == ssize_t(raw.size()) &&
                lseek(in, 0, SEEK_SET) == 0,
            "Cannot stage prompts");
    pid_t child = fork();
    require(child >= 0, "Cannot run tokenizer");
    if (!child) {
        if (dup2(in, 0) < 0 || dup2(out, 1) < 0)
            _exit(126);
        execl("bin/anima-tokens", "anima-tokens", (char *)nullptr);
        _exit(127);
    }
    wait_child(child);
    close(in);
    auto n = lseek(out, 0, SEEK_END);
    require(n > 0 && lseek(out, 0, SEEK_SET) == 0, "Tokenizer produced no data");
    string ids(n, '\0');
    require(read(out, ids.data(), n) == n, "Cannot read tokenizer output");
    close(out);
    return parse(ids);
}
string quote(string name) {
    string s = "'";
    for (char c : name)
        s += c == '\'' ? "'\\''" : string(1, c);
    return s + "'";
}
void inventory(const J &manifest, bool machine) {
    J found = J::array();
    for (string dir : {"models", "loras"}) {
        if (!fs::is_directory(dir))
            continue;
        std::set<fs::path> names;
        for (auto &e : fs::directory_iterator(dir))
            if (e.is_regular_file() && e.path().extension() == ".safetensors")
                names.insert(e.path());
        for (auto &path : names) {
            string role, name = path.filename().string();
            J entry = {{"file", name}};
            if (dir == "loras") {
                role = "lora";
                entry["checked"] = false;
            } else
                try {
                    header(path.string(), manifest, role);
                } catch (const std::exception &e) {
                    role = "incompatible";
                    entry["error"] = e.what();
                }
            entry["role"] = role;
            found.push_back(entry);
            if (!machine) {
                if (role == "incompatible")
                    cout << "incompatible    " << name << " (" << entry["error"] << ")\n";
                else {
                    std::replace(role.begin(), role.end(), '_', '-');
                    cout << "--" << role << (name.starts_with("-") ? "=" : " ") << quote(name)
                         << "\n";
                }
            }
        }
    }
    if (machine)
        cout << found.dump() << "\n";
    else if (found.empty())
        cout << "No weights. See README.md\n";
}
void *engine() {
    static void *lib = dlopen("./bin/engine.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
        throw std::runtime_error(dlerror());
    return lib;
}
// Version the pixel computation separately from the sampler and PNG format.
constexpr int inference_revision = 2;
J prepare(Request &r, J &opt, const J &manifest) {
    J files;
    auto load = [&](string key) {
        string name = resolve(opt.at(key)), role;
        Table data = header(name, manifest, role);
        require(role == key, "Expected " + key + " weights, found " + role);
        files[key] = name;
        return data;
    };
    r.model = load("model");
    r.encoder = load("text_encoder");
    r.vae = load("vae");
    J summary = adapters(r, opt.at("loras"), manifest);
    auto [width, height] = size_of(opt["size"]);
    int tokens = ((width + 15) / 16) * ((height + 15) / 16);
    r.width = width;
    r.height = height;
    r.steps = opt["steps"];
    r.sampler = sampler_info(opt.at("sampler").get<string>()).kind;
    r.cfg = opt["cfg"];
    r.seed = opt["seed"];
    r.backend = opt["backend"].get<string>();
    r.mode = opt["mode"].get<string>();
    r.shared = opt["shared_cfg"];
    r.threads = opt["threads"];
    int unit = r.backend == "avx2" ? 4 : r.mode == "exact" ? 14 : 42;
    int count = (tokens + 1791) / 1792;
    r.rows = min(1792, ((tokens + count * unit - 1) / (count * unit)) * unit);
    string missing, invalid;
    for (auto &f : manifest.at("tokenizer")) {
        string path = "ComfyUI-master/" + f.at("path").get<string>();
        std::error_code ec;
        if (!fs::exists(path, ec) && !ec)
            missing += "\n  " + path;
        else if (!fs::is_regular_file(path, ec) || access(path.c_str(), R_OK) ||
                 fs::file_size(path, ec) != f.at("size") || ec ||
                 digest(read_file(path)) != f.at("sha256").get<string>())
            invalid += "\n  " + path;
    }
    if (!missing.empty() || !invalid.empty()) {
        string message = "Tokenizer data required separately from model weights. "
                         "setup.sh --runtime-only skips these files.";
        if (!missing.empty())
            message += "\nMissing tokenizer files:" + missing;
        if (!invalid.empty())
            message += "\nInvalid or unreadable tokenizer files:" + invalid +
                       "\nCheck permissions or move invalid files aside first.";
        throw std::runtime_error(message +
            "\nRun bash download.sh --tokenizer-only, or bash setup.sh --shared-only "
            "if you also need Qwen and VAE. Then repeat check.");
    }
    require(access("bin/anima-tokens", X_OK) == 0 && fs::is_regular_file("bin/engine.so") &&
                fs::is_regular_file("build/libmkl_core.so.3"),
            "Run bash setup.sh --runtime-only first");
    using Schedule = int (*)(const char *, const char *, int, double, float *, float *);
    auto grid = reinterpret_cast<Schedule>(dlsym(engine(), "anima_schedule"));
    require(grid, "Update bin/engine.so together with the CLI");
    r.sigmas.resize(r.steps + 1);
    int length = grid(opt.at("sampler").get_ref<const string &>().c_str(),
                      opt.at("scheduler").get_ref<const string &>().c_str(),
                      r.steps, opt.at("shift"), r.sigmas.data(), &r.initial_sigma);
    require(length > 1 && length <= r.steps + 1,
            "Cannot represent this schedule in FP32. Reduce steps or change shift.");
    r.sigmas.resize(length);
    r.kernel_dir = "bin/" + r.backend;
    for (string name : {"gemm", "normalize", "attention", "quant"}) {
        if (name == "quant" && r.mode == "exact")
            continue;
        if ((name == "attention" || name == "normalize") && r.backend == "avx2")
            continue;
        require(fs::is_regular_file(r.kernel_dir + "/" + name + ".so"), "Missing kernel: " + name);
    }
    return {{"ok", true},      {"files", files},         {"backend", r.backend},
            {"mode", r.mode},  {"cpus", opt.at("cpus")}, {"threads", r.threads},
            {"sampler", opt.at("sampler")}, {"scheduler", opt.at("scheduler")},
            {"steps", r.steps}, {"effective_steps", r.sigmas.size() - 1},
            {"initial_sigma", r.initial_sigma}, {"sigmas", r.sigmas}, {"loras", summary}};
}
J png_info(const Request &r, const Settings &args, const J &checked, const J &manifest) {
    J s = args.opt;
    if (!s.at("metadata").get<bool>())
        return nullptr;
    J external = J::array(), targets = J::array(), hash = J::object(), tokens = J::object();
    int cw = ((r.width + 15) / 16) * 16, ch = ((r.height + 15) / 16) * 16, l = (cw - r.width) / 2,
        t = (ch - r.height) / 2;
    bool official = true, other = false;
    for (auto &k : roles) {
        fs::path path = checked.at("files").at(k).get<string>();
        string file = path.filename().string();
        s[k] = file;
        if (path.parent_path() != "models") {
            external.push_back(k);
            official = false;
            continue;
        }
        bool known = false;
        for (string group : {"files", "additional_models", "local_models"})
            for (auto &e : manifest.at(group))
                if (fs::path(e.at("path").get<string>()).filename() == file) {
                    hash[file] = e.at("sha256");
                    known = group != "local_models";
                }
        official &= known;
    }
    s["output"] = fs::path(s.at("output").get<string>()).filename().string();
    for (size_t i = 0; i < s["loras"].size(); i++) {
        J &a = s["loras"][i];
        fs::path path = resolve(a.at("file"), true);
        other |= path.parent_path() != "loras";
        a["file"] = path.filename().string();
        targets.push_back(checked.at("loras")[i].at("targets"));
    }
    auto counts = [](const Input &a) -> J {
        if (a.q.empty())
            return nullptr;
        return {{"qwen", a.q.size()}, {"t5", a.t5.size()}};
    };
    tokens["prompt"] = counts(r.pos);
    tokens["negative_prompt"] = counts(r.neg);
    J meta = {{"version", 1},
              {"settings", s},
              {"requested", args.requested},
              {"external_weights", external},
              {"external_loras", other},
              {"lora_targets", targets},
              {"sampler", sampler_info(s.at("sampler").get<string>()).label},
              {"scheduler", s.at("scheduler")},
              {"sigmas", r.sigmas},
              {"effective_steps", r.sigmas.size() - 1},
              {"initial_sigma", r.initial_sigma},
              {"sampling_revision", 2},
              {"inference_revision", inference_revision},
              {"tokens", tokens},
              {"canvas", {cw, ch}},
              {"crop_box", {l, t, l + r.width, t + r.height}},
              {"manifest_sha256", hash},
              {"comfy_revision", manifest.at("comfy_revision")},
              {"runtime", "Anima-Muse standalone"},
              {"engine", "C++ / oneDNN / oneMKL"}};
    meta["model_revision"] = official ? manifest.at("revision") : J(nullptr);
    return meta;
}
int execute(Settings &args, const fs::path &stage = {}) {
    J manifest = parse(read_file("models.json"));
    J &s = args.opt;
    if (args.command == "models") {
        inventory(manifest, args.machine);
        return 0;
    }
    if (args.dry) {
        cout << s.dump(2) << "\n";
        return 0;
    }
    if (args.command == "save") {
        write_new(args.preset, s.dump(2) + "\n");
        cout << "Saved " << args.preset << "\n";
        return 0;
    }
    fs::path output = s.at("output").get<string>();
    if (args.command != "check")
        require(!fs::exists(output) && !fs::is_symlink(output),
                "Output already exists: " + output.string());
    Request r{};
    J checked = prepare(r, s, manifest);
    if (r.cfg == 1 && !blank(s.at("negative_prompt")))
        cerr << "CFG 1 ignores the negative prompt. To use it, try --cfg 1.5.\n";
    if (args.command == "check") {
        if (args.machine)
            cout << checked.dump() << "\n";
        else {
            cout << "OK   " << r.backend << " / " << r.mode << " / " << r.threads << "T / CPU "
                 << checked["cpus"] << " / " << s["sampler"] << " / " << s["scheduler"]
                 << " / " << r.steps << " steps\n";
            for (auto &k : roles)
                cout << k << " " << checked["files"][k] << "\n";
            for (auto &a : checked["loras"])
                cout << "LoRA " << a["file"] << " strength " << a["strength"] << " targets "
                     << a["targets"] << "\n";
        }
        return 0;
    }
    cerr << "CPU " << s["cpus"] << " | " << r.backend << " | " << r.mode << " | " << s["size"]
         << " | " << s["sampler"] << " / " << s["scheduler"]
         << " | seed " << r.seed << "\n";

    auto start = std::chrono::steady_clock::now();
    J prompts = J::array();
    if (r.cfg != 0)
        prompts.push_back(s.at("prompt"));
    if (r.cfg != 1) {
        string neg = s.at("negative_prompt");
        prompts.push_back(blank(neg) ? "" : neg);
    }
    cerr << "Encoding prompt\n";
    auto ids = tokenize(prompts);
    auto input = [](const J &j) { return Input{j.at(0).get<Shape>(), j.at(1).get<Shape>()}; };
    if (r.cfg != 0)
        r.pos = input(ids.front());
    if (r.cfg != 1)
        r.neg = input(ids.back());
    auto infer = reinterpret_cast<Infer>(dlsym(engine(), "infer_v3"));
    require(infer, "Missing native inference entry point");
    Output out;
    infer(r, out);
    write_new(stage.empty() ? output : stage / "image.png",
              make_png(r, out, png_info(r, args, checked, manifest)));
    double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    struct rusage usage;
    getrusage(RUSAGE_SELF, &usage);
    double peak = usage.ru_maxrss / 1024.;
    J info = {{"output", fs::absolute(output).string()},
              {"seed", r.seed},
              {"size", s["size"]},
              {"backend", r.backend},
              {"mode", r.mode},
              {"sampler", s.at("sampler")},
              {"scheduler", s.at("scheduler")},
              {"steps", r.steps},
              {"effective_steps", r.sigmas.size() - 1},
              {"threads", r.threads},
              {"cpus", s["cpus"]},
              {"model", fs::path(s["model"].get<string>()).filename().string()},
              {"loras", checked["loras"]},
              {"seconds", seconds},
              {"peak_rss_mib", peak}};
    if (!stage.empty())
        write_new(stage / "result.json", info.dump());
    else if (args.machine)
        cout << info.dump() << "\n";
    else
        cout << output.string() << "  " << seconds << " s  peak RSS " << peak << " MiB\n";
    return 0;
}

#include "queue.h"

int main(int argc, char **argv) try {
    if (argc > 1 && string(argv[1]) == "queue")
        return batch::run(vector<string>(argv + 2, argv + argc));
    Settings args(argc, argv);
    return execute(args);
} catch (const std::exception &e) {
    cerr << "Anima-Muse: " << e.what() << "\n";
    return 2;
}
