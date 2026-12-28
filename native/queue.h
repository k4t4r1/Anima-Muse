// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
#include <fcntl.h>
#include <sys/file.h>
#include <sys/prctl.h>
#include <signal.h>
#include <openssl/evp.h>

namespace batch {
volatile sig_atomic_t cancelled = 0;
void cancel(int) { cancelled = 1; }

// Stream existing files. A large unrelated file at a target path must not
// cause the queue manager to allocate its entire size.
string file_digest(const fs::path &file) {
    std::ifstream input(file, std::ios::binary);
    require(bool(input), "Cannot read " + file.string());
    std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(), EVP_MD_CTX_free);
    require(ctx && EVP_DigestInit_ex(ctx.get(), EVP_sha256(), nullptr), "SHA-256 unavailable");
    char buf[65536];
    while (input.read(buf, sizeof buf) || input.gcount())
        require(EVP_DigestUpdate(ctx.get(), buf, input.gcount()), "SHA-256 update failed");
    unsigned char bytes[SHA256_DIGEST_LENGTH];
    require(input.eof() && !input.bad() && EVP_DigestFinal_ex(ctx.get(), bytes, nullptr),
            "Failed to hash " + file.string());
    return hex_digest(bytes);
}

string text(const J &v) {
    require(v.is_string(), "Expected a string in queue");
    string s = v;
    require(s.find('\0') == string::npos, "NUL in queue value");
    return s;
}

// Use the same parser as draw, without interpreting input as shell syntax.
Settings resolve_job(const J &plan, const J &job) {
    require(job.is_object() && job.contains("output"), "Each job needs an output PNG path");
    string preset = text(job.contains("preset") ? job.at("preset") : plan.at("preset"));
    vector<string> words{"draw", "--config", preset, "--json"};
    auto list = [&](const J &obj, string key) {
        if (!obj.contains(key))
            return;
        require(obj.at(key).is_array(), "Expected an array for " + key);
        for (auto &value : obj.at(key))
            words.insert(words.end(), {"--" + key, text(value)});
    };
    list(plan, "parts");
    list(job, "parts");
    list(job, "replace_base");
    for (auto &[key, value] : job.items()) {
        if (key == "parts" || key == "preset" || key == "replace_base")
            continue;
        if (key == "prompt_parts") {
            prompts::check(value);
            for (auto &[name, part] : value.items())
                words.insert(words.end(), {"--" + name, text(part)});
        } else if (key == "prompt" || key == "output" || key == "negative_prompt" ||
                   key == "size" || key == "sampler" || key == "scheduler" ||
                   key == "prompt_file") {
            string s = text(value);
            require(key != "prompt_file" || s != "-", "Queue cannot read prompts from stdin");
            words.insert(words.end(), {"--" + key, s});
        } else if (key == "seed" || key == "steps" || key == "cfg" || key == "shift") {
            require(value.is_number() || (key == "seed" && value == "random"),
                    "Invalid queue number: " + key);
            words.insert(words.end(), {"--" + key, value.is_string() ? text(value) : value.dump()});
        } else
            throw std::runtime_error("Unknown job key: " + key);
    }
    return Settings(words, false);
}

struct Job {
    Settings settings;
    fs::path output, receipts;
    string fingerprint;
    Job(const J &plan, const J &item, const string &source)
        : settings(resolve_job(plan, item)),
          output(fs::absolute(settings.opt.at("output").get<string>())),
          receipts(output.parent_path() / ".anima-queue") {
        J normalized = settings.opt;
        // An automatic CPU assignment can move on the next run. The selected
        // backend and thread count still have to match.
        normalized["cpus"] = settings.requested.at("cpus");
        normalized["seed"] = settings.requested.at("seed");
        // Existing 2T receipts describe the unchanged reference calculation.
        // Avoid mixing previous non-2T outputs with the revised calculation.
        if (normalized.at("threads") != 2)
            normalized["inference_revision"] = inference_revision;
        fingerprint = digest(J::array({2, source, normalized}).dump());
    }
    fs::path record(const string &hash) const {
        return receipts / (digest(fingerprint + hash) + ".json");
    }
    J inspect() const {
        J info = {{"output", output.string()}, {"status", "pending"}};
        if (fs::is_symlink(output) || fs::exists(output)) {
            info["status"] = "conflict";
            if (!fs::is_symlink(output) && fs::is_regular_file(output) &&
                !fs::is_symlink(receipts) && fs::is_directory(receipts)) {
                string hash = file_digest(output);
                auto path = record(hash);
                if (!fs::is_symlink(path) && fs::is_regular_file(path)) {
                    J saved = parse(read_file(path));
                    if (saved.at("output") == output.string() && saved.at("sha256") == hash) {
                        saved["status"] = "done";
                        return saved;
                    }
                }
            }
        }
        return info;
    }
};

// Publish the receipt first, then the complete PNG, both without replacing files.
// An interrupted job without a final PNG is always retryable.
struct Stage {
    fs::path dir;
    explicit Stage(const fs::path &parent) {
        fs::create_directories(parent);
        require(!fs::is_symlink(parent) && fs::is_directory(parent), "Invalid receipt directory");
        string pattern = (parent / ".work-XXXXXX").string();
        require(mkdtemp(pattern.data()), "Cannot create temporary job directory");
        dir = pattern;
    }
    ~Stage() {
        std::error_code ec;
        fs::remove(dir / "result.json", ec);
        fs::remove(dir / "image.png", ec);
        fs::remove(dir / "receipt.json", ec);
        fs::remove(dir, ec);
    }
};
J generate(Job &job) {
    Stage stage(job.receipts);
    pid_t parent = getpid(), child = fork();
    require(child >= 0, "Cannot start queue worker");
    if (!child) {
        signal(SIGTERM, SIG_DFL);
        signal(SIGINT, SIG_DFL);
        if (prctl(PR_SET_PDEATHSIG, SIGTERM) || getppid() != parent)
            _exit(2);
        try {
            choose(job.settings.opt);
            _exit(execute(job.settings, stage.dir));
        } catch (const std::exception &e) {
            cerr << "Anima-Muse: " << e.what() << "\n";
            _exit(2);
        }
    }
    int status;
    for (;;) {
        if (cancelled)
            kill(child, SIGTERM);
        if (waitpid(child, &status, 0) == child)
            break;
        require(errno == EINTR, "Cannot wait for queue worker");
    }
    require(!cancelled, "Queue interrupted. Run with --resume to continue.");
    require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "Generation failed, see stderr");
    J result = parse(read_file(stage.dir / "result.json"));
    auto image = stage.dir / "image.png", receipt = stage.dir / "receipt.json";
    string hash = file_digest(image);
    result["sha256"] = hash;
    result["status"] = "done";
    write_new(receipt, result.dump() + "\n");
    auto target = job.record(hash);
    if (link(receipt.c_str(), target.c_str()) != 0) {
        require(errno == EEXIST && !fs::is_symlink(target) && fs::is_regular_file(target) &&
                    parse(read_file(target)).at("sha256") == hash,
                "Cannot save queue receipt");
    }
    require(link(image.c_str(), job.output.c_str()) == 0, "Cannot publish PNG without overwriting");
    return result;
}

int run(const vector<string> &args) try {
    string file;
    bool resume = false, status = false, dry = false, json = false;
    for (auto &arg : args) {
        if (arg == "--resume")
            resume = true;
        else if (arg == "--status")
            status = true;
        else if (arg == "--dry-run")
            dry = true;
        else if (arg == "--json")
            json = true;
        else if (arg == "--help" || arg == "-h") {
            help();
            return 0;
        } else {
            require(file.empty() && !arg.starts_with("-"), "Unexpected queue argument: " + arg);
            file = arg;
        }
    }
    require(!file.empty() && resume + status + dry <= 1,
            "Use queue JOBS.json [--dry-run | --status | --resume] [--json]");
    const bool active = !status && !dry;
    if (active) {
        struct sigaction action{};
        action.sa_handler = cancel;
        sigemptyset(&action.sa_mask);
        require(!sigaction(SIGINT, &action, nullptr) && !sigaction(SIGTERM, &action, nullptr),
                "Could not set up interruption handling");
        // Keep the lock open until the command exits, including in the worker.
        int lock = open(file.c_str(), O_RDONLY | O_CLOEXEC);
        require(lock >= 0 && !flock(lock, LOCK_EX | LOCK_NB), "Queue busy or unreadable: " + file);
    }
    J plan = parse(read_file(file));
    require(plan.is_object() && plan.contains("jobs") && plan.at("jobs").is_array() &&
                !plan.at("jobs").empty(), "Expected a nonempty jobs array");
    for (auto &[k, v] : plan.items())
        require(k == "jobs" || k == "preset" || k == "parts", "Unknown queue key: " + k);
    if (!plan.contains("preset"))
        plan["preset"] = "muse.json";
    require(!blank(text(plan.at("preset"))), "Empty queue preset");
    vector<Job> jobs;
    std::set<fs::path> outputs;
    J results = J::array();
    bool blocked = false;
    size_t done = 0, generated = 0;
    string error;
    try {
        const auto source = fs::canonical(file).string();
        for (auto &item : plan.at("jobs")) {
            require(!cancelled, "Queue interrupted");
            auto &job = jobs.emplace_back(plan, item, source);
            require(outputs.insert(fs::weakly_canonical(job.output)).second,
                    "Duplicate output: " + job.output.string());
            J info = job.inspect();
            if (info.at("status") == "done")
                ++done;
            if (info.at("status") == "conflict" ||
                (active && !resume && info.at("status") == "done"))
                blocked = true;
            if (dry) {
                info["settings"] = job.settings.opt;
                info["settings"]["seed"] = job.settings.requested.at("seed");
            }
            results.push_back(info);
        }
        if (blocked)
            error = "Output conflict. Use --resume for verified images or choose new paths.";
        if (active && !blocked) {
            for (size_t i = 0; i < jobs.size(); ++i) {
                if (results[i].at("status") == "done")
                    continue;
                require(!cancelled, "Queue interrupted. Run with --resume to continue.");
                cerr << "[" << i + 1 << "/" << jobs.size() << "] " << jobs[i].output << "\n";
                results[i]["status"] = "failed";
                results[i] = generate(jobs[i]);
                ++done;
                ++generated;
            }
        }
    } catch (const std::exception &e) {
        if (results.size() < plan.at("jobs").size())
            error = "Job " + to_string(results.size() + 1) + ": ";
        error += e.what();
    }
    auto total = plan.at("jobs").size();
    J summary = {{"ok", error.empty()}, {"total", total}, {"completed", done},
                 {"generated", generated}, {"remaining", total - done}, {"results", results}};
    if (!error.empty()) {
        summary["error"] = error;
        cerr << "Anima-Muse: " << error << "\n";
    }
    cout << summary.dump(json ? -1 : 2) << "\n";
    return error.empty() ? 0 : 2;
} catch (const std::exception &e) {
    if (std::find(args.begin(), args.end(), "--json") != args.end())
        cout << J({{"ok", false}, {"error", e.what()}}).dump() << "\n";
    throw;
}
} // namespace batch
