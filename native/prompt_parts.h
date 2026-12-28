// SPDX-License-Identifier: GPL-3.0-or-later
// Anima-Muse code only. Additional permission under GPLv3 section 7 for
// Intel oneMKL 2026.2.0 is granted as stated in EXCEPTION.md at the project root.
#pragma once
namespace prompts {
constexpr const char *order[] = {"base", "composition", "outfit", "background"};

bool option(const string &key) {
    for (string name : order)
        if (key == name || key == name + "_file")
            return true;
    return false;
}

void check(const J &parts) {
    require(parts.is_object(), "prompt_parts must be an object");
    for (auto &[k, v] : parts.items()) {
        require(std::find(std::begin(order), std::end(order), k) != std::end(order),
                "Unknown prompt part: " + k);
        require(v.is_string() && v.get_ref<const string &>().find('\0') == string::npos,
                "Expected prompt text for " + k);
    }
}

string join(const J &parts) {
    string result;
    for (string name : order) {
        if (!parts.contains(name))
            continue;
        const auto &text = parts.at(name).get_ref<const string &>();
        const auto start = text.find_first_not_of(" ,\t\r\n\v\f");
        if (start == string::npos)
            continue;
        if (!result.empty())
            result += ", ";
        result += text.substr(start, text.find_last_not_of(" ,\t\r\n\v\f") - start + 1);
    }
    return result;
}

void replace_base(J &parts, const string &edit) {
    auto split = edit.find('=');
    require(split != string::npos && split > 0, "Use --replace-base OLD=NEW");
    string base = parts.value("base", ""), old = edit.substr(0, split);
    auto at = base.find(old);
    require(at != string::npos, "No match in BASE for --replace-base");
    require(base.find(old, at + 1) == string::npos, "Ambiguous --replace-base, use more context");
    parts["base"] = base.replace(at, old.size(), edit.substr(split + 1));
}
} // namespace prompts
