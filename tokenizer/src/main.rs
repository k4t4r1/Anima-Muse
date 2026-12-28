// Construct the same pipelines as ComfyUI's Qwen2Tokenizer and T5TokenizerFast.
// JSON on stdin/stdout keeps prompts out of argv. Run once per image before CPU inference.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
use std::io;
use tokenizers::{
    models::{bpe::BPE, unigram::Unigram},
    normalizers::{Precompiled, NFC},
    pre_tokenizers::{
        byte_level::ByteLevel, metaspace::Metaspace, sequence::Sequence,
        split::{Split, SplitPattern}, whitespace::WhitespaceSplit,
    },
    processors::template::TemplateProcessing,
    AddedToken, Result, SplitDelimiterBehavior, Tokenizer,
};

fn load(path: &str) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(
        format!("ComfyUI-master/comfy/text_encoders/{path}"),
    )?)?)
}

fn qwen() -> Result<Tokenizer> {
    let config = load("qwen25_tokenizer/tokenizer_config.json")?;
    let path = "ComfyUI-master/comfy/text_encoders/qwen25_tokenizer";
    let model = BPE::from_file(&format!("{path}/vocab.json"), &format!("{path}/merges.txt"))
        .continuing_subword_prefix(String::new()).end_of_word_suffix(String::new()).build()?;
    let mut tok = Tokenizer::new(model);
    tok.with_normalizer(Some(NFC))?;
    let pattern = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
    let split = Split::new(SplitPattern::Regex(pattern.into()), SplitDelimiterBehavior::Isolated, false)?;
    tok.with_pre_tokenizer(Some(Sequence::new(vec![
        split.into(), ByteLevel::new(false, true, false).into(),
    ])));
    let mut added = Vec::new();
    for (i, v) in config["added_tokens_decoder"].as_object().ok_or("missing Qwen tokens")? {
        added.push((i.parse::<u32>()?, serde_json::from_value::<AddedToken>(v.clone())?));
    }
    added.sort_by_key(|v| v.0);
    tok.add_tokens(added.into_iter().map(|v| v.1))?;
    Ok(tok)
}

fn t5() -> Result<Tokenizer> {
    let mut data = load("t5_tokenizer/tokenizer.json")?;
    // serde_json float_roundtrip preserves the Unigram scores used by Python json.
    let vocab = serde_json::from_value(data["model"]["vocab"].take())?;
    let mut tok = Tokenizer::new(Unigram::from(vocab, Some(2), false)?);
    let map = data["normalizer"]["normalizers"][0]["precompiled_charsmap"]
        .as_str().ok_or("missing T5 normalizer")?;
    tok.with_normalizer(Some(Precompiled::from(&STANDARD.decode(map)?)?))?;
    tok.with_pre_tokenizer(Some(Sequence::new(vec![
        WhitespaceSplit.into(), Metaspace::default().into(),
    ])));
    tok.with_post_processor(Some(TemplateProcessing::builder()
        .try_single("$A </s>")?.try_pair("$A </s> $B </s>")?
        .special_tokens(vec![("</s>", 1)]).build()?));
    let mut added = Vec::new();
    for v in data["added_tokens"].as_array().ok_or("missing T5 tokens")? {
        added.push(AddedToken::from(v["content"].as_str().ok_or("bad T5 token")?, true));
    }
    tok.add_special_tokens(added)?;
    Ok(tok)
}

fn main() -> Result<()> {
    let texts: Vec<String> = serde_json::from_reader(io::stdin())?;
    let (q, t) = (qwen()?, t5()?);
    let mut batch = Vec::new();
    for text in &texts {
        let mut ids = q.encode(text.as_str(), true)?.get_ids().to_vec();
        if text.is_empty() && ids.is_empty() { ids.push(151643); }
        let t5ids = t.encode(text.as_str(), true)?.get_ids().to_vec();
        if ids.is_empty() || t5ids.is_empty() { return Err("prompt produced no tokens".into()); }
        batch.push((ids, t5ids));
    }
    serde_json::to_writer(io::stdout(), &batch)?;
    Ok(())
}

// SPDX-License-Identifier: GPL-3.0-or-later
// The Qwen2 split pattern is used as a Rust regex. Qwen2 and T5 processing
// were adapted for token ID output via JSON. See THIRD_PARTY.md for sources.
// Qwen2: Copyright 2024 The Qwen team, Alibaba Group and The HuggingFace Inc. team.
// T5: Copyright 2018 T5 Authors and HuggingFace Inc. team.
// Upstream Transformers components are licensed under Apache-2.0.
// See licenses/Apache-2.0.txt.
