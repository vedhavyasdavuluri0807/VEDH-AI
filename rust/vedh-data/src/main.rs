//! Ordered, bounded JSON batches. The stdlib adapter owns codecs and SQLite.
use rayon::prelude::*;
use serde_json::{json, Value};
use std::io::{self, BufRead, Read, Write};
use std::process::Command;

fn wiki(text: &str) -> String {
    let mut out = String::new();
    let mut rest = text;
    while !rest.is_empty() {
        if rest.starts_with("{{") || rest.starts_with("{|") {
            let (open, close) = if rest.starts_with("{{") {
                ("{{", "}}")
            } else {
                ("{|", "|}")
            };
            let mut depth = 1usize;
            rest = &rest[2..];
            while !rest.is_empty() && depth > 0 {
                if rest.starts_with(open) {
                    depth += 1;
                    rest = &rest[2..];
                } else if rest.starts_with(close) {
                    depth -= 1;
                    rest = &rest[2..];
                } else {
                    rest = &rest[rest.chars().next().unwrap().len_utf8()..];
                }
            }
            continue;
        }
        let mut handled = false;
        for (open, close) in [
            ("<!--", "-->"),
            ("{{", "}}"),
            ("[[", "]]"),
            ("<ref", "</ref>"),
            ("<", ">"),
            ("''", "''"),
        ] {
            if let Some(tail) = rest.strip_prefix(open) {
                if open == "''" {
                    rest = tail;
                    handled = true;
                    break;
                }
                let end =
                    if open == "<ref" && tail.split('>').next().is_some_and(|s| s.ends_with('/')) {
                        ">"
                    } else {
                        close
                    };
                if let Some((body, after)) = tail.split_once(end) {
                    if open == "[["
                        && !["file:", "category:", "image:"]
                            .iter()
                            .any(|prefix| body.to_ascii_lowercase().starts_with(prefix))
                    {
                        out.push_str(body.rsplit('|').next().unwrap_or_default());
                    }
                    rest = after;
                    handled = true;
                    break;
                }
                // Do not repeatedly scan a malformed suffix.
                out.push_str(rest);
                return out;
            }
        }
        if !handled {
            let ch = rest.chars().next().unwrap();
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

fn clean(s: &str, is_wiki: bool, min: usize, max: usize) -> Value {
    let cleaned;
    let input = if is_wiki {
        cleaned = wiki(s);
        cleaned.as_str()
    } else {
        s
    };
    let mut text = String::new();
    for part in input.split_whitespace() {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(part);
    }
    let n = text.chars().count();
    let reason = if n == 0 {
        "empty"
    } else if n < min || n > max {
        "length"
    } else if is_wiki
        && text
            .get(..9)
            .is_some_and(|x| x.eq_ignore_ascii_case("#redirect"))
    {
        "redirect"
    } else if text.chars().filter(|c| c.is_alphabetic()).count() * 10 < n || text.contains('\0') {
        "quality"
    } else {
        return json!({"text":text,"chars":n});
    };
    json!({"reject":reason})
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("--worker") {
        let adapter = include_str!("../adapter.py");
        let status =
            Command::new(std::env::var_os("VEDH_PYTHON").unwrap_or_else(|| "python".into()))
                .args(["-I", "-c", adapter])
                .arg(std::env::current_exe()?)
                .args(args)
                .status()?;
        #[cfg(windows)]
        eprintln!("Launcher peak MiB: {}", vedh_core::process_memory_mb().1);
        std::process::exit(status.code().unwrap_or(1));
    }
    let [workers, min, max, cap]: [usize; 4] = args[1..]
        .iter()
        .map(|s| s.parse())
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "invalid settings")?;
    if !(1..=32).contains(&workers) || cap > 64 << 20 || min > max {
        return Err("invalid limits".into());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()?;
    let mut stdin = io::stdin().lock();
    let mut stdout = io::stdout().lock();
    loop {
        let mut buf = Vec::new();
        if stdin
            .by_ref()
            .take(cap as u64 + 1)
            .read_until(b'\n', &mut buf)?
            == 0
        {
            break;
        }
        if buf.len() > cap {
            return Err("batch over budget".into());
        }
        let docs: Vec<(String, bool)> = serde_json::from_slice(&buf)?;
        let rows: Vec<_> = pool.install(|| {
            docs.par_iter()
                .map(|(s, w)| clean(s, *w, min, max))
                .collect()
        });
        serde_json::to_writer(
            &mut stdout,
            &json!([rows, vedh_core::process_memory_mb().1]),
        )?;
        writeln!(stdout)?;
        stdout.flush()?;
    }
    Ok(())
}
#[test]
fn article() {
    assert_eq!(
        wiki("Start {{outer|{{inner}}}} end {| table |} text"),
        "Start  end  text"
    );
    assert_eq!(
        clean(" [[A|B]]  {{note}} café<ref>citation</ref> ", true, 1, 20)["text"],
        "B café"
    );
    assert_eq!(clean("123456", false, 1, 10)["reject"], "quality");
    assert_eq!(clean("#REDIRECT [[X]]", true, 1, 20)["reject"], "redirect");
}
