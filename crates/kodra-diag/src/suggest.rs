//! Bounded Damerau-Levenshtein matching for zero-overhead "Did you mean...?" suggestions.

/// Maximum identifier length considered for edit-distance matching (strictly bounds work).
pub const MAX_IDENT_LEN: usize = 64;

/// Maximum number of candidate identifiers scanned per diagnostic.
pub const MAX_CANDIDATES: usize = 256;

/// Compute Optimal String Alignment (restricted Damerau-Levenshtein) distance bounded by `max_dist`.
/// Returns `None` if distance exceeds `max_dist` or either string exceeds `MAX_IDENT_LEN`.
pub fn damerau_levenshtein_bounded(a: &str, b: &str, max_dist: usize) -> Option<usize> {
    if a == b {
        return Some(0);
    }
    let a_chars: Vec<char> = a.chars().collect();
    let b_chars: Vec<char> = b.chars().collect();
    let m = a_chars.len();
    let n = b_chars.len();
    if m > MAX_IDENT_LEN || n > MAX_IDENT_LEN {
        return None;
    }
    if m.abs_diff(n) > max_dist {
        return None;
    }
    if m == 0 {
        return (n <= max_dist).then_some(n);
    }
    if n == 0 {
        return (m <= max_dist).then_some(m);
    }

    let mut prev2 = vec![0usize; n + 1];
    let mut prev1: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for i in 1..=m {
        curr[0] = i;
        let mut row_min = i;
        for j in 1..=n {
            let cost = usize::from(a_chars[i - 1] != b_chars[j - 1]);
            let mut val = (prev1[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev1[j - 1] + cost);
            if i > 1
                && j > 1
                && a_chars[i - 1] == b_chars[j - 2]
                && a_chars[i - 2] == b_chars[j - 1]
            {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
            if val < row_min {
                row_min = val;
            }
        }
        if row_min > max_dist {
            return None;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }

    let dist = prev1[n];
    (dist <= max_dist).then_some(dist)
}

/// Find the closest matching candidate identifier for `target`, prioritizing:
/// 1. Case-insensitive exact match (e.g., `math` -> `Math`, `json` -> `JSON`)
/// 2. Minimum Damerau-Levenshtein edit distance within a conservative threshold
///    (`1` for length 2..=3, `2` for length >= 4; disabled for length <= 1 to avoid noisy hints).
pub fn find_best_match<'a, I>(target: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let t_len = target.chars().count();
    if t_len == 0 || t_len > MAX_IDENT_LEN {
        return None;
    }
    let max_dist = match t_len {
        0 | 1 => 0, // Only case-insensitive exact match for 1-char names (e.g., `e` -> `E`)
        2 | 3 => 1,
        _ => 2,
    };

    let mut best: Option<(&'a str, usize)> = None;
    let mut seen = 0usize;

    for cand in candidates {
        if seen >= MAX_CANDIDATES {
            break;
        }
        if cand.is_empty() || cand.starts_with('\x01') || cand == target {
            continue;
        }
        seen += 1;

        if cand.eq_ignore_ascii_case(target) {
            return Some(cand);
        }
        if max_dist == 0 {
            continue;
        }
        // Also try ASCII lowercase comparison so e.g. `parseint` -> `parseInt` or `myvar` -> `myVar` works
        // without exceeding edit distance!
        if let Some(d) = damerau_levenshtein_bounded(target, cand, max_dist) {
            let better = match best {
                None => true,
                Some((prev_s, prev_d)) => d < prev_d || (d == prev_d && cand < prev_s),
            };
            if better {
                best = Some((cand, d));
            }
        }
    }

    best.map(|(s, _)| s)
}
